"""TensorRT·CUDA·실제 가중치 없이 빌더와 엔진 검사 경계를 검증한다."""
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

if __package__:
    from . import trt_selective as policy
else:
    import trt_selective as policy


def enums(keys):
    return NS(**{key: key for key in keys})


TRT = NS(__version__="10.4.0", uint8="uint8", float32="float",
         NetworkDefinitionCreationFlag=enums(["STRONGLY_TYPED"]),
         LayerInformationFormat=enums(["JSON"]), ProfilingVerbosity=enums(["DETAILED"]),
         LayerType=enums((*policy._MATH, *policy._MOVE, "CONSTANT")),
         BuilderFlag=enums(("FP16", "INT8", "BF16", "TF32", "FP8", "SPARSE_WEIGHTS",
                            "PREFER_PRECISION_CONSTRAINTS", "OBEY_PRECISION_CONSTRAINTS")))


def config():
    flags = {"FP16", "PREFER_PRECISION_CONSTRAINTS"}
    return NS(flags=flags, get_flag=flags.__contains__, set_flag=flags.add, clear_flag=flags.discard,
              profiling_verbosity="DETAILED", builder_optimization_level=3)


def tensor(name, shape, dtype="float"):
    return NS(name=name, shape=(-1, *shape), dtype=dtype, is_shape_tensor=dtype == "int32")


class Layer:
    precision = None

    def __init__(self, kind, name, inputs, outputs):
        self.type, self.name, self.inputs, self.outputs = kind, name, inputs, outputs
        self.num_inputs, self.num_outputs = len(inputs), len(outputs)
        self.get_input, self.get_output = inputs.__getitem__, outputs.__getitem__
        self.types = {}
        self.set_output_type = self.types.__setitem__
        self.get_output_type = self.types.get
        self.output_type_is_set = self.types.__contains__

    @property
    def precision_is_set(self):
        return self.precision is not None


class Network:
    num_inputs = 1
    strong = False

    def __init__(self, name):
        self.name, self.layers, self.tensors = name, [], {}
        self.get_input = [tensor("pixels", policy.INPUT[name], "uint8")].__getitem__
        self.get_layer = self.layers.__getitem__
        self.get_flag = lambda key: self.strong

    @property
    def num_layers(self):
        return len(self.layers)

    def add(self, kind, key, shape, *inputs):
        output = self.tensors[key] = tensor(key, shape)
        self.layers.append(Layer(kind, key, list(inputs), [output]))
        return output

    def finish(self):
        outputs = [self.tensors[k] for k in policy.OUTPUT[self.name]]
        self.get_output, self.num_outputs = outputs.__getitem__, len(outputs)
        return self

    def build(self, scope, cfg=None):
        return policy.configure(TRT, self, cfg or config(), self.name, scope,
                                source_sha256=policy.SOURCE[self.name])


def detector():
    net = Network("det")
    for i in range(164):
        net.add("CONVOLUTION", f"/Mul_{i}_output_0", (320,))
    for level, stride in enumerate((8, 16, 32)):
        side = 640 // stride
        for branch in (0, 1):
            x = net.tensors[f"/Mul_{161 + level}_output_0"]
            for depth in (0, 1):
                index = 164 + level * 6 + branch * 3 + depth
                x = net.add("CONVOLUTION", f"/Conv_{index}_output_0", (320, side, side), x)
                activation = net.add("ACTIVATION", f"sig{index}", x.shape[1:], x)
                mul = 164 + level * 5 + branch * 2 + depth
                x = net.add("ELEMENTWISE", f"/Mul_{mul}_output_0", x.shape[1:], x, activation)
            if branch:
                x = net.add("CONVOLUTION", f"/Conv_{169 + level * 6}_output_0", (4, side, side), x)
                key = "/Exp" + (f"_{level}" if level else "") + "_output_0"
                x = net.add("UNARY", key, (4, side, side), x)
                scale = net.add("CONSTANT", f"scale{stride}", ())
                net.add("ELEMENTWISE", f"reg{stride}", (4, side, side), x, scale)
            else:
                net.add("CONVOLUTION", f"cls{stride}", (80, side, side), x)
    return net.finish()


def pose():
    net = Network("pose")
    for i in range(137):
        net.add("CONVOLUTION", f"/Mul_{i}_output_0", (320,))
    base = net.tensors["/Mul_136_output_0"]
    a = net.add("CONVOLUTION", "/Conv_137_output_0", (133, 12, 9), base)
    b = net.add("CONVOLUTION", "/Conv_138_output_0", (320, 24, 18), base)
    b = net.add("CONCATENATION", "/Concat_14_output_0", (960, 24, 18), b, net.tensors["/Mul_126_output_0"])
    b = net.add("CONVOLUTION", "/Conv_139_output_0", (133, 24, 18), b)
    parts = []
    for suffix, features, size in (("", a, 108), ("_1", b, 432)):
        dims = tensor("shape" + suffix, (3,), "int32")
        x = net.add("SHUFFLE", f"/Reshape{suffix}_output_0", (133, size), features, dims)
        scale = net.add("REDUCE", "norm" + suffix, (133, 1), x)
        x = net.add("ELEMENTWISE", "normed" + suffix, (133, size), x, scale)
        parts.append(net.add("MATRIX_MULTIPLY", f"/MatMul{suffix}_output_0", (133, 128), x))
    x = net.add("CONCATENATION", "/Concat_16_output_0", (133, 256), *parts)
    for i, size in enumerate((1152, 133, 512, 256), 2):
        x = net.add("MATRIX_MULTIPLY", f"/MatMul_{i}_output_0", (133, size), x)
    x = net.add("ELEMENTWISE", "/Add_21_output_0", (133, 256), x, net.tensors["/Concat_16_output_0"])
    for key, size in zip("xyz", (576, 768, 576), strict=True):
        net.add("MATRIX_MULTIPLY", key, (133, size), x)
    return net.finish()


def entry(name, kind, fmt):
    return {"Name": name, "LayerType": kind, "Inputs": [{"Format/Datatype": fmt}],
            "Outputs": [{"Format/Datatype": fmt}]}


def engine_for(receipt, batch=3):
    dims = {"pixels": policy.INPUT[receipt.name], **policy.OUTPUT[receipt.name]}
    ctx = NS(infer_shapes=lambda: [], get_tensor_shape=lambda key: (batch, *dims[key]))
    layers = [entry("backbone", "CaskConvolution", "Linear Half format")]
    for tag, kind, _ in receipt.targets:
        op = {"CONVOLUTION": "CaskConvolution", "MATRIX_MULTIPLY": "CublasGemm"}.get(kind, "PointWise")
        layers.append(entry(tag + "original", op, "Row major linear FP32 format"))
    inspector = NS(get_engine_information=lambda fmt: json.dumps(dict(Layers=layers)))
    engine = NS(create_engine_inspector=lambda: inspector, num_io_tensors=len(dims),
                profiling_verbosity="DETAILED", get_tensor_dtype=lambda k: "uint8" if k == "pixels" else "float")
    return engine, ctx, layers


class SelectiveTests(unittest.TestCase):
    def test_detection_logits_and_full_head(self):
        for mode, count, convs in (("logits", 12, 6), ("head", 48, 18)):
            with self.subTest(mode=mode):
                net, cfg = detector(), config()
                receipt = net.build(mode, cfg)
                self.assertEqual(cfg.flags, {"FP16", "OBEY_PRECISION_CONSTRAINTS"})
                self.assertEqual(receipt.summary()["fp32_by_kind"]["CONVOLUTION"], convs)
                self.assertEqual(len(receipt.targets), count)
                self.assertEqual(sum(layer.precision_is_set for layer in net.layers), count)
                self.assertEqual(sum(layer.get_output_type(0) == "float" for layer in net.layers), count)
                self.assertFalse(any(layer.precision_is_set for layer in net.layers[:164]))
                self.assertEqual(sum(kind == "UNARY" for _, kind, _ in receipt.targets), 3)

    def test_pose_progressively_includes_normalization_and_skip_connections(self):
        for mode, matmuls, convs, norms in (("bins", 3, 0, 0), ("gau", 7, 0, 0),
                                          ("dense", 9, 0, 2), ("head", 9, 3, 2)):
            net = pose()
            report = net.build(mode).summary()["fp32_by_kind"]
            self.assertEqual(report["MATRIX_MULTIPLY"], matmuls)
            self.assertEqual(report.get("CONVOLUTION", 0), convs)
            self.assertEqual(report.get("REDUCE", 0), norms)
            self.assertNotIn("SHUFFLE", report)
            self.assertNotIn("CONCATENATION", report)

    def test_wrong_hash_scope_and_changed_graph_rejected_before_install(self):
        net = pose()
        with self.assertRaises(ValueError):
            policy.configure(TRT, net, config(), "pose", "head", source_sha256="0" * 64)
        with self.assertRaises(ValueError):
            net.build("logits")
        net.tensors["/MatMul_2_output_0"].shape = (-1, 133, 1024)
        with self.assertRaises(ValueError):
            net.build("gau")
        self.assertFalse(any(layer.precision_is_set for layer in net.layers))
        net = detector()
        net.layers[-1].inputs[0] = net.tensors["/Mul_163_output_0"]
        with self.assertRaises(ValueError):
            net.build("head")
        net = pose()
        net.layers[-4].type = "PLUGIN"
        with self.assertRaises(ValueError):
            net.build("dense")
        with self.assertRaises(ValueError):
            detector().build("bins")

    def test_reject_ignored_flags_layer_setters_or_duplicate_install(self):
        net = pose()
        for flag in ("INT8", "TF32", "BF16", "FP8"):
            cfg = config()
            cfg.set_flag(flag)
            with self.assertRaises(ValueError):
                net.build("bins", cfg)
        net.strong = True
        with self.assertRaises(ValueError):
            net.build("bins")
        net.strong = False
        with patch.object(TRT, "__version__", "11.0.0"):
            with self.assertRaises(ValueError):
                net.build("bins")
        cfg = config()
        cfg.set_flag = lambda _: None
        with self.assertRaises(RuntimeError):
            net.build("bins", cfg)
        net.layers[-1].set_output_type = lambda *_: None
        with self.assertRaises(RuntimeError):
            net.build("bins")
        with self.assertRaises(ValueError):
            net.build("bins")

    def test_only_observable_io_is_reported(self):
        for receipt in (detector().build("head"), pose().build("bins")):
            engine, ctx, layers = engine_for(receipt)
            layers.append(entry(layers[-1]["Name"], "Reformat", "FP16"))
            report = policy.inspect(TRT, engine, ctx, receipt)
            self.assertTrue(report["complete_io_evidence"])
            self.assertFalse(report["accumulation_verified"])
            self.assertEqual(len(report["confirmed_fp32_io"]), len(receipt.targets))
            self.assertIs(engine.create_engine_inspector().execution_context, ctx)
            self.assertEqual(report["batch"], 3)

    def test_fused_or_absent_and_conflicting_formats_are_distinct(self):
        receipt = pose().build("bins")
        engine, ctx, layers = engine_for(receipt)
        layers[1]["Name"] += " + " + layers.pop(2)["Name"]
        layers[-1]["Inputs"].append({"Format/Datatype": "Half"})
        report = policy.inspect(TRT, engine, ctx, receipt, strict=False)
        self.assertEqual(report["inconclusive"], {"x": "fused_or_unknown", "y": "fused_or_unknown"})
        self.assertEqual(report["conflicting_io"], {"z": "mixed"})
        self.assertFalse(report["complete_io_evidence"])
        with self.assertRaises(RuntimeError):
            policy.inspect(TRT, engine, ctx, receipt)
        layers.pop(1)
        layers[1]["Outputs"] = []
        report = policy.inspect(TRT, engine, ctx, receipt, strict=False)
        self.assertEqual(report["inconclusive"], {"x": "missing", "y": "missing", "z": "no_format"})

    def test_missing_fp16_or_wrong_context_and_wrong_engine(self):
        receipt = pose().build("bins")
        engine, ctx, layers = engine_for(receipt)
        layers.pop(0)
        with self.assertRaises(RuntimeError):
            policy.inspect(TRT, engine, ctx, receipt)
        with self.assertRaises(RuntimeError):
            policy.inspect(TRT, engine, ctx, pose().build("head"), strict=False)
        engine, ctx, _ = engine_for(receipt, batch=-1)
        with self.assertRaises(ValueError):
            policy.inspect(TRT, engine, ctx, receipt)

    def test_hidden_fusion_and_dynamic_shape_cannot_confirm_precision(self):
        receipt = pose().build("bins")
        engine, ctx, layers = engine_for(receipt)
        layers[1]["Name"] += " + untagged"
        layers[2]["Inputs"][0]["Dimensions"] = [-1, 133, 256]
        report = policy.inspect(TRT, engine, ctx, receipt, strict=False)
        self.assertEqual(report["inconclusive"], {"x": "fused_or_unknown", "y": "no_format"})
        self.assertEqual(report["confirmed_mac_fp32_io"], 1)
        self.assertEqual(report["mac_targets"], 3)
        self.assertFalse(report["complete_io_evidence"])

    def test_duplicate_or_renamed_selected_tensors_cannot_be_silently_skipped(self):
        net = pose()
        net.add("CONSTANT", "/Add_21_output_0", (133, 256))
        with self.assertRaises(ValueError):
            net.build("bins")
        net = detector()
        net.tensors["/Conv_169_output_0"].name = "renamed"
        with self.assertRaises(ValueError):
            net.build("head")


if __name__ == "__main__":
    unittest.main()
