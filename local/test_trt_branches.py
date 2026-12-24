"""검출 경로별 정밀도 제약을 모의 빌더와 실제 ONNX 구조로 검사한다. 추론하지 않는다."""
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
import json
from math import prod
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import compute_floor, test_trt_selective as fixture, trt_branches as policy
else:
    import compute_floor
    import test_trt_selective as fixture
    import trt_branches as policy


def detector():
    net = fixture.detector()
    # 원본 모의 그래프에서 줄여 쓴 활성화 텐서 이름을 실제 검출기의 이름으로 복원한다.
    activations = [layer for layer in net.layers if layer.type == "ACTIVATION"]
    for i, layer in enumerate(activations, 160):
        tensor = net.tensors.pop(layer.name)
        tensor.name = layer.name = f"/Sigmoid_{i}_output_0"
        net.tensors[tensor.name] = tensor
    return net


def build(net, scope, cfg=None, digest=None):
    return policy.configure(fixture.TRT, net, cfg or fixture.config(), net.name, scope,
                            source_sha256=policy.SOURCE[net.name] if digest is None else digest)


def production_detector(model):
    """실제 검출 출력의 조상 그래프만 모의 빌더에 옮긴다. 계수와 후처리는 실행하지 않는다."""
    shapes = compute_floor.shapes(model.graph)
    required = set(policy.base.OUTPUT["det"])
    nodes = []
    for node in reversed(model.graph.node):
        if required.intersection(node.output):
            nodes.append(node)
            required.update(node.input)
    kinds = {"Conv": "CONVOLUTION", "Sigmoid": "ACTIVATION", "Exp": "UNARY", "Mul": "ELEMENTWISE",
             "Constant": "CONSTANT", "Concat": "CONCATENATION", "Transpose": "SHUFFLE"}
    net, operations = fixture.Network("det"), {}
    net.tensors["pixels"] = net.get_input(0)
    for node in reversed(nodes):
        key, = node.output
        inputs = [net.tensors[k] for k in node.input if k]
        net.add(kinds.get(node.op_type, node.op_type), key, shapes[key][1:], *inputs)
        if node.op_type == "Conv":
            operations[key] = 2 * prod(shapes[node.input[1]]) * prod(shapes[key][-2:])
    return net.finish(), operations


class BranchTests(unittest.TestCase):
    def test_unchanged_base_scopes_hashes_and_inspection(self):
        original = sha256(Path(policy.base.__file__).read_bytes()).hexdigest()
        for name, make in (("det", detector), ("pose", fixture.pose)):
            for scope in policy.base.SCOPES[name]:
                with self.subTest(name=name, scope=scope):
                    self.assertEqual(policy.policy_sha256(scope), original)
                    receipt = build(make(), scope)
                    self.assertEqual(receipt, make().build(scope))
                    engine, ctx, _ = fixture.engine_for(receipt)
                    self.assertEqual(policy.inspect(fixture.TRT, engine, ctx, receipt),
                                     policy.base.inspect(fixture.TRT, engine, ctx, receipt))
        self.assertEqual(policy.SCOPES["pose"], policy.base.SCOPES["pose"])
        self.assertEqual(policy.SCOPES["det"], ("logits", "head", "clshead", "reghead"))
        ids = [policy.policy_sha256(key) for key in policy.BRANCHES]
        self.assertEqual(len(set([original, *ids])), 3)
        for module in (policy, policy.base):
            with patch.object(module, "__file__", __file__):
                for key, before in zip(policy.BRANCHES, ids, strict=True):
                    self.assertNotEqual(policy.policy_sha256(key), before)

    def test_two_branches_split_exactly_the_extra_full_head_layers(self):
        logits = detector().build("logits").targets
        common = {(kind, key) for _, kind, key in logits}
        groups = []
        for scope, convs, activations, multiplies in (
                ("clshead", (164, 165, 170, 171, 176, 177), (160, 161, 164, 165, 168, 169),
                 (164, 165, 169, 170, 174, 175)),
                ("reghead", (167, 168, 173, 174, 179, 180), (162, 163, 166, 167, 170, 171),
                 (166, 167, 171, 172, 176, 177))):
            net, cfg = detector(), fixture.config()
            receipt = build(net, scope, cfg)
            self.assertEqual(receipt.targets[:12], logits)
            self.assertEqual(len(receipt.targets), 30)
            self.assertEqual(cfg.flags, {"FP16", "OBEY_PRECISION_CONSTRAINTS"})
            expected = {("CONVOLUTION", f"/Conv_{n}_output_0") for n in convs}
            expected.update(("ACTIVATION", f"/Sigmoid_{n}_output_0") for n in activations)
            expected.update(("ELEMENTWISE", f"/Mul_{n}_output_0") for n in multiplies)
            actual = {(kind, key) for _, kind, key in receipt.targets}
            self.assertEqual(actual, common | expected)
            groups.append(actual)
            for layer in net.layers:
                selected = (layer.type, layer.get_output(0).name) in actual
                self.assertEqual(layer.precision == fixture.TRT.float32, selected)
                self.assertEqual(layer.get_output_type(0) == fixture.TRT.float32, selected)
            with self.assertRaises(ValueError):
                build(net, scope)
        self.assertEqual(groups[0] & groups[1], common)
        self.assertEqual(groups[0] | groups[1], {(kind, key) for _, kind, key in detector().build("head").targets})

    def test_wrong_scope_source_or_tf32_does_not_change_graph(self):
        for scope in policy.BRANCHES:
            net = detector()
            with self.assertRaises(ValueError):
                build(fixture.pose(), scope)
            with self.assertRaises(ValueError):
                build(net, scope, digest="0" * 64)
            with self.assertRaises(ValueError):
                build(net, scope + "x")
            cfg = fixture.config()
            cfg.set_flag("TF32")
            with self.assertRaises(ValueError):
                build(net, scope, cfg)
            self.assertFalse(any(layer.precision_is_set for layer in net.layers))

    def test_crossed_edges_and_wrong_dimensions_fail_before_applying_constraints(self):
        for scope in policy.BRANCHES:
            net = detector()
            layers = {layer.name: layer for layer in net.layers}
            cls, reg = layers["cls8"], layers["/Conv_169_output_0"]
            cls.inputs[0], reg.inputs[0] = reg.inputs[0], cls.inputs[0]
            # 48 연산의 집합은 그대로지만 분류와 회귀가 뒤바뀌었다.
            self.assertEqual(len(policy.base._select(fixture.TRT, net, "det", "head")), 48)
            with self.assertRaises(ValueError):
                build(net, scope)
            self.assertFalse(any(layer.precision_is_set for layer in net.layers))
            net = detector()
            net.tensors["/Sigmoid_162_output_0"].shape = (-1, 320, 40, 40)
            with self.assertRaises(ValueError):
                build(net, scope)
            self.assertFalse(any(layer.precision_is_set for layer in net.layers))

    def test_ignored_hidden_precision_setter_is_rejected(self):
        net = detector()
        layer = next(layer for layer in net.layers if layer.name == "/Conv_167_output_0")
        layer.set_output_type = lambda *_: None
        with self.assertRaises(RuntimeError):
            build(net, "reghead")

    def test_inspector_rejects_foreign_incomplete_or_mixed_evidence(self):
        for scope, other in (("reghead", "clshead"), ("clshead", "reghead")):
            receipt = build(detector(), scope)
            engine, ctx, layers = fixture.engine_for(receipt)
            report = policy.inspect(fixture.TRT, engine, ctx, receipt)
            self.assertEqual(report["scope"], scope)
            self.assertEqual(report["fp32_by_kind"], dict(CONVOLUTION=12, ACTIVATION=6, ELEMENTWISE=9, UNARY=3))
            self.assertEqual(report["confirmed_mac_fp32_io"], 12)
            self.assertFalse(report["accumulation_verified"])
            for altered in (replace(receipt, scope=other), replace(receipt, targets=receipt.targets[:-1]),
                            replace(receipt, targets=receipt.targets[1:]),
                            replace(receipt, targets=(receipt.targets[-1], *receipt.targets[1:]))):
                with self.assertRaises(ValueError):
                    policy.inspect(fixture.TRT, engine, ctx, altered, strict=False)
            with self.assertRaises(RuntimeError):
                policy.inspect(fixture.TRT, engine, ctx, build(detector(), other), strict=False)
            layers[-1]["Inputs"].append({"Format/Datatype": "Half"})
            layers[1]["Name"] += " + fused"
            report = policy.inspect(fixture.TRT, engine, ctx, receipt, strict=False)
            self.assertEqual(report["conflicting_io"], {receipt.targets[-1][2]: "mixed"})
            self.assertEqual(report["inconclusive"], {receipt.targets[0][2]: "fused_or_unknown"})
            self.assertFalse(report["complete_io_evidence"])
            with self.assertRaises(RuntimeError):
                policy.inspect(fixture.TRT, engine, ctx, receipt)

    @unittest.skipUnless(find_spec("onnx") is not None, "ONNX 구조 검사에는 onnx 패키지가 필요합니다.")
    def test_production_detector_structure_and_cost(self):
        folder = compute_floor.MODEL_DIR
        if not (folder / "det.onnx").is_file():
            self.skipTest("실제 검출 그래프가 준비되지 않았습니다.")
        manifest = json.loads((folder / "manifest.json").read_text())
        self.assertEqual(manifest["det"]["sha256"], policy.SOURCE["det"])
        model, skipped = compute_floor.metadata(folder / "det.onnx")
        self.assertGreater(skipped, 400_000_000)
        for mode, extra in (("logits", 0), ("head", 2), ("reghead", 1), ("clshead", 1)):
            with self.subTest(scope=mode):
                net, costs = production_detector(model)
                self.assertEqual((len(costs), sum(costs.values())), (182, 282_379_520_000))
                actual = build(net, mode)
                self.assertEqual(actual, build(detector(), mode))
                total = sum(costs[t] for _, kind, t in actual.targets if kind == "CONVOLUTION")
                self.assertEqual(total, 451_584_000 + extra * 30_965_760_000)
                engine, ctx, _ = fixture.engine_for(actual)
                self.assertTrue(policy.inspect(fixture.TRT, engine, ctx, actual)["complete_io_evidence"])


if __name__ == "__main__":
    unittest.main()
