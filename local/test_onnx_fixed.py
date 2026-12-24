"""고정 출력 검출과 원래 전체·축약 검출이 동일한 격자와 박스를 선택하는지 검증한다."""
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock


AVAILABLE = all(find_spec(name) is not None for name in ("onnx", "onnxruntime", "torch", "cv2"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from onnx_compact import compact_graph
    from onnx_cpu import OnnxModel
    from onnx_export import MODELS, OPSET
    from onnx_fixed import CELLS, OUTPUTS, FixedBinding, fixed_graph, from_compact, pad_batch, restore_cells


def detector_head():
    # 실제 가중치를 읽지 않고 여섯 출력 텐서만 바꿔 가며 후처리 그래프를 실행한다.
    inputs = [onnx.helper.make_tensor_value_info(f"{prefix}{640 // w}", onnx.TensorProto.FLOAT,
                                                ["batch", c, w, w])
              for prefix, c in (("cls", 80), ("reg", 4)) for w in (80, 40, 20)]
    graph = onnx.helper.make_graph([], "head", inputs, inputs)
    return onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", OPSET)], ir_version=8)


def session(model):
    onnx.checker.check_model(model, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def fields(n):
    return {f"{prefix}{640 // w}": np.full((n, c, w, w), value, np.float32)
            for prefix, c, value in (("cls", 80, -20), ("reg", 4, 4)) for w in (80, 40, 20)}


@unittest.skipUnless(AVAILABLE, "별도 ONNX 가상 환경에서 실행하세요.")
class FixedTests(unittest.TestCase):
    def test_rebuild_from_compact_reuses_only_the_known_graph_prefix(self):
        model = compact_graph(detector_head(), "det")
        self.assertEqual(from_compact(model), fixed_graph(detector_head(), pairs=True))
        for attr in ("node", "output", "initializer"):
            model = compact_graph(detector_head(), "det")
            getattr(model.graph, attr)[-1].name = "unexpected"
            with self.assertRaises(ValueError):
                from_compact(model)

    def test_partial_batch_trims_both_outputs_and_does_not_mutate_input(self):
        model = OnnxModel.__new__(OnnxModel)
        model.compact, model.fixed_batch, model.fixed_detector = True, 4, Mock()
        model.output_bytes = dict(det=0, pose=0)
        model._fixed = Mock(pad_batch=pad_batch)
        model.bindings = dict(pose=Mock())
        rows = np.zeros((5, 86), np.float32)
        rows[:, 0] = [0, 0, 1, 2, 3]
        model.fixed_detector.run.return_value = [rows]
        model.bindings["pose"].run.return_value = [np.ones((4, 133, 3), np.float32)]
        pixels = torch.tensor([4, 7], dtype=torch.uint8)
        self.assertEqual(model.det(pixels).shape, (3, 86))
        self.assertEqual(model.pose(pixels)[0].shape, (2, 133, 3))
        for adapter in (model.fixed_detector, model.bindings["pose"]):
            np.testing.assert_array_equal(adapter.run.call_args.args[0], [4, 7, 7, 7])
        self.assertEqual(pixels.tolist(), [4, 7])
        data = np.arange(4, dtype=np.uint8)
        self.assertIs(pad_batch(data, 4), data)
        for n in (0, 3, True, 33):
            with self.assertRaises(ValueError):
                pad_batch(data, n)

    @classmethod
    def setUpClass(cls):
        cls.slots = 32
        cls.fixed = session(fixed_graph(detector_head(), cls.slots))
        cls.pairs = session(fixed_graph(detector_head(), cls.slots, pairs=True))
        cls.compact = session(compact_graph(detector_head(), "det"))

    def setUp(self):
        self.model = OnnxModel.__new__(OnnxModel)
        self.model.cfg = dict(strides=[8, 16, 32], threshold=.3, nms_pre=30000, max_per_img=300, iou=.65)

    def compare(self, arrays, full):
        ids, rows, dense = self.fixed.run(None, arrays)
        read = Mock(return_value=dense)
        actual = restore_cells(ids, rows, read)
        self.assertEqual(read.call_count, int(full))
        expected, = self.compact.run(None, arrays)
        np.testing.assert_array_equal(actual, expected)
        pair_ids, pair_rows, raw = self.pairs.run(None, arrays)
        read_pairs = Mock(return_value=raw)
        pairs = restore_cells(pair_ids, pair_rows, read_pairs)
        n = [int(np.count_nonzero(expected[expected[:, 0] == b, 2:82] >= -1)) for b in range(len(ids))]
        self.assertEqual(read_pairs.call_count, int(max(n) >= self.slots))
        np.testing.assert_array_equal(pairs[:, :2], expected[:, :2])
        np.testing.assert_array_equal(pairs[:, 82:], expected[:, 82:])
        active = expected[:, 2:82] >= -1
        np.testing.assert_array_equal(pairs[:, 2:82] >= -1, active)
        np.testing.assert_array_equal(pairs[:, 2:82][active], expected[:, 2:82][active])
        images = [np.empty((320, 320, 3), np.uint8)] * len(ids)
        inverse = [np.full(4, .5, np.float32)] * len(ids)
        self.model.compact = False
        raw = [[torch.from_numpy(arrays[f"{prefix}{s}"]) for s in (8, 16, 32)] for prefix in ("cls", "reg")]
        boxes = self.model.boxes(raw, images, inverse)
        self.model.compact = True
        np.testing.assert_array_equal(self.model.boxes(torch.from_numpy(actual), images, inverse), boxes)
        np.testing.assert_array_equal(self.model.boxes(torch.from_numpy(pairs), images, inverse), boxes)
        return boxes

    def test_static_grid_and_graph_contract(self):
        graph = fixed_graph(detector_head(), self.slots)
        self.assertFalse({"NonZero", "GatherND"} & {op.op_type for op in graph.graph.node})
        self.assertEqual([v.shape for v in self.fixed.get_outputs()],
                         [["batch", self.slots], ["batch", 84, self.slots], ["batch", 84, CELLS]])
        self.assertEqual([v.shape for v in self.pairs.get_outputs()],
                         [["batch", self.slots], ["batch", 5, self.slots], ["batch", 84, CELLS]])
        for invalid in (0, True, 3.5, CELLS + 1):
            with self.assertRaises(ValueError):
                fixed_graph(detector_head(), invalid)
        for attr in ("opset", "grid", "order"):
            model = detector_head()
            if attr == "opset":
                model.opset_import[0].version += 1
            elif attr == "grid":
                model.graph.output[0].type.tensor_type.shape.dim[2].dim_value += 1
            else:
                model.graph.output[1].name = "reg"
            with self.assertRaises(ValueError):
                fixed_graph(model)

    def test_no_person_threshold_tie_and_invalid_box(self):
        inputs = fields(4)
        inputs["cls8"][0, 2, 5, 6] = 5
        inputs["cls8"][1, 0, 1, 1:3] = 4
        inputs["cls16"][1, 0, 1, 2] = 4
        inputs["cls32"][1, 0, 0, 0] = 8
        inputs["reg32"][1, :, 0, 0] = 0
        inputs["cls16"][2, 0, 2, 2] = -1
        inputs["cls32"][3, 0, -1, -1] = 2
        result = self.compare(inputs, False)
        np.testing.assert_array_equal(result, [[0, 0, 320, 320], [2, 2, 6, 6],
                                               [0, 0, 320, 320], [302, 302, 306, 306]])

    def test_saturated_batch_recovers_all_scores_and_ties(self):
        for n in (self.slots - 1, self.slots, self.slots + 1, 256):
            inputs = fields(2)
            inputs["cls8"][0, 0, 0, 0] = 2
            # 훨씬 높은 타 클래스 점수들이 모든 슬롯을 차지해도 사람을 놓쳐선 안 된다.
            inputs["cls8"][1, 1].flat[:n-1] = 5
            inputs["cls32"][1, 0, -1, -1] = 3
            result = self.compare(inputs, n >= self.slots)
            np.testing.assert_array_equal(result[1], [302, 302, 306, 306])
            inputs["cls8"][1, 1].flat[:n-1] = -20
            inputs["cls8"][1, 0].flat[:n-1] = 3
            result = self.compare(inputs, n >= self.slots)
            np.testing.assert_array_equal(result[1], [0, 0, 2, 2])

    def test_other_classes_can_fill_global_or_level_limit(self):
        inputs = fields(1)
        inputs["cls8"][0, [0, 2, 5, 6], 3, 3] = [2, 3, 4, 5]
        for key in ("max_per_img", "nms_pre"):
            self.model.cfg[key] = 3
            np.testing.assert_array_equal(self.compare(inputs, False), [[0, 0, 320, 320]])
            self.model.cfg[key] = 300
        np.testing.assert_array_equal(self.compare(inputs, False), [[10, 10, 14, 14]])

    def test_one_cell_can_exhaust_the_class_pair_buffer(self):
        self.compare(fields(3), False)
        for n in (self.slots - 1, self.slots, self.slots + 1, 80):
            inputs = fields(2)
            inputs["cls32"][1, :n, -1, -1] = 1
            inputs["cls32"][1, 0, -1, -1] = 0
            result = self.compare(inputs, False)
            np.testing.assert_array_equal(result[1], [302, 302, 306, 306])

    def test_same_cell_must_share_distances(self):
        ids = np.array([[80, 81, 82]], np.int32)
        rows = np.ones((1, 5, 3), np.float32)
        rows[0, 0, -1] = -3
        rows[0, 1, 0] = 2
        with self.assertRaises(ValueError):
            restore_cells(ids, rows, None)

    def test_random_inputs_with_multiple_labels_and_partial_batches(self):
        rng = np.random.default_rng(501)
        cutoff = np.float32(np.log(.3 / .7))
        near = [np.nextafter(cutoff, np.float32(-1)), cutoff, np.nextafter(cutoff, np.float32(1))]
        for n in range(24):
            batch = 1 + n % 4
            inputs = fields(batch)
            for level in (8, 16, 32):
                scores = inputs[f"cls{level}"]
                width = 640 // level
                for index in range(batch):
                    count = int(rng.integers(0, 8 if n % 3 == 0 else 30))
                    y, x = np.divmod(rng.choice(width * width, count, replace=False), width)
                    scores[index, rng.integers(0, 80, count), y, x] = rng.choice([-1, *near, 2, 3], count)
                    scores[index, 0, y, x] = rng.choice([-5, *near, 1, 4, 4], count)
                    inputs[f"reg{level}"][index, :, y, x] = rng.uniform(-3, 80, (count, 4))
            hits = sum((inputs[f"cls{s}"].max(axis=1) >= -1).sum(axis=(1, 2)) for s in (8, 16, 32))
            overflow = bool((hits >= self.slots).any())
            self.compare(inputs, overflow)

    def test_bad_values_and_indices_are_not_used(self):
        for key in ("reg16", "cls32"):
            for bad in (np.nan, np.inf, -np.inf):
                inputs = fields(1)
                inputs[key][0, 1, 2, 3] = bad
                for model in (self.fixed, self.pairs):
                    ids, rows, dense = model.run(None, inputs)
                    with self.assertRaises(ValueError):
                        restore_cells(ids, rows, lambda: dense)
        ids, rows, dense = self.fixed.run(None, fields(1))
        for broken in (ids.astype(np.float32), ids - CELLS, ids + CELLS, ids * 0, ids[:, :-1]):
            with self.assertRaises(ValueError):
                restore_cells(broken, rows, lambda: dense)
        rows[:, 0] = 3
        for broken in (dense[:, 1:], dense.astype(np.float16), dense * np.float32(np.inf)):
            with self.assertRaises(ValueError):
                restore_cells(ids, rows, lambda: broken)

    def fake_session(self):
        # CPU 메모리에서도 바인딩 수명과 원시 출력 복사 횟수를 별도로 확인한다.
        fake = Mock()
        fake.get_outputs.return_value = self.fixed.get_outputs()

        def allocate():
            binding = Mock()
            binding.values = {}
            binding.bind_ortvalue_input.side_effect = binding.values.__setitem__
            binding.bind_ortvalue_output.side_effect = binding.values.__setitem__
            return binding

        def run(binding):
            image = binding.values["pixels"].numpy()
            batch = len(image)
            ids = np.tile(np.arange(self.slots, dtype=np.int32), (batch, 1))
            rows = np.full((batch, 84, self.slots), -5, np.float32)
            codes = image[:, 0, 0, 0]
            rows[:, 0, 0] = codes
            rows[codes == 255, 0] = 2
            binding.values[OUTPUTS[0]].update_inplace(ids)
            binding.values[OUTPUTS[1]].update_inplace(rows)
            if 255 in codes:
                dense = np.full((batch, 84, CELLS), -5, np.float32)
                dense[:, :, :self.slots] = rows
                dense[codes == 255, 0, -1] = 4
                binding.values[OUTPUTS[2]].update_inplace(dense)
                binding.copy_outputs_to_cpu.return_value = (ids, rows, dense)

        fake.io_binding.side_effect = allocate
        fake.run_with_iobinding.side_effect = run
        return fake

    def test_bound_output_reuse_partial_batches_and_concurrent_inputs(self):
        fake = self.fake_session()
        binding = FixedBinding(fake, 2, "cpu")

        def invoke(code):
            batch = np.full((1 + code % 2, *MODELS["det"][0]), code, np.uint8)
            return binding.run(batch)[0]

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(invoke, range(20)))
        self.assertEqual(fake.io_binding.call_count, 2)
        self.assertEqual(binding.dense_reads, 0)
        self.assertEqual(binding.read_bytes, 30 * self.slots * 85 * 4)
        for code, actual in enumerate(results):
            np.testing.assert_array_equal(actual[:, 2], [code] * (1 + code % 2))
        # 장치 복사 분기는 CPU 버퍼로도 순서와 횟수를 재현한다.
        binding.device = "cuda"
        values = invoke(255)
        self.assertEqual(binding.dense_reads, 1)
        self.assertEqual(len(values), (self.slots + 1) * 2)
        self.assertEqual(values[-1, 1], CELLS - 1)
        binding.buffers[2][0].copy_outputs_to_cpu.assert_called_once()
        self.assertEqual(invoke(47)[-1, 2], 47)

    def test_failed_run_discards_bound_values(self):
        fake = self.fake_session()
        binding = FixedBinding(fake, 1, "cpu")
        pixels = np.zeros((1, *MODELS["det"][0]), np.uint8)
        for bad in (pixels[:, :, 1:], pixels.astype(np.float32), np.repeat(pixels, 2, axis=0)):
            with self.assertRaises(ValueError):
                binding.run(bad)
        binding.run(pixels)
        fake.run_with_iobinding.side_effect = RuntimeError("추론 중단")
        with self.assertRaises(RuntimeError):
            binding.run(pixels)
        self.assertFalse(binding.buffers)


if __name__ == "__main__":
    unittest.main()
