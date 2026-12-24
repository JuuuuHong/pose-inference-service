"""점수·박스·클래스 한계의 경계 사례와 입력 버퍼 재사용을 원래 판정기와 대조한다."""
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch


AVAILABLE = all(find_spec(n) is not None for n in ("numpy", "onnx", "onnxruntime", "torch", "cv2"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import TensorProto, helper, numpy_helper
    import onnx_best as best
    from onnx_compact import compact_graph
    from onnx_cpu import OnnxModel
    from onnx_export import MODELS
    from onnx_fixed import pad_batch


def session(model):
    onnx.checker.check_model(model, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def detector(*, ranked=False):
    """첫 픽셀을 상자 거리로 사용하는 소형 모델로 실제 바인딩 API를 실행한다."""
    model = best.raw_head()
    g = model.graph
    del g.input[:]
    g.input.append(helper.make_tensor_value_info("pixels", TensorProto.UINT8, ["batch", 640, 640, 3]))

    def const(name, value, dtype):
        g.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(kind, name, *args, **attrs):
        g.node.append(helper.make_node(kind, args, [name], **attrs))
        return name

    flat = op("Reshape", "flat", "pixels", const("dims", [0, -1], np.int64))
    pixel = op("Gather", "pixel", flat, const("first", 0, np.int64), axis=1)
    raw = op("Cast", "number", pixel, to=TensorProto.FLOAT)
    value = op("Reshape", "value", raw, const("shape", [0, 1, 1, 1], np.int64))
    zero = op("Mul", "zero", value, const("factor", 0, np.float32))
    for key, field in best.synthetic("normal").items():
        is_score = key.startswith("cls")
        source = field if is_score else np.zeros_like(field)
        op("Add", key, const("base_" + key, source, np.float32), zero if is_score else value)
    return best.best_graph(model, ranked=ranked)


@unittest.skipUnless(AVAILABLE, "별도 ONNX 가상 환경에서 실행하세요.")
class BestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.head = session(best.best_graph(best.raw_head()))
        cls.ranked = session(best.best_graph(best.raw_head(), ranked=True))
        cls.compact = session(compact_graph(best.raw_head(), "det"))
        cls.pixels = session(detector())

    def setUp(self):
        self.model = OnnxModel.__new__(OnnxModel)
        self.model.cfg = dict(strides=[8, 16, 32], threshold=.3, nms_pre=30000, max_per_img=300, iou=.65)

    def compare(self, fields, expect_read=None, *, ranked=False):
        meta, values, raw = (self.ranked if ranked else self.head).run(None, fields)
        cutoff = np.float32(-1)
        if ranked:
            cutoff = np.clip(np.minimum(values[:, 0] - 1, values[:, 1]), -1, 8)[:, None, None]
        np.testing.assert_array_equal(meta[:, 2], (raw[:, :80] >= cutoff).sum(axis=(1, 2)))
        self.assertEqual(meta.nbytes + values.nbytes, 36 * len(meta))
        fallback = Mock(return_value=raw)
        cfg = self.model.cfg
        rows = best.restore_cells(meta, values, fallback, max_per_img=cfg["max_per_img"], nms_pre=cfg["nms_pre"])
        if expect_read is not None:
            self.assertEqual(fallback.call_count, int(expect_read))
        if fallback.called:
            np.testing.assert_array_equal(rows, self.compact.run(None, fields)[0])
        arrays = [torch.from_numpy(fields[k]) for k in MODELS["det"][1]]
        images = [np.empty((640, 640, 3), np.uint8)] * len(meta)
        inverses = [np.ones(4, np.float32)] * len(meta)
        self.model.compact = False
        expected = self.model.boxes((arrays[:3], arrays[3:]), images, inverses)
        self.model.compact = True
        actual = self.model.boxes(torch.from_numpy(rows), images, inverses)
        np.testing.assert_array_equal(actual, expected)
        return actual

    def test_independent_head_and_conversion_match(self):
        converted = session(best.from_compact(compact_graph(best.raw_head(), "det")))
        fields = best.synthetic("normal")
        for a, b in zip(self.head.run(None, fields), converted.run(None, fields), strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertFalse({"NonZero", "GatherND"} & {n.op_type for n in best.best_graph(best.raw_head()).graph.node})
        with self.assertRaises(ValueError):
            best.from_compact(best.raw_head())
        with self.assertRaises(ValueError):
            best.best_graph(compact_graph(best.raw_head(), "det"))

    def test_normal_empty_and_recovery_cases(self):
        for mode, restored, box in (("normal", False, [76, 44, 84, 52]), ("empty", False, [0, 0, 640, 640]),
                                    ("tie", True, [132, 36, 140, 44]), ("invalid", True, [156, 92, 164, 100]),
                                    ("saturated", True, [0, 0, 640, 640])):
            result = self.compare(best.synthetic(mode), restored)
            np.testing.assert_array_equal(result, [box])
            self.compare(best.synthetic(mode), restored, ranked=True)

    def test_rank_only_excludes_boxes_strictly_below_top_person(self):
        fields = best.synthetic("saturated")
        # 300개 상자가 다른 클래스에 있어도 모두 낮은 점수라면 순위에 영향을 줄 수 없다.
        fields["cls16"][0, 0, 3, 5:7] = [7, 6.5]
        self.compare(fields, True)
        self.compare(fields, False, ranked=True)
        # 동점과 포화 영역은 반드시 전체 출력을 다시 본다.
        for top, second, competing in ((7, 6.5, 7), (30, 9, 13), (100, 10, 8)):
            fields["cls16"][0, 0, 3, 5:7] = [top, second]
            fields["cls8"][fields["cls8"] > -1] = competing
            self.compare(fields, True, ranked=True)

    def test_ranked_tie_with_low_scores_on_another_level(self):
        # 공식 MMDetection CPU의 불안정 정렬은 낮은 점수 15개만으로 동점 순서가 달라진다.
        # 여기서는 전체 ONNX 출력과 같은 CPU 판정을 검사한다. 공식 정렬과의 동일성은 보장하지 않는다.
        fields = best.synthetic("empty")
        for stride in (8, 16, 32):
            fields[f"reg{stride}"].fill(3)
        fields["cls16"][0, 1].reshape(-1)[121:136] = -4
        fields["cls8"][0, 0, 1, 1:3] = 2
        np.testing.assert_array_equal(self.compare(fields, True, ranked=True), [[5, 5, 11, 11]])
        fields["cls8"][0, 0, 1, 2] = 2.00002
        np.testing.assert_array_equal(self.compare(fields, False, ranked=True), [[13, 5, 19, 11]])

    def test_ranked_exact_global_and_per_level_caps(self):
        for count in (298, 299, 300):
            fields = best.synthetic("empty")
            cells = np.arange(count)
            fields["cls8"][0, 1, 2 + cells // 75, 1 + cells % 75] = 5
            fields["cls16"][0, 0, 3, 5] = 2
            box = self.compare(fields, count + 1 >= 300, ranked=True)
            np.testing.assert_array_equal(box, [[0, 0, 640, 640] if count >= 300 else [76, 44, 84, 52]])
        # 한 레벨에서 30,000개를 먼저 자른 다음 면적이 0인 경쟁 박스를 지우는 순서를 확인한다.
        for count in (29999, 30000):
            fields = best.synthetic("empty")
            fields["cls8"][0, 1:].reshape(-1)[:count] = 5
            fields["reg8"].fill(0)
            fields["cls8"][0, 0, 78, 1] = 2
            fields["reg8"][0, :, 78, 1] = 4
            box = self.compare(fields, True, ranked=True)
            np.testing.assert_array_equal(box, [[0, 0, 640, 640] if count == 30000 else [4, 620, 12, 628]])

    def test_ranked_limit_keeps_every_candidate_that_might_tie(self):
        rng = np.random.default_rng(924)
        peaks = np.r_[np.linspace(-.848, 12, 2000), [18, 40, 100]].astype(np.float32)
        runner = peaks - rng.uniform(0, 2, len(peaks)).astype(np.float32)
        lower = np.clip(np.minimum(peaks - 1, runner), -1, 8)
        below = np.nextafter(lower, np.float32(-np.inf))
        # 보수적으로 제외한 로짓이 FP32 sigmoid에서 1위와 같아질 수 없어야 한다.
        gap = torch.from_numpy(peaks).sigmoid() - torch.from_numpy(below).sigmoid()
        self.assertGreater(gap.min().item(), 1e-4)

    def test_all_labels_count_before_cap_and_nms_pre(self):
        for key in ("max_per_img", "nms_pre"):
            self.model.cfg[key] = 66
            self.compare(best.synthetic("normal"), True)
            self.model.cfg[key] = 67
            self.compare(best.synthetic("normal"), False)
            self.model.cfg[key] = 300
        fields = best.synthetic("empty")
        for name, values in fields.items():
            if name.startswith("cls"):
                values.fill(-1)
        meta = self.head.run(None, fields)[0]
        self.assertEqual(meta[0, 2], best.CELLS * 80)

    def test_threshold_saturated_sigmoid_and_small_boxes(self):
        fields = best.synthetic("empty")
        cutoff = np.float32(np.log(.3/.7))
        for x in (np.nextafter(cutoff, np.float32(-1)), cutoff, np.nextafter(cutoff, np.float32(0))):
            fields["cls8"][0, 0, 3, 1] = x
            self.compare(fields, True)
        fields["cls8"][0, 0, 3, 1:3] = [19, 31]
        self.compare(fields, True)
        fields = best.synthetic("normal")
        fields["cls8"][0, 0, 0, 0] = 6
        fields["reg8"][0, :, 0, 0] = [.01, .01, .01, .01]
        self.compare(fields, True)

    def test_random_many_labels_and_mixed_batches(self):
        rng = np.random.default_rng(501)
        for n in range(16):
            batch = 1 + n % 4
            fields = {k: np.repeat(v, batch, axis=0) for k, v in best.synthetic("empty").items()}
            for s in (8, 16, 32):
                scores = fields[f"cls{s}"]
                for i, logits in enumerate(scores):
                    width = 640 // s
                    count = int(rng.integers(1, 80))
                    y, x = np.divmod(rng.choice(width ** 2, count, replace=False), width)
                    logits[rng.integers(0, 80, count), y, x] = rng.uniform(-1.5, 6, count)
                    logits[0, y, x] = rng.uniform(-7, 4, count)
                    fields[f"reg{s}"][i, :, y, x] = rng.uniform(.01, 63, (count, 4))
            self.compare(fields)
            self.compare(fields, ranked=True)
        mixed = [best.synthetic(k) for k in ("normal", "tie", "empty", "invalid")]
        self.compare({k: np.concatenate([case[k] for case in mixed]) for k in mixed[0]}, True)

    def test_nonfinite_and_inconsistent_summary_never_escape(self):
        for key in MODELS["det"][1]:
            for value in (np.nan, np.inf, -np.inf):
                fields = best.synthetic("normal")
                fields[key][0, 1, 1, 1] = value
                for graph in (self.head, self.ranked):
                    meta, summary, raw = graph.run(None, fields)
                    self.assertEqual(meta[0, 2], -1)
                    with self.assertRaises(ValueError):
                        best.restore_cells(meta, summary, lambda: raw)
        fields = best.synthetic("normal")
        meta, summary, raw = self.head.run(None, fields)
        for corrupted in ([3, 3, 6], [-1, 2, 6], [8400, 3, 6], [1, 2, 0]):
            bad = np.array([corrupted], np.int32)
            np.testing.assert_array_equal(best.restore_cells(bad, summary, lambda: raw),
                                          self.compact.run(None, fields)[0])
        with self.assertRaises(ValueError):
            best.restore_cells(meta.astype(np.float32), summary, lambda: raw)

    def test_ranked_service_recovery_retains_only_the_ambiguous_photo(self):
        import tie_order
        model = self.model
        model.ranked = model.compact = True
        model.output_bytes = {"det": 0}
        session_ = session(detector(ranked=True))
        model.fixed_detector = best.BestBinding(session_, 2, "cpu", per_image=True)
        data = torch.full((2, *MODELS["det"][0]), 4, dtype=torch.uint8)
        data[1].zero_()
        result = model.det(data)
        self.assertEqual(set(result.raw), {1})
        self.assertEqual(model.fixed_detector.read_bytes, 72 + 84*8400*4)
        data[1].fill_(7)
        second = model.det(data)
        self.assertEqual(second.raw, {})
        self.assertFalse(np.any(result.raw[1][80:]))
        images = [np.zeros((480, 640, 3), np.uint8)]*2
        with patch.object(tie_order, "person_box", wraps=tie_order.person_box) as recover:
            found = model.boxes(result, images, np.ones((2, 4), np.float32))
            recover.assert_called_once()
            np.testing.assert_array_equal(found[1], [0, 0, 640, 480])
        with self.assertRaises(ValueError):
            model.boxes(result, images[:1], np.ones((1, 4), np.float32))
        with self.assertRaises(ValueError):
            best.BestBinding(session_, 2, "cpu").run(data.numpy(), on_dense=Mock())

    def test_ranked_service_ties_include_all_low_background_scores(self):
        import tie_order
        from onnx_cpu import RankedOutput
        fields = best.synthetic("empty")
        for stride in (8, 16, 32):
            fields[f"reg{stride}"].fill(3)
        fields["cls8"][0, 0, 1, 1:3] = 2
        fields["cls16"][0, 1].reshape(-1)[121:136] = -4
        ids, values, full = self.ranked.run(None, fields)
        rows = best.restore_cells(ids, values, lambda: full)
        result = RankedOutput(torch.from_numpy(rows), {0: full[0]})
        self.model.ranked = self.model.compact = True
        image = np.empty((480, 640, 3), np.uint8)
        inv = np.array([[1, .75, 1, .75]], np.float32)
        expected = tie_order.person_box(*tie_order.unpack_dense(full[0]), image.shape, (1., 4/3))
        np.testing.assert_array_equal(self.model.boxes(result, [image], inv), [expected])

    def test_binding_reuse_padding_and_dense_read(self):
        binding = best.BestBinding(self.pixels, 2, "cpu", cfg=self.model.cfg)
        data = np.ones((1, 640, 640, 3), np.uint8)
        first = binding.run(data * 3)[0]
        slot = binding.buffers[1]
        second = binding.run(data * 4)[0]
        self.assertIs(binding.buffers[1], slot)
        np.testing.assert_array_equal(first[0, 82:], [3] * 4)
        np.testing.assert_array_equal(second[0, 82:], [4] * 4)
        padded = binding.run(pad_batch(data * 9, 2))[0]
        np.testing.assert_array_equal(padded[:, 0], [0, 1])
        self.assertEqual(binding.read_bytes, 4 * 36)
        self.assertEqual(binding.dense_reads, 0)
        fallback = binding.run(np.concatenate((data * 0, data * 7)))[0]
        self.assertEqual(binding.dense_reads, 1)
        self.assertEqual(binding.read_bytes, 6 * 36 + 2 * 84 * best.CELLS * 4)
        self.assertEqual(len(fallback), 132)
        np.testing.assert_array_equal(fallback[-1, 82:], [7] * 4)

    def test_ranked_binding_strided_input_and_recovery(self):
        graph = session(detector(ranked=True))
        data = np.zeros((2, *MODELS["det"][0]), np.uint8)
        data[:, -1, -1, -1] = [3, 0]
        for single in (True, False):
            binding = best.BestBinding(graph, 2, "cpu", cfg=self.model.cfg, per_image=single)
            rows, = binding.run(data[:, ::-1, ::-1, ::-1])
            self.assertEqual(binding.dense_reads, 1)
            np.testing.assert_array_equal(np.bincount(rows[:, 0].astype(int)), [1 if single else 66, 66])
            saved = rows.copy()
            changed, = binding.run(np.broadcast_to(np.uint8(6), data.shape))
            self.assertEqual(binding.dense_reads, 1)
            np.testing.assert_array_equal(changed[:, 82:], np.full((2, 4), 6, np.float32))
            np.testing.assert_array_equal(rows, saved)

    def test_mixed_batch_reads_only_ambiguous_photos_when_enabled(self):
        fields = [best.synthetic(k) for k in ("normal", "tie", "empty", "invalid")]
        inputs = {k: np.concatenate([x[k] for x in fields]) for k in fields[0]}
        meta, values, dense = self.head.run(None, inputs)
        selected = Mock(side_effect=lambda b: dense[b:b+1])
        rows = best.restore_images(meta, values, selected)
        self.assertEqual([call.args[0] for call in selected.call_args_list], [1, 3])
        reference = best.restore_cells(meta, values, lambda: dense)
        self.model.compact = True
        images = [np.empty((640, 640, 3), np.uint8)] * 4
        inv = [np.ones(4, np.float32)] * 4
        np.testing.assert_array_equal(self.model.boxes(torch.from_numpy(rows), images, inv),
                                      self.model.boxes(torch.from_numpy(reference), images, inv))

    def test_external_output_pointer_reuse_keeps_independent_results(self):
        binding = best.BestBinding(self.pixels, 4, "cpu", per_image=True)
        data = np.zeros((4, *MODELS["det"][0]), np.uint8)
        data[:, 0, 0, 0] = [3, 0, 4, 7]
        first = binding.run(data)[0]
        saved = first.copy()
        owner = binding.buffers[4][-1]
        self.assertEqual(binding.dense_reads, 1)
        self.assertEqual(binding.read_bytes, 4 * 36 + 84 * best.CELLS * 4)
        np.testing.assert_array_equal(np.bincount(first[:, 0].astype(int)), [1, 66, 1, 1])
        data[:, 0, 0, 0] = [9, 8, 0, 2]
        second = binding.run(data)[0]
        self.assertIs(owner, binding.buffers[4][-1])
        self.assertEqual(binding.dense_reads, 2)
        np.testing.assert_array_equal(np.bincount(second[:, 0].astype(int)), [1, 1, 66, 1])
        np.testing.assert_array_equal(first, saved)
        with patch.object(self.pixels, "run_with_iobinding", side_effect=RuntimeError("실행 중단")):
            with self.assertRaises(RuntimeError):
                binding.run(data)
        self.assertFalse(binding.buffers)
        np.testing.assert_array_equal(binding.run(data)[0], second)

    def test_failed_binding_and_invalid_settings(self):
        binding = best.BestBinding(self.pixels, 1, "cpu")
        data = np.ones((1, *MODELS["det"][0]), np.uint8)
        binding.run(data)
        with patch.object(self.pixels, "run_with_iobinding", side_effect=RuntimeError("실행 중단")):
            with self.assertRaises(RuntimeError):
                binding.run(data)
        self.assertFalse(binding.buffers)
        np.testing.assert_array_equal(binding.run(data * 5)[0][0, 82:], [5] * 4)
        for invalid in (data.astype(np.float32), np.repeat(data, 2, axis=0), data[:, 1:]):
            with self.assertRaises(ValueError):
                binding.run(invalid)
        with self.assertRaises(ValueError):
            best.BestBinding(self.pixels, 2, "cpu", cfg=dict(self.model.cfg, threshold=.1))

    def test_failed_external_synchronization_stops_buffer_reuse(self):
        binding = best.BestBinding(self.pixels, 1, "cpu", per_image=True)
        data = np.ones((1, *MODELS["det"][0]), np.uint8)
        binding.run(data)
        slot = binding.buffers[1]
        # 실제 장치 없이 동기화 예외 처리만 확인한다. 모든 메모리는 CPU에서 할당했다.
        binding.device = "cuda"
        with patch.object(self.pixels, "run_with_iobinding", side_effect=RuntimeError("실행 중단")), \
                patch.object(torch.cuda, "synchronize", side_effect=RuntimeError("장치 중단")):
            with self.assertRaisesRegex(RuntimeError, "동기화"):
                binding.run(data)
        self.assertFalse(binding.buffers)
        self.assertIs(binding.unsafe_buffer, slot)
        with self.assertRaisesRegex(RuntimeError, "새 검출 바인딩"):
            binding.run(data)


if __name__ == "__main__":
    unittest.main()
