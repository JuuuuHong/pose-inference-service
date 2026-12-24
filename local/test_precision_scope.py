"""실제 이미지나 모델 없이 작은 CPU 모형으로 정밀도 전환을 검증한다."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch


AVAILABLE = find_spec("torch") is not None
if AVAILABLE:
    import torch
    from torch import nn

    if __package__:
        from . import precision_scope as ps
    else:
        import precision_scope as ps


    class RTMCCBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.eye(256))

        def forward(self, x):
            return torch.bmm(x, self.weight.expand(x.size(0), -1, -1))


    class RTMW3DHead(nn.Module):
        input_size = (288, 384, 288)
        out_channels = 133
        simcc_split_ratio = 2.

        def __init__(self):
            super().__init__()
            self.first = nn.Linear(256, 256, bias=False)
            self.gau = RTMCCBlock()
            self.axes = nn.ModuleList(nn.Linear(256, size * 2, bias=False) for size in self.input_size)
            with torch.no_grad():
                self.first.weight.copy_(torch.eye(256))
                for axis in self.axes:
                    axis.weight.zero_()
                    # 두 번째 점수가 FP16에서만 첫 번째와 같아진다.
                    axis.weight[0, 0], axis.weight[1, 0] = 1., 1.0002

        def forward(self, features):
            x = self.first(features[0])
            y = self.gau(x)
            self.seen = (features[0].dtype, x.dtype, y.dtype)
            return tuple(layer(y) for layer in self.axes)

        def predict(self, features):
            return self.forward(features)


    class Neck(nn.Module):
        def __init__(self):
            super().__init__()
            self.mix = nn.Linear(1, 1)
            self.out_convs = nn.ModuleList(nn.Linear(1, 1) for _ in range(3))

        def forward(self, xs, *, extra):
            mixed = self.mix(xs[0])
            self.seen = (xs[0].dtype, extra["float"][0].dtype, extra["index"].dtype, mixed.dtype)
            return tuple(layer(mixed) for layer in self.out_convs)


@unittest.skipUnless(AVAILABLE, "로컬 PyTorch 환경에서 실행하세요.")
class PrecisionScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)
        try:
            with torch.autocast("cpu", dtype=torch.float16):
                y = nn.functional.linear(torch.ones(1, 1), torch.ones(1, 1))
        except RuntimeError as exc:
            raise unittest.SkipTest("CPU FP16 autocast가 필요합니다.") from exc
        if y.dtype != torch.float16:
            raise unittest.SkipTest("CPU FP16 autocast가 필요합니다.")

    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(1)
        det, pose = nn.Module(), nn.Module()
        det.backbone = nn.Linear(1, 1)
        det.neck = Neck()
        det.bbox_head = nn.Linear(1, 1)
        self.head = pose.head = RTMW3DHead()
        self.model = SimpleNamespace(direct=True, half=True, det=det.eval(), pose=pose.eval(),
                                     pose_graph=None, det_graph=None, compiled=None)
        self.features = (torch.ones(1, 1, 256).half(),)

    def run_pose(self):
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
            return self.head.predict(self.features)

    def run_detector(self):
        det = self.model.det
        with torch.no_grad():
            with torch.autocast("cpu", dtype=torch.float16):
                x = det.backbone(torch.ones(1, 1))
                out = det.neck((x,), extra={"float": [x], "index": torch.ones(1, dtype=torch.long)})
                self.assertEqual(x.dtype, torch.float16)
                self.assertTrue(all(t.dtype == torch.float32 for t in out))
                self.assertEqual(det.backbone(torch.ones(1, 1)).dtype, torch.float16)
            self.assertEqual(det.bbox_head(out[0].float()).dtype, torch.float32)

    def test_bins_restore_lost_argmax_without_recomputing_backbone(self):
        with torch.no_grad():
            reference = self.head.predict((self.features[0].float(),))
        base = self.run_pose()
        self.assertTrue(all(axis.float().argmax(-1).item() == 0 for axis in base))
        original = {k: v.clone() for k, v in self.head.state_dict().items()}
        with ps.install(self.model) as scope:
            with self.assertRaises(RuntimeError):
                scope.stats()
            for actual, expected in zip(self.run_pose(), reference, strict=True):
                self.assertEqual(actual.dtype, torch.float32)
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(actual.argmax(-1).item(), 1)
            self.assertEqual(self.head.seen, (torch.float16,) * 3)
            self.assertEqual(len(scope.stats(reset=True)["layers"]), 3)
            self.run_pose()
            self.run_pose()
            for item in scope.stats()["layers"].values():
                self.assertEqual(item, dict(calls=2, half_inputs=2))
        scope.restore()
        self.assertTrue(all("forward" not in vars(layer) for layer in self.head.modules()))
        self.assertTrue(all(torch.equal(v, original[k]) for k, v in self.head.state_dict().items()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(self.run_pose(), base, strict=True)))

    def test_gau_and_head_take_effect_even_in_direct_forward(self):
        fp32, fp16 = torch.float32, torch.float16
        for mode, seen, count in (("gau", (fp16, fp16, fp32), 4), ("head", (fp32,) * 3, 1)):
            with self.subTest(mode=mode), ps.install(self.model, pose=mode) as scope:
                self.assertTrue(all(axis.dtype == fp32 for axis in self.run_pose()))
                self.assertEqual(self.head.seen, seen)
                self.assertEqual(len(scope.stats()["layers"]), count)

    def test_earlier_rounding_cannot_be_repaired_by_fp32_final_layers(self):
        with torch.no_grad():
            self.head.first.weight[1, 1] = 1.0002
            for axis in self.head.axes:
                axis.weight[1, 0], axis.weight[1, 1] = 0., 1.
        for mode, winner in (("bins", 0), ("gau", 0), ("head", 1)):
            with self.subTest(mode=mode), ps.install(self.model, pose=mode) as scope:
                self.assertTrue(all(axis.argmax(-1).item() == winner for axis in self.run_pose()))
                scope.stats()

    def test_dense_protects_input_projections_while_features_are_still_half(self):
        class Projections(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(108, 128, bias=False)
                self.b = nn.Linear(432, 128, bias=False)
                with torch.no_grad():
                    self.a.weight.zero_()
                    self.a.weight[0, 0], self.a.weight[1, 0] = 1., 1.0002

            def forward(self, x):
                return torch.cat((self.a(x[..., :108]), self.b(nn.functional.pad(x, (0, 176)))), -1)

        with self.assertRaises(ValueError):
            ps.install(self.model, pose="dense")
        self.head.first = Projections().eval()
        with torch.no_grad():
            for axis in self.head.axes:
                axis.weight[1, 0], axis.weight[1, 1] = 0., 1.
        for mode, winner in (("gau", 0), ("dense", 1)):
            with self.subTest(mode=mode), ps.install(self.model, pose=mode) as scope:
                self.assertTrue(all(axis.argmax(-1).item() == winner for axis in self.run_pose()))
                self.assertEqual(self.head.seen[0], torch.float16)
                self.assertEqual(len(scope.stats()["layers"]), 6 if mode == "dense" else 4)

    def test_detector_outputs_or_neck_preserve_kwargs_and_autocast_scope(self):
        for mode, before, count in (("outputs", torch.float16, 3), ("neck", torch.float32, 1)):
            with self.subTest(mode=mode), ps.install(self.model, pose="off", detector=mode) as scope:
                self.run_detector()
                self.assertEqual(self.model.det.neck.seen, (before, before, torch.int64, before))
                self.assertEqual(len(scope.stats()["layers"]), count)
                self.assertTrue(all(axis.dtype == torch.float16 for axis in self.run_pose()))

    def test_combined_measurement_counts_detector_and_pose_independently(self):
        with ps.install(self.model, detector="neck") as scope:
            self.run_detector()
            with self.assertRaises(RuntimeError):
                scope.stats()
            self.run_pose()
            self.run_detector()
            self.assertEqual(scope.stats()["layers"]["det.neck"]["calls"], 2)
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
                self.head.axes[1](self.features[0])
            with self.assertRaises(RuntimeError):
                scope.stats()

    def test_preconverted_or_unknown_structure_leaves_all_layers_untouched(self):
        self.model.det.neck.half()
        with self.assertRaisesRegex(ValueError, "preconvert_half"):
            ps.install(self.model, detector="neck")
        self.assertTrue(all("forward" not in vars(layer) for layer in self.head.modules()))
        self.head.axes[2] = nn.Linear(256, 4).eval()
        with self.assertRaises(ValueError):
            ps.install(self.model)
        self.assertFalse(hasattr(self.model, "_precision_scope"))

    def test_guards_and_unaffected_paths(self):
        for bad in (dict(pose="off"), dict(pose="other"), dict(detector="other")):
            with self.assertRaises(ValueError):
                ps.install(self.model, **bad)
        for attr in ("direct", "half", "pose_graph"):
            with patch.object(self.model, attr, False if attr != "pose_graph" else object()):
                with self.assertRaises(ValueError):
                    ps.install(self.model)
        for attr in ("det_graph", "compiled"):
            with patch.object(self.model, attr, object()):
                with self.assertRaises(ValueError):
                    ps.install(self.model, detector="outputs")
                with ps.install(self.model) as scope:
                    self.run_pose()
                    scope.stats()
                    with self.assertRaises(ValueError):
                        ps.install(self.model, pose="head")
        self.model.pose.train()
        with self.assertRaises(ValueError):
            ps.install(self.model)

    def test_original_instance_forward_restored_after_failure(self):
        original = self.head.forward
        self.head.forward = original
        with self.assertRaisesRegex(RuntimeError, "예외"):
            with ps.install(self.model, pose="head"):
                self.run_pose()
                raise RuntimeError("측정 중 예외")
        self.assertIs(self.head.forward, original)
        with ps.install(self.model, pose="head") as scope:
            self.run_pose()
            with self.assertRaises(RuntimeError):
                self.head.forward(self.features)
            with self.assertRaises(RuntimeError):
                scope.stats()

    def test_partial_installation_rolls_back_and_external_change_is_preserved(self):
        class Locked(nn.Linear):
            def __setattr__(self, name, value):
                if name == "forward":
                    raise RuntimeError("교체 불가")
                super().__setattr__(name, value)

        last = self.head.axes[2]
        self.head.axes[2] = Locked(256, 576).eval()
        with self.assertRaisesRegex(RuntimeError, "교체 불가"):
            ps.install(self.model)
        self.assertTrue(all("forward" not in vars(layer) for layer in self.head.modules()))
        self.assertFalse(hasattr(self.model, "_precision_scope"))
        self.head.axes[2] = last
        original = last.forward
        scope = ps.install(self.model)
        self.run_pose()
        last.forward = original
        with self.assertRaises(RuntimeError):
            scope.restore()
        self.assertIs(last.forward, original)
        self.assertNotIn("forward", vars(self.head.axes[0]))
        with self.assertRaises(RuntimeError):
            scope.stats()

    def test_output_must_really_be_fp32(self):
        original = self.head.forward
        self.head.forward = lambda *args: tuple(t.half() for t in original(*args))
        with ps.install(self.model, pose="head") as scope:
            with self.assertRaisesRegex(RuntimeError, "출력"):
                self.run_pose()
            with self.assertRaises(RuntimeError):
                scope.stats()

    def test_report_after_restore_has_no_model_references(self):
        with ps.install(self.model) as scope:
            self.run_pose()
            report = scope.stats()
        self.assertEqual(scope.stats(), report)
        self.assertIsNone(scope.model)
        for guard in scope.guards:
            self.assertIsNone(guard.original)
            self.assertIsNone(guard.layer)

    def test_legacy_cuda_autocast_api(self):
        with patch.object(ps, "torch", spec=["get_autocast_gpu_dtype", "is_autocast_enabled", "float16"]) as api:
            api.float16 = torch.float16
            api.get_autocast_gpu_dtype.return_value = torch.float16
            api.is_autocast_enabled.return_value = True
            self.assertTrue(ps._half_enabled("cuda"))
            api.is_autocast_enabled.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
