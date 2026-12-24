"""CPU 모형으로 FP16 사전 변환 범위, 수치와 실패 시 원본 보존을 검사한다."""
import sys
import unittest
from unittest.mock import patch
from importlib.util import find_spec
from pathlib import Path


AVAILABLE = find_spec("torch") is not None
if AVAILABLE:
    import torch
    from torch import nn

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
    from half_weights import _fp16_enabled, prepare


@unittest.skipUnless(AVAILABLE, "로컬 PyTorch 가상 환경에서 실행하세요.")
class HalfWeightsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            with torch.autocast("cpu", dtype=torch.float16):
                result = nn.functional.linear(torch.ones(1, 4), torch.ones(1, 4))
        except RuntimeError as exc:
            raise unittest.SkipTest("CPU의 FP16 autocast를 지원하는 환경에서 실행하세요.") from exc
        if result.dtype != torch.float16:
            raise unittest.SkipTest("CPU의 FP16 autocast를 지원하는 환경에서 실행하세요.")

    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(31)
        self.det, self.pose = nn.Module(), nn.Module()
        self.det.backbone = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4))
        self.det.neck = nn.Conv2d(4, 4, 1, bias=False)
        self.det.bbox_head = nn.Conv2d(4, 4, 1)
        self.pose.backbone = nn.Conv2d(3, 4, 3, padding=1)
        self.pose.neck = nn.LayerNorm(4)
        self.pose.head = nn.Linear(4, 3)
        self.pose.data_preprocessor = nn.Conv2d(3, 3, 1)
        for model in (self.det, self.pose):
            model.eval().to(memory_format=torch.channels_last)
        self.x = torch.randn(3, 3, 6, 5).contiguous(memory_format=torch.channels_last)

    def infer(self):
        with torch.no_grad():
            with torch.autocast("cpu", dtype=torch.float16):
                feat = self.det.neck(self.det.backbone(self.x))
            boxes = self.det.bbox_head(feat.float())
            with torch.autocast("cpu", dtype=torch.float16):
                x = self.pose.data_preprocessor(self.x)
                x = self.pose.backbone(x).mean(dim=(2, 3))
                return boxes, self.pose.head(self.pose.neck(x.float()))

    def test_equivalent_inference_and_parameter_bytes(self):
        expected = self.infer()
        layers = [self.det.backbone[0], self.det.neck, self.pose.backbone, self.pose.head]
        saved = sum(2 * p.numel() for layer in layers for p in layer.parameters())
        strides = [layer.weight.stride() for layer in layers]
        stats = prepare(self.det, self.pose, self.infer)
        self.assertEqual(stats["conv2d"], 3)
        self.assertEqual(stats["linear"], 1)
        self.assertEqual(stats["saved_bytes"], saved)
        self.assertEqual(sum(s["saved_bytes"] for s in stats["by_module"].values()), saved)
        self.assertEqual(stats["by_module"]["pose.head"]["linear"], 1)
        self.assertEqual([layer.weight.stride() for layer in layers], strides)
        for layer in layers:
            self.assertTrue(all(p.dtype == torch.float16 and not p.requires_grad for p in layer.parameters()))
        for layer in (self.det.bbox_head, self.det.backbone[1], self.pose.neck, self.pose.data_preprocessor):
            self.assertTrue(all(p.dtype == torch.float32 for p in layer.parameters()))
        for old, new in zip(expected, self.infer(), strict=True):
            self.assertTrue(torch.equal(old, new))
        self.assertEqual(prepare(self.det, self.pose, self.infer)["saved_bytes"], 0)

    def test_mixed_precision_and_unseen_layers_are_excluded(self):
        def mixed():
            with torch.autocast("cpu", dtype=torch.float16):
                self.pose.head(torch.ones(1, 4))
                with torch.autocast("cpu", enabled=False):
                    self.pose.head(torch.ones(1, 4))
                self.det.bbox_head(torch.ones(1, 4, 5, 5))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                self.pose.backbone(self.x)
        self.assertEqual(prepare(self.det, self.pose, mixed)["saved_bytes"], 0)

    def test_shared_module_parameter_and_storage_aliases(self):
        self.det.alias = self.det.backbone[0]
        self.det.bbox_head.weight = self.det.neck.weight
        self.pose.register_buffer("alias", self.pose.backbone.weight.detach()[1:])
        self.pose.foreign = nn.Parameter(self.pose.head.bias.detach())
        self.assertEqual(prepare(self.det, self.pose, self.infer)["saved_bytes"], 0)
        self.assertIs(self.det.neck.weight, self.det.bbox_head.weight)
        self.assertEqual(self.pose.head.weight.dtype, torch.float32)

    def test_nonstandard_layers_and_hooks(self):
        class CustomConv(nn.Conv2d):
            pass

        self.pose.backbone = CustomConv(3, 4, 3, padding=1).eval()
        self.det.neck.forward = self.det.neck.forward
        hook = self.pose.head.register_forward_hook(lambda *_: None)
        self.addCleanup(hook.remove)
        stats = prepare(self.det, self.pose, self.infer)
        self.assertEqual(list(stats["by_module"]), ["det.backbone"])
        self.assertEqual(len(self.pose.head._forward_hooks), 1)

    def test_training_and_probe_failure_leave_no_hooks_or_partial_changes(self):
        self.pose.head.train()
        with self.assertRaises(ValueError):
            prepare(self.det, self.pose, self.infer)
        self.pose.eval()

        def fail():
            self.infer()
            raise RuntimeError("워밍업 실패")

        with self.assertRaises(RuntimeError):
            prepare(self.det, self.pose, fail)
        for model in (self.det, self.pose):
            self.assertTrue(all(not layer._forward_hooks for layer in model.modules()))
            self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))

    def test_legacy_cuda_query_uses_no_device_argument(self):
        with patch("half_weights.torch", spec=["get_autocast_gpu_dtype", "is_autocast_enabled", "float16"]) as api:
            api.float16 = torch.float16
            api.get_autocast_gpu_dtype.return_value = torch.float16
            api.is_autocast_enabled.return_value = True
            self.assertTrue(_fp16_enabled("cuda"))
            api.is_autocast_enabled.assert_called_once_with()
            api.get_autocast_gpu_dtype.return_value = torch.bfloat16
            self.assertFalse(_fp16_enabled("cuda"))

    def test_training_change_during_probe_is_rejected(self):
        def changing():
            self.infer()
            self.det.train()
        with self.assertRaises(ValueError):
            prepare(self.det, self.pose, changing)
        self.assertEqual(self.pose.head.weight.dtype, torch.float32)

    def test_overflow_is_atomic(self):
        with torch.no_grad():
            self.pose.head.weight[0, 0] = 70000
        with self.assertRaises(ValueError):
            prepare(self.det, self.pose, self.infer)
        for model in (self.det, self.pose):
            self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
