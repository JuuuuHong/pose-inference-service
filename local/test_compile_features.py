"""CPU의 작은 FX 모형으로 특징 추출 경계와 컴파일 계측을 검사한다."""
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


AVAILABLE = find_spec("torch") is not None
if AVAILABLE:
    import torch
    from torch import nn

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
    from compile_features import install

    class Detector(nn.Module):
        def extract_feat(self, tensor):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                x = tensor @ tensor.t()
            return (x.float(),)

        def forward(self, tensor):
            return self.extract_feat(tensor)[0] + 2

    class Pose(nn.Module):
        def extract_feat(self, tensor):
            return tensor @ tensor.t()

        def forward(self, tensor):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return self.extract_feat(tensor)


@unittest.skipUnless(AVAILABLE, "로컬 PyTorch 가상 환경에서 실행하세요.")
class CompileFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.det, self.pose = Detector().eval(), Pose().eval()
        self.x = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 17
        # 실제 코드 생성기 대신 FX 해석기로만 실행한다.
        backend = patch("compile_features._inductor", return_value=self.interpreter)
        self.backend = backend.start()
        self.addCleanup(backend.stop)

    @staticmethod
    def interpreter(graph, inputs):
        return torch.fx.Interpreter(graph).run

    def test_fullgraph_counts_and_autocast_boundaries(self):
        expected = self.det(self.x), self.pose(self.x)
        with patch("compile_features.torch.compile", wraps=torch.compile) as compiler:
            helper = install(self.det, self.pose)
        self.assertEqual(compiler.call_count, 2)
        for call in compiler.call_args_list:
            self.assertTrue(call.kwargs["fullgraph"])
            self.assertFalse(call.kwargs["dynamic"])
        with self.assertRaises(RuntimeError):
            helper.stats()
        for _ in range(2):
            det = self.det(self.x)
            pose = self.pose(self.x)
            self.assertTrue(torch.equal(det, expected[0]))
            self.assertTrue(torch.equal(pose, expected[1]))
            self.assertEqual(det.dtype, torch.float32)
            self.assertEqual(pose.dtype, torch.bfloat16)
        stats = helper.stats()
        for key in ("det", "pose"):
            self.assertEqual(stats[key], dict(compiles=1, executions=2, calls=2))
        self.det(self.x[:1])
        self.assertEqual(helper.stats()["det"]["compiles"], 2)
        self.assertEqual(helper.stats()["pose"], stats["pose"])

    def test_fp16_internal_and_external_autocast(self):
        def detector(x):
            with torch.autocast("cpu", dtype=torch.float16):
                return (x @ x.t(),)

        try:
            ref = detector(self.x)[0]
        except RuntimeError as exc:
            self.skipTest(f"로컬 CPU가 FP16 autocast를 지원하지 않습니다. {exc}")
        if ref.dtype != torch.float16:
            self.skipTest("로컬 CPU가 FP16 autocast를 지원하지 않습니다.")
        self.det.extract_feat = detector
        helper = install(self.det, self.pose)
        detected = self.det.extract_feat(self.x)[0]
        with torch.autocast("cpu", dtype=torch.float16):
            posed = self.pose.extract_feat(self.x)
        for value in (detected, posed):
            self.assertEqual(value.dtype, torch.float16)
            self.assertTrue(torch.equal(value, ref))
        self.assertEqual(helper.stats()["pose"]["executions"], 1)

    def test_eager_bypass_invalidates_the_measurement(self):
        with patch("compile_features.torch.compile", side_effect=lambda extract, **_: extract):
            helper = install(self.det, self.pose)
        with self.assertRaisesRegex(RuntimeError, "그래프"):
            self.det(self.x)
        with self.assertRaisesRegex(RuntimeError, "무효"):
            self.det(self.x)
        with self.assertRaises(RuntimeError):
            helper.stats()

    def test_backend_cannot_return_the_original_forward(self):
        self.backend.return_value = lambda graph, inputs: graph.forward
        helper = install(self.det, self.pose)
        with self.assertRaisesRegex(RuntimeError, "컴파일 결과"):
            self.det(self.x)
        with self.assertRaises(RuntimeError):
            helper.stats()

    def test_graph_break_and_backend_failure_are_not_retried_eagerly(self):
        def split(tensor):
            x = tensor + 1
            torch._dynamo.graph_break()
            return x * 2

        self.det.extract_feat = split
        helper = install(self.det, self.pose)
        with self.assertRaises(RuntimeError):
            self.det(self.x)
        with self.assertRaises(RuntimeError):
            helper.stats()

    def test_eager_bypass_after_success_invalidates_old_counts(self):
        helper = install(self.det, self.pose)
        self.det(self.x)
        self.pose(self.x)
        self.assertEqual(helper.stats()["det"]["calls"], 1)
        with patch.object(self.det.extract_feat, "compiled", return_value=(self.x,)):
            with self.assertRaisesRegex(RuntimeError, "그래프"):
                self.det(self.x)
        with self.assertRaises(RuntimeError):
            helper.stats()

    def test_setup_error_leaves_extract_methods_unchanged(self):
        before = self.det.extract_feat, self.pose.extract_feat
        with patch("compile_features.torch.compile", side_effect=(lambda x: x, RuntimeError("준비 실패"))):
            with self.assertRaisesRegex(RuntimeError, "준비 실패"):
                install(self.det, self.pose)
        self.assertEqual(before, (self.det.extract_feat, self.pose.extract_feat))

    def test_reject_training_duplicate_install_and_shared_models(self):
        with self.assertRaises(ValueError):
            install(self.det.train(), self.pose)
        self.det.eval()
        with self.assertRaises(ValueError):
            install(self.det, self.det)
        install(self.det, self.pose)
        with self.assertRaises(ValueError):
            install(self.det, self.pose)


if __name__ == "__main__":
    unittest.main()
