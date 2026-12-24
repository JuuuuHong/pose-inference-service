"""가짜 엔진과 실제 전처리를 조합해 실험과 서버의 공통 구성 경로를 검사한다."""
from hashlib import sha256
import importlib.util
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import l4_refine as suite
import l4_refine_report as judge
import trt_pipeline as runtime


class CPUReference:
    def __init__(self):
        self.fixed_detector = SimpleNamespace()

    def __call__(self, images):
        from test_trt_precision import reference
        self.fixed_detector.read_bytes += 36 * len(images)
        self.output_bytes["pose"] += 1596 * len(images)
        return reference(images)


AVAILABLE = all(importlib.util.find_spec(n) for n in ("torch", "cv2", "numpy", "onnx", "onnxruntime"))


@unittest.skipUnless(AVAILABLE, "ONNX 환경에서 실행")
class EngineTest(unittest.TestCase):
    def test_measurement_uses_service_builder_and_clears_warmup(self):
        import torch
        import fast_jpeg
        import onnx_bench
        from test_direct_trt import direct, paired, mock_graphs
        from test_trt_precision import photos
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cpu_buffer = fast_jpeg.PinnedInputs
        samples = photos(3, 5, 7, 3)
        provider = dict(use_tf32=False, io_binding=True, dedicated_stream=True, warmup_batches=[1, 2, 3, 4],
                        convolutions={"CUDAExecutionProvider": 2})
        receipt = dict(det=dict(provider, summary_bytes=36, per_image=True, ranked_sha256="a" * 64), pose=provider)
        with (paired(maximum=4, optimum=4) as (folder, build), mock_graphs(),
              patch.object(torch.cuda, "synchronize"),
              patch.object(onnx_bench, "prepare", return_value=(CPUReference(), receipt)) as ort,
              patch.object(fast_jpeg, "PinnedInputs", side_effect=lambda m, maximum: cpu_buffer(
                  m, maximum, pin_memory=False)),
              patch.dict(judge.selective.SOURCE, {s: sha256(s.encode()).hexdigest() for s in ("det", "pose")})):
            factory = runtime.Engines(samples, pool=direct.EnginePool(), cache=folder)
            for name in ("plain", "pinned", "graphs", "cautious", "paired", "weak", "strict"):
                config = suite.configurations()[name]
                model, placement = factory.prepare(name)
                self.assertEqual(model.execution([])["fallback"]["calls"]["received"], 0)
                if placement["input"] is not None:
                    self.assertFalse(placement["input"]["pinned"])
                model(samples)
                model(samples[:2])
                sizes = [4, 2]
                execution = model.execution(sizes)
                if config["rule"] != "off":
                    self.assertGreater(execution["fallback"]["calls"]["repeated"], 0)
                    self.assertEqual(placement["reference_reused"], name != "cautious")
                else:
                    self.assertIsNone(execution["reference"])
                data, stats = json.loads(json.dumps([placement, execution]))
                judge.check_fallback(config, sizes, stats, data)
                for step in ("det", "pose"):
                    p = data["fast"][step]
                    judge.check_stage(step, p, stats["fast"][step], config, sizes, p["runtime"])
                model.reset_counters()
                self.assertEqual(model.execution([])["fast"]["det"]["images"], 0)
            self.assertEqual(build.call_count, 2)
            ort.assert_called_once_with("cuda-ranked", 2, (1, 2, 3, 4), samples, compact=True, packaged=True)


if __name__ == "__main__":
    unittest.main()
