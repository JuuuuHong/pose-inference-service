"""관절 신뢰도와 이동 칸 수, 적용 규칙 및 추가 추론의 실측 집계를 따로 검사한다."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import peak_policy
import request_rate


AVAILABLE = find_spec("numpy") is not None
EXPORT = AVAILABLE and all(find_spec(n) is not None for n in ("cv2", "torch", "onnx", "onnxruntime"))
if AVAILABLE:
    import numpy as np
    import blend_engine
    import test_trt_precision as doubles

    class Peaks(doubles.Double):
        peak_features = True

        def estimate_poses(self, rows, mark=None):
            signals = np.zeros((len(rows), 139), dtype=np.float32)
            signals[:, :133] = .8
            for i, (image, _) in enumerate(rows):
                if doubles.value(image) == 1:
                    signals[i, 133] = 160
                if doubles.value(image) == 2:
                    signals[i, :133] = .29
                if doubles.value(image) == 3:
                    signals[i, :133] = .45
                    signals[i, 135] = 30
            self.publish("pose", signals)
            if mark:
                mark("pose_forward")
            return [doubles.prediction(doubles.value(im)) for im, _ in rows]


@unittest.skipUnless(AVAILABLE, "NumPy 필요")
class BlendTests(unittest.TestCase):
    def setUp(self):
        self.fast = Peaks()
        self.model = blend_engine.Engine(self.fast, doubles.reference, "margin", "off", 2)

    def test_order_and_reset(self):
        images = doubles.photos(1, 2, 3, 4)
        with peak_policy.observe() as rows:
            result = self.model(images)
        self.assertEqual(result, list(map(doubles.prediction, [101, 102, 103, 4])))
        self.assertEqual(len(rows), 4)
        self.assertEqual([peak_policy.decision("margin", r) for r in rows], [True] * 3 + [False])
        stats = self.model.execution([4])
        self.assertEqual(stats["fallback"]["batches"]["retry"], {2: 1, 1: 1})
        request_rate.verify(stats["routes"], "margin", "off", arrivals=0, sizes=[4], repeated=3)
        self.model.reset_counters()
        for i in range(25):
            self.model.on_arrival(i / 500)
        self.assertEqual(self.model(images), list(map(doubles.prediction, [1, 2, 3, 4])))
        stats = self.model.execution([4])
        request_rate.verify(stats["routes"], "margin", "off", arrivals=25, sizes=[4], repeated=0)
        self.assertEqual(stats["routes"]["modes"]["busy"]["images"], 4)
        self.assertEqual(stats["fallback"]["calls"]["retry_batches"], 0)

    def test_worker_switch_while_busy(self):
        images = doubles.photos(1, 3)
        batch_a = self.model.detect_people(images)
        batch_b = self.model.detect_people(images)
        def mark(step):
            if step == "pose_forward":
                for i in range(100):
                    self.model.on_arrival(i / 750)
        a = self.model.estimate_poses(batch_a, mark)
        b = self.model.estimate_poses(batch_b)
        self.assertEqual(a, [doubles.prediction(101), doubles.prediction(103)])
        self.assertEqual(b, [doubles.prediction(1), doubles.prediction(3)])
        actual = self.model.execution([2, 2])
        self.assertEqual(actual["fallback"]["reasons"], {"margin": 2})
        request_rate.verify(actual["routes"], "margin", "off", arrivals=100, sizes=[2, 2], repeated=2)

    def test_bad_scores_and_invalid_flags(self):
        with self.assertRaises(ValueError):
            blend_engine.Engine(doubles.Double(), doubles.reference, "margin", "off", 1)
        with self.assertRaises(ValueError):
            blend_engine.Engine(self.fast, doubles.reference, "margin", "bogus", 1)
        d = SimpleNamespace(box=np.array([1, 3, 1, 3]))
        with self.assertRaises(ValueError):
            blend_engine.impact([d], np.ones((1, 6), np.float32))
        self.fast.estimate_poses = doubles.Double.estimate_poses.__get__(self.fast)
        with self.assertRaises(ValueError):
            self.model(doubles.photos(0))
        with self.assertRaises(RuntimeError):
            self.model.execution([1])
        self.model.reset_counters()

    def test_aborted_retry(self):
        def reject(items):
            raise ArithmeticError()
        model = blend_engine.Engine(self.fast, reject, "margin", "off", 1)
        with self.assertRaises(ArithmeticError):
            model(doubles.photos(1, 2))
        with self.assertRaises(RuntimeError):
            model.execution([2])
        model.reset_counters()
        self.assertEqual(model(doubles.photos(4)), [doubles.prediction(4)])

    @unittest.skipUnless(EXPORT, "ONNX·Torch 환경 필요")
    def test_device_summary_and_physical_units(self):
        import direct_trt as direct
        import peak_graph
        import torch
        rng = torch.Generator().manual_seed(3911)
        stage = direct._Stage.__new__(direct._Stage)
        stage.name = "pose"
        stage.source = range(2)
        stage.confidence = stage.peak_features = True
        stage.read_bytes = 0
        axes = tuple(torch.rand((2, 133, s), generator=rng) for s in (576, 768, 576))
        storage = torch.cat([v.flatten() for v in axes])
        packed = direct._pose_summary(axes, storage, confidence=True, peak_features=True)
        regular = direct._pose_summary(axes, storage, confidence=True)
        coords, scores = stage._result(packed, None)
        self.assertEqual(stage.read_bytes, 2 * (133 * 4 + 6) * 4)
        self.assertEqual(scores.shape, (2, 139))
        np.testing.assert_array_equal(coords, regular[:, :, :3].numpy())
        np.testing.assert_array_equal(scores[:, :133], regular[:, :, 3].numpy())
        boxes = [SimpleNamespace(box=np.array(x, np.float32)) for x in ((0, 0, 384, 100), (30, 50, 100, 450))]
        shifts = blend_engine.impact(boxes, scores[:, 133:])
        expected = torch.tensor([[480 / 576, 640 / 768, 2174.4869 / 288],
                                 [375 / 576, 500 / 768, 2174.4869 / 288]], dtype=torch.float64)
        wanted = peak_graph.signals(axes, expected).numpy()
        np.testing.assert_allclose(np.column_stack([shifts[k] for k in peak_policy.SIGNALS]),
                                   wanted, rtol=1e-6, atol=1e-6)
        packed.fill_(0)
        self.assertTrue(scores[:, :133].all())
        with self.assertRaises(ValueError):
            stage._result(regular, None)
        with self.assertRaises(ValueError):
            direct._pose_summary(axes, storage, peak_features=True)


if __name__ == "__main__":
    unittest.main()
