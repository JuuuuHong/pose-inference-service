"""장치에 올릴 픽셀, 좌표 복원, 재추론과 동시 작업의 수명을 CPU로 확인한다."""
import sys
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from threading import Barrier, Event, get_ident
from types import SimpleNamespace
from unittest.mock import patch


AVAILABLE = all(find_spec(n) is not None for n in ("cv2", "numpy", "torch"))
ENGINES = AVAILABLE and all(find_spec(n) is not None for n in ("onnx", "onnxruntime"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cv2
    import numpy as np
    import torch
    import fast_jpeg
    import trt_stream as stream
    from trt_precision import PrecisionFallback


class Recorder:
    """두 모델의 입력을 비교하기 위한 합성 사진 전용 검사기."""
    def __init__(self):
        self.reset_counters()

    def reset_counters(self):
        self.calls = {"det": Counter(), "pose": Counter()}
        self.pixels, self.pointers = {}, {}

    def record(self, name, tensor):
        if tensor.device.type != "cpu" or tensor.dtype != torch.uint8 or not tensor.is_contiguous():
            raise AssertionError("입력 버퍼 형식이 다릅니다.")
        self.calls[name][len(tensor)] += 1
        self.pixels[name] = tensor.numpy().copy()
        self.pointers[name] = tensor.data_ptr()

    def det(self, pixels):
        self.record("det", pixels)

    def pose(self, pixels):
        self.record("pose", pixels)

    def boxes(self, output, images, inverse):
        self.inverse = inverse.copy()
        return [np.float32([-.1, .2, im.shape[1] * .87, im.shape[0] * .81]) for im in images]

    def coordinates(self, axes, centers, scales, images):
        return [(im.shape, center.tolist(), scale.tolist())
                for im, center, scale in zip(images, centers, scales, strict=True)]

    def execution(self, batches=None):
        expected = None if batches is None else Counter(batches)
        if expected is not None and any(v != expected for v in self.calls.values()):
            raise AssertionError("전송 배치가 다릅니다.")
        return {k: dict(batches=dict(v)) for k, v in self.calls.items()}


@unittest.skipUnless(AVAILABLE, "OpenCV 및 PyTorch 검사 환경 필요")
class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        rng = np.random.default_rng(541)
        shapes = ((640, 427), (480, 640), (333, 500), (719, 450), (640, 640), (2, 901), (403, 640))
        cls.images = [rng.integers(256, size=(*shape, 3), dtype=np.uint8) for shape in shapes]
        cls.images.append(cls.images[0][:, ::-1])

    def setUp(self):
        self.record = Recorder()
        self.feed = fast_jpeg.PinnedInputs(self.record, 8, pin_memory=False)
        self.base = PrecisionFallback(self.feed, rule="off")

    def test_mixed_sizes_preserve_pixels_order_and_one_transfer(self):
        for workers in (2, 3):
            with stream.Streamed(self.base, workers=workers, det_min=4, pose_min=3) as model:
                for n in (1, 2, 3, 4, 5, 8):
                    batch = self.images[:n][::-1]
                    marks = []
                    expected = self.base(batch, marks.append)
                    pixels = self.record.pixels.copy()
                    pointers = self.record.pointers.copy()
                    inverse = self.record.inverse.copy()
                    model.reset_counters()
                    current = []
                    result = model(batch, current.append)
                    self.assertEqual(result, expected)
                    self.assertEqual(current, marks)
                    self.assertEqual(pointers, self.record.pointers)
                    self.assertTrue(np.array_equal(inverse, self.record.inverse))
                    for name, threshold in (("det", 4), ("pose", 3)):
                        self.assertTrue(np.array_equal(pixels[name], self.record.pixels[name]))
                        self.assertEqual(self.record.calls[name], {n: 1})
                        self.assertEqual(model.stream_info()["jobs"][name], {n: workers if n >= threshold else 1})
                    self.assertEqual(model.stream_info()["extra_scratch_bytes"], (workers - 1) * 331776)
                    self.assertEqual(model.execution([n])["fallback"]["calls"]["completed"], n)

    def test_pose_workers_write_separate_regions_before_transfer(self):
        original = stream._pose
        rendezvous = Barrier(2, timeout=4)
        regions = {}

        def prepare(detections, pixels, scratch):
            regions[get_ident()] = pixels, scratch
            rendezvous.wait()
            return original(detections, pixels, scratch)

        with stream.Streamed(self.base) as model, patch.object(stream, "_pose", prepare):
            model(self.images[:5])
            self.assertEqual(len(regions), 2)
            (a, first), (b, second) = regions.values()
            self.assertFalse(np.shares_memory(a, b))
            self.assertFalse(np.shares_memory(first, second))
            self.assertTrue(all(np.shares_memory(x, self.feed._pose.pixels) for x in (a, b)))
            self.assertEqual(model.stream_info()["jobs"], dict(det={5: 1}, pose={5: 2}))
            self.assertEqual(self.record.calls["pose"], {5: 1})

    def test_split_server_workers_share_only_the_preparation_executor(self):
        groups = [self.images[:4], self.images[4:]]
        expected = [self.base(batch) for batch in groups]
        states = []

        def checkpoint():
            states.append((self.feed._det.lock.locked(), self.feed._pose.lock.locked()))

        gate = Barrier(2, action=checkpoint, timeout=4)

        def mark(name):
            if name in ("det_prepare", "pose_prepare"):
                gate.wait()

        with stream.Streamed(self.base, det_min=4) as model, ThreadPoolExecutor(max_workers=1) as worker:
            model.reset_counters()
            first = model.detect_people(groups[0])
            future = worker.submit(model.detect_people, groups[1], mark)
            a = model.estimate_poses(first, mark)
            b = model.estimate_poses(future.result(timeout=4))
            self.assertEqual(states, [(True, True)])
            self.assertEqual([a, b], expected)
            self.assertEqual(model.stream_info()["jobs"], dict(det={4: 4}, pose={4: 4}))
            self.assertEqual(model.execution([4, 4])["fallback"]["calls"]["completed"], 8)

    def test_failure_drains_pending_writes_before_releasing_buffer(self):
        entered, allowed = Event(), Event()
        caller, original, done = get_ident(), stream.wait, []

        def fail(items, pixels, scratch):
            if get_ident() == caller:
                self.assertTrue(entered.wait(4))
                raise ValueError("전처리 실패")
            entered.set()
            if allowed.wait(4):
                pixels.fill(17)
                done.append(self.feed._pose.lock.locked())

        def wait(jobs):
            allowed.set()
            return original(jobs)

        with stream.Streamed(self.base) as model:
            with patch.object(stream, "_pose", fail), patch.object(stream, "wait", wait):
                with self.assertRaisesRegex(ValueError, "전처리 실패"):
                    model(self.images[:4])
            self.assertEqual(done, [True])
            self.assertFalse(self.feed._pose.lock.locked())
            self.assertFalse(self.record.calls["pose"])
            with self.assertRaises(RuntimeError):
                model.execution()
            model.reset_counters()
            model(self.images[:4])
            self.assertEqual(self.record.calls["pose"], {4: 1})
            self.assertEqual(model.execution([4])["fallback"]["calls"]["failed_batches"], 0)

    def test_invalid_configuration_closed_worker_and_missing_evidence(self):
        for args in (dict(workers=1), dict(workers=True), dict(workers=9), dict(pose_min=1), dict(det_min=True)):
            with self.assertRaises(ValueError):
                stream.Streamed(self.base, **args)
        for model in (self.feed, PrecisionFallback(self.record, rule="off")):
            with self.assertRaises(ValueError):
                stream.Streamed(model)
        with stream.Streamed(self.base) as model:
            model(self.images[:4])
            model.fast._jobs["pose"][4] += 1
            with self.assertRaisesRegex(RuntimeError, "전처리 작업 수"):
                model.execution([4])
            model.reset_counters()
            self.assertEqual(model.stream_info()["jobs"], dict(det={}, pose={}))
        with self.assertRaisesRegex(RuntimeError, "종료"):
            model(self.images[:4])

    @unittest.skipUnless(ENGINES, "TensorRT 모의 실행을 위한 ONNX 환경 필요")
    def test_actual_pipeline_with_graph_replay_dense_recovery_and_retry(self):
        import onnx_bench
        from test_direct_trt import paired, mock_graphs
        from test_trt_precision import photos, reference
        from trt_pipeline import Engines

        class Oracle:
            def __init__(self):
                self.fixed_detector = SimpleNamespace()

            def __call__(self, images):
                self.fixed_detector.read_bytes += 36 * len(images)
                self.output_bytes["pose"] += 1596 * len(images)
                return reference(images)

        raw = fast_jpeg.PinnedInputs
        groups = [photos(3, 5, 7, 6), photos(7, 3), photos(4)]
        sizes = list(map(len, groups))
        with paired(maximum=4, optimum=4), mock_graphs(), patch.object(torch.cuda, "synchronize"):
            with (patch.object(onnx_bench, "prepare", return_value=(Oracle(), {})),
                  patch.object(fast_jpeg, "PinnedInputs", side_effect=lambda m, maximum: raw(
                      m, maximum, pin_memory=False))):
                pipeline, _ = Engines(groups[0]).prepare("paired")
            expected = [pipeline(batch) for batch in groups]
            evidence = pipeline.execution(sizes)
            with stream.Streamed(pipeline, pose_min=2, det_min=3) as model:
                model.reset_counters()
                first = model.detect_people(groups[0])
                second = model.detect_people(groups[1])
                b = model.estimate_poses(second)
                a = model.estimate_poses(first)
                c = model(groups[2])
                self.assertEqual([a, b, c], expected)
                actual = model.execution(sizes)
                self.assertEqual(actual, evidence)
                self.assertEqual(actual["fast"]["det"]["dense_images"], 2)
                self.assertEqual(actual["fast"]["pose"]["read_bytes"], sum(sizes) * 2128)
                self.assertEqual(actual["reference"]["batches"], {2: 1, 1: 1})
                self.assertEqual(actual["fallback"]["reasons"], dict(det_close=2, pose_weak=1))
                self.assertEqual(model.stream_info()["jobs"]["pose"], {4: 2, 2: 2, 1: 1})


if __name__ == "__main__":
    unittest.main()
