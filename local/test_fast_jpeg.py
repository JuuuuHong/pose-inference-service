"""장치나 모델 가중치 없이 전송 직전의 픽셀·메타데이터 및 메모리 수명을 검사한다."""
import io
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


AVAILABLE = all(find_spec(name) is not None for name in ("numpy", "cv2", "torch"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cv2
    import numpy as np
    import torch
    import fast_jpeg as fast
    import native_cpu as native


def _photos():
    rng = np.random.default_rng(541)
    shapes = ((640, 427), (481, 640), (640, 640), (333, 500), (771, 513), (3, 1), (1, 2031))
    return [rng.integers(256, size=(*shape, 3), dtype=np.uint8) for shape in shapes]


def _model():
    def boxes(outputs, images, inverse):
        return [np.float32([.13, .27, im.shape[1] - .3, im.shape[0] - .2]) for im in images]

    def coordinates(axes, centers, scales, images):
        return ["완료"] * len(images)

    return SimpleNamespace(det=Mock(return_value=None), boxes=Mock(side_effect=boxes),
                           pose=Mock(return_value=None), coordinates=Mock(side_effect=coordinates),
                           output_bytes={"det": 0, "pose": 0}, execution=Mock(return_value=1))


@unittest.skipUnless(AVAILABLE, "OpenCV·NumPy·PyTorch 환경 필요")
class FastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(1)

    def check_pixels(self, images, boxes):
        pixels = np.full((len(images), *fast.DETECTOR), 253, np.uint8)
        inverse = fast._detector(images, pixels)
        expected, shapes = native.resize_batch(images)
        self.assertTrue(np.array_equal(pixels, expected))
        self.assertTrue(np.array_equal(inverse, np.float32([[w / x, h / y] * 2 for h, w, y, x in shapes])))
        detections = list(zip(images, boxes, strict=True))
        targets = np.full((len(images), *fast.POSE), 253, np.uint8)
        scratch = np.empty(fast.POSE, np.uint8)
        originals, centers, scales = fast._pose(detections, targets, scratch)
        for i, (image, box) in enumerate(detections):
            crop, center, scale = native.pose_input(image, box)
            self.assertIs(originals[i], image)
            self.assertTrue(np.array_equal(targets[i], crop))
            self.assertTrue(np.array_equal(centers[i], center))
            self.assertTrue(np.array_equal(scales[i], scale))

    def test_full_resize_rounding_padding_border_and_strides(self):
        images = _photos()
        images += [images[0][:, ::-1], images[1][::2, ::2]]
        before = [im.copy() for im in images]
        self.check_pixels(images, [np.float32([0, 0, *im.shape[1::-1]]) for im in images])
        self.check_pixels(images, [np.float32([-3.75, 1.23, im.shape[1] + .1, 29.1]) for im in images])
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(before, images, strict=True)))

    @unittest.skipUnless(find_spec("PIL") is not None, "합성 JPEG에는 Pillow가 필요합니다.")
    def test_opencv_exif_gray_progressive_cmyk_and_comment(self):
        from PIL import Image
        self.assertIs(fast.decode_jpeg, native.decode_jpeg)
        self.assertIsNone(fast.decode_jpeg(b""))
        source = Image.fromarray(_photos()[0][:19, :31])
        for direction in range(1, 9):
            exif = Image.Exif()
            exif[274] = direction
            stream = io.BytesIO()
            source.convert({3: "L", 5: "CMYK"}.get(direction, "RGB")).save(
                stream, "JPEG", exif=exif, progressive=direction % 2 == 0)
            raw = stream.getvalue()
            raw = raw[:2] + b"\xff\xfe\x00\x12" + b"\x00\xff\xd9\x00" * 4 + raw[2:]
            decoded = fast.decode_jpeg(raw)
            self.assertIsNotNone(decoded)
            self.assertTrue(np.array_equal(decoded, cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)))
            self.assertEqual(decoded.shape[:2], (19, 31) if direction <= 4 else (31, 19))
            self.check_pixels([decoded], [np.float32([0, 0, *decoded.shape[1::-1]])])

    def test_reuse_overwrites_each_batch_including_unchanged_requests(self):
        base = _model()
        adapter = fast.PinnedInputs(base, 4, pin_memory=False)
        self.assertEqual(adapter.feed_info(), dict(maximum=4, pinned=False, detector_bytes=4915200,
                                                   pose_bytes=1327104, scratch_bytes=331776))
        images = _photos()
        pointers = set()
        batches = [images[:4], images[1:2], images[1:2], images[2:4], images[1:5][::-1]]
        for batch in batches:
            marks = []
            self.assertEqual(adapter(batch, marks.append), ["완료"] * len(batch))
            self.assertEqual(marks, ["det_prepare", "det_forward", "pick_boxes",
                                     "pose_prepare", "pose_forward", "coordinates"])
            det = base.det.call_args.args[0]
            pose = base.pose.call_args.args[0]
            self.assertTrue(det.is_contiguous() and pose.is_contiguous())
            self.assertTrue(np.array_equal(det.numpy(), native.resize_batch(batch)[0]))
            boxes = base.boxes.side_effect(None, batch, None)
            reference = np.stack([native.pose_input(i, b)[0] for i, b in zip(batch, boxes, strict=True)])
            self.assertTrue(np.array_equal(pose.numpy(), reference))
            self.assertNotEqual(det.data_ptr(), pose.data_ptr())
            pointers.add((det.data_ptr(), pose.data_ptr()))
        self.assertEqual(len(pointers), 1)
        self.assertEqual((base.det.call_count, base.pose.call_count), (len(batches),) * 2)
        adapter.output_bytes = {"det": 1, "pose": 2}
        self.assertIs(adapter.output_bytes, base.output_bytes)
        self.assertEqual(adapter.execution(), 1)

    def test_two_stage_has_independent_locks_until_host_result(self):
        base = _model()
        adapter = fast.PinnedInputs(base, 2, pin_memory=False)

        def check(det, pose):
            self.assertEqual((adapter._det.lock.locked(), adapter._pose.lock.locked()), (det, pose))

        base.det.side_effect = lambda pixels: check(True, False)
        base.pose.side_effect = lambda pixels: check(False, True)
        images = _photos()[:2]
        first = adapter.detect_people(images)
        second = adapter.detect_people([images[1]])
        self.assertIs(first[0][0], images[0])
        adapter.estimate_poses(first)
        adapter.estimate_poses(second)
        check(False, False)

    def test_bad_input_and_failed_transfer(self):
        image = _photos()[0]
        for name in ("det", "pose"):
            base = _model()
            adapter = fast.PinnedInputs(base, 1, pin_memory=False)
            for batch in ([], [image, image], [image[:, :, 0]], [image.astype(np.float32)], [image[:0]]):
                with self.assertRaises(ValueError):
                    adapter(batch)
            for box in ([0, 0], [0, 0, 0, 1], [0, 0, np.inf, 1]):
                with self.assertRaises(ValueError):
                    adapter.estimate_poses([(image, box)])
            adapter([image])
            forward = getattr(base, name)
            forward.side_effect = RuntimeError("전송 실패")
            with self.assertRaisesRegex(RuntimeError, "전송 실패"):
                adapter([image])
            forward.side_effect = None
            with self.assertRaisesRegex(RuntimeError, "재사용"):
                adapter([image])
            self.assertEqual(forward.call_count, 2)
            self.assertEqual(base.coordinates.call_count, 1)

    def test_rejected_output_keeps_buffers_and_broken_reports_real_failures(self):
        class Rejected(ValueError):
            transfer_complete = True

        image = _photos()[0]
        for name in ("det", "pose"):
            base = _model()
            adapter = fast.PinnedInputs(base, 1, pin_memory=False)
            forward = getattr(base, name)
            forward.side_effect = Rejected("값 거부")
            with self.assertRaises(Rejected):
                adapter([image])
            self.assertFalse(adapter.broken())
            forward.side_effect = None
            self.assertEqual(adapter([image]), ["완료"])
            # 아래 모델이 스스로 잠겼다고 알리면 그대로 올린다.
            base.broken = Mock(return_value=True)
            self.assertTrue(adapter.broken())
            base.broken.return_value = False
            forward.side_effect = RuntimeError("전송 실패")
            with self.assertRaisesRegex(RuntimeError, "전송 실패"):
                adapter([image])
            self.assertTrue(adapter.broken())

    def test_no_device_or_silent_pageable_fallback(self):
        base = _model()
        for maximum in (0, 33, True, 2.0, None):
            with self.assertRaises(ValueError):
                fast.PinnedInputs(base, maximum)
        with self.assertRaises(ValueError):
            fast.PinnedInputs(base)
        base.stages = dict.fromkeys(("det", "pose"), SimpleNamespace(options=SimpleNamespace(maximum=4)))
        fast._check_engine(base, 4)
        with self.assertRaises(ValueError):
            fast.PinnedInputs(base, 5)
        # 실제 장치 접근을 금지하고 고정 실패와 요청 옵션을 검사한다.
        storage = torch.empty((1, *fast.DETECTOR), dtype=torch.uint8)
        with patch.object(torch, "empty", return_value=storage) as allocate:
            with self.assertRaisesRegex(RuntimeError, "페이지 고정"):
                fast.PinnedInputs(base, 1)
            self.assertIs(allocate.call_args.kwargs["pin_memory"], True)
        del base.stages
        base.bindings = {"pose": SimpleNamespace(maximum=4)}
        base.fixed_detector = SimpleNamespace(maximum=4, device="cuda")
        fast._check_engine(base, 4)
        base.fixed_detector.device = "cpu"
        with self.assertRaises(ValueError):
            fast._check_engine(base, 4)
        base.fixed_detector.device = "cuda"
        base.fixed_batch = 4
        with self.assertRaises(ValueError):
            fast._check_engine(base, 4)


@unittest.skipUnless(AVAILABLE and all(find_spec(key) is not None for key in ("onnx", "onnxruntime")),
                     "소형 그래프 대조에는 ONNX 환경이 필요합니다.")
class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        # 모의 검출기의 첫 화소 7은 동점 복구, 두 번째 사진은 일반 경로를 유도한다.
        self.photos = [np.full((h, w, 3), v, np.uint8) for h, w, v in ((640, 427, 7), (333, 500, 29))]
        self.batches = [self.photos, self.photos[:1], self.photos[::-1]]
        self.sizes = [len(batch) for batch in self.batches]

    def test_direct_tensor_rt_replay_and_dense_output(self):
        from test_direct_trt import direct, mock_graphs, paired
        with paired(), mock_graphs():
            model, _ = direct.prepare(self.photos, batches=(1, 2), capture_batches=(1, 2))
            fast._check_engine(model, 2)
            ref = [model(batch) for batch in self.batches]
            self.assertNotEqual(ref[0][0], ref[0][1])
            adapter = fast.PinnedInputs(model, 2, pin_memory=False)
            adapter.reset_counters()
            self.assertEqual([adapter(batch) for batch in self.batches], ref)
            stats = adapter.execution(self.sizes)
            self.assertEqual(stats["det"]["dense_images"], 3)
            for name, shape in (("det", fast.DETECTOR), ("pose", fast.POSE)):
                self.assertEqual(stats[name]["graph_replays"], {1: 1, 2: 2})
                self.assertEqual(stats[name]["input_bytes"], sum(self.sizes) * np.prod(shape))

    def test_synthetic_ort_levels_and_dense_output(self):
        from test_ort_fastpath import bench, paired_graphs
        with paired_graphs():
            model, _ = bench.prepare("cpu-levels", 1, (1, 2), self.photos, compact=True)
            ref = [model(batch) for batch in self.batches]
            self.assertNotEqual(ref[0][0], ref[0][1])
            adapter = fast.PinnedInputs(model, 2, pin_memory=False)
            adapter.fixed_detector.reset_counters()
            self.assertEqual([adapter(batch) for batch in self.batches], ref)
            stats = adapter.fixed_detector.execution(self.sizes)
            self.assertEqual(stats["dense_images"], 3)


if __name__ == "__main__":
    unittest.main()
