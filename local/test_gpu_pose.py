"""Triton 원문의 정수식과 TensorRT 입력 경로를 합성 자료만으로 CPU에서 검사한다."""
from contextlib import nullcontext
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Event, Lock, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import sys
import unittest
import weakref


AVAILABLE = all(find_spec(name) is not None for name in ("numpy", "torch", "cv2", "onnx", "onnxruntime"))
if AVAILABLE:
    import cv2
    import numpy as np
    import torch
    import direct_trt as direct
    import fast_jpeg
    import gpu_pose as gpu
    import gpu_pose_evidence as evidence
    import native_cpu
    import tie_order
    import trt_precision
    import warp_review as warp


def _emulator():
    """같은 커널 본문을 NumPy 벡터로 읽는다. 실제 Triton의 컴파일 여부는 확인하지 않는다."""

    class Vec(np.ndarray):
        def to(self, dtype):
            return self.astype(dtype)

    class Ptr:
        def __init__(self, tensor, index=0):
            self.array = tensor.numpy().reshape(-1) if isinstance(tensor, torch.Tensor) else tensor
            self.index = index

        def __add__(self, amount):
            return Ptr(self.array, self.index + amount)

        def check(self):
            if np.any(self.index < 0) or np.any(self.index >= self.array.size):
                raise AssertionError("합성 장치 배열을 벗어난 포인터입니다.")

    def load(ptr, mask=None, other=None):
        ptr.check()
        value = ptr.array[ptr.index]
        if mask is not None:
            value = np.where(mask, value, other)
        return np.asarray(value).view(Vec)

    def store(ptr, value, mask):
        ptr.check()
        ptr.array[ptr.index[mask]] = value[mask]

    pid = [0, 0]
    tl = SimpleNamespace(constexpr=object, static_range=range, int32=np.int32, uint8=np.uint8,
                         program_id=pid.__getitem__, load=load, store=store, where=np.where,
                         arange=lambda a, b: np.arange(a, b, dtype=np.int32))

    class Kernel:
        def __init__(self, func):
            self.func = func

        def __getitem__(self, grid):
            def run(src, table, dst, size, *, GENERAL, BLOCK, num_warps):
                if grid != (432, len(table)) or grid[0] * BLOCK != warp.H * warp.W or num_warps != 4:
                    raise AssertionError("출력 크기와 커널 격자가 다릅니다.")
                # 실제 256픽셀 프로그램 48개를 벡터화해 첫 번째와 마지막 경계도 검사한다.
                for j in range(grid[1]):
                    pid[1] = j
                    for i in range(9):
                        pid[0] = i
                        self.func(Ptr(src), Ptr(table), Ptr(dst), size, GENERAL, BLOCK * 48)
            return run

    triton = SimpleNamespace(language=tl, jit=lambda f: Kernel(f) if f.__name__ == "_warp" else f)
    spec = spec_from_file_location("mock_pose_kernel", Path(__file__).with_name("gpu_pose_kernel.py"))
    module = module_from_spec(spec)
    with patch.dict(sys.modules, {"triton": triton, "triton.language": tl}):
        spec.loader.exec_module(module)
    return module.launch


def _stage(name):
    """모델을 만들지 않고 원래의 입력 검증, 요약 복원, 실행 카운터만 사용한다."""
    st = direct._Stage.__new__(direct._Stage)
    st.name, st.options, st.lock = name, SimpleNamespace(maximum=4), Lock()
    st.stream = Mock(cuda_stream=1 if name == "det" else 2)
    st.failed = st.confidence = st.peak_features = False
    st.ready, st.resource = True, SimpleNamespace(failed=False)
    st.capture_batches = frozenset(range(1, 5))
    st.captures = dict.fromkeys(st.capture_batches)
    st.summary_bytes = direct.SUMMARY_BYTES[name]
    st.bound_size = None
    st.input = torch.empty((4, *direct.MODELS[name][0]), dtype=torch.uint8)
    st.reset_counters()

    def bind(n):
        st.bound_size = n
        st.source = st.input[:n]

    def infer(n):
        if name == "pose":
            return torch.zeros((n, 133, 3), dtype=torch.float32)
        out = torch.tensor([[405., 411., 1., 3., -20., 29., 30., 31., 32.]]).repeat(n, 1)
        if st.tie:
            out[0, 2], out[0, 4] = 2, 3.
            st.fields = ()
        return out

    st.tie = False
    st._bind, st._infer = bind, infer
    return st


@unittest.skipUnless(AVAILABLE, "ONNX 로컬 검사 환경 필요")
class GpuPoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        cls.rule = warp.calibrate()
        cls.launch = staticmethod(_emulator())

    def setUp(self):
        self.rng = np.random.default_rng(55)
        self.det, self.pose = _stage("det"), _stage("pose")
        self.recorded = []
        self.enter_patch(torch.cuda, "stream", lambda stream: nullcontext())
        self.enter_patch(torch.cuda, "Event", Mock)
        self.enter_patch(torch.Tensor, "record_stream", lambda canvas, stream: self.recorded.append(stream))
        cfg = dict(strides=[8, 16, 32], threshold=.3, nms_pre=30000, max_per_img=300, iou=.65,
                   input_size=[288, 384, 288], split=2., folded=0, z_range=2.1744869, root_z=5.14388)
        self.adapter = gpu._PoseStage(self.pose, self.launch)
        model = direct.DirectModel(dict(det=self.det, pose=self.adapter), cfg)
        self.fast = gpu._Inputs(model, 4, self.rule, pin_memory=False, backend="triton", version="emulated")

    def enter_patch(self, target, name, new):
        p = patch.object(target, name, new)
        p.start()
        self.addCleanup(p.stop)

    def image(self, h=353, w=640):
        return self.rng.integers(256, size=(h, w, 3), dtype=np.uint8)

    def test_kernel_startup_and_corrupt_outputs(self):
        gpu._verify(self.launch, self.rule, "cpu")
        gpu._verify(gpu._torch_kernel, self.rule, "cpu")
        for damage in (0, 1):
            def corrupt(src, table, dst):
                self.launch(src, table, dst)
                dst[damage, 0, 0, 1] ^= 1

            with self.assertRaisesRegex(RuntimeError, "RGB"):
                gpu._verify(corrupt, self.rule, "cpu")

    def test_all_fractional_weights_negative_border_and_channel_order(self):
        source = torch.full((1, 640, 640, 3), 114, dtype=torch.uint8)
        im = np.uint8([[[0, 1, 255], [237, 19, 84]], [[7, 254, 11], [255, 0, 132]]])
        source[0, :2, :2].copy_(torch.from_numpy(im))
        x = np.arange(warp.W, dtype=np.int32) % 144 - 48
        y = np.arange(warp.H, dtype=np.int32) % 144 - 48
        grid = np.concatenate((np.int32([0, 640, 2, 2]), x, y))[None]
        out = torch.empty((1, 384, 288, 3), dtype=torch.uint8)
        self.launch(source, torch.from_numpy(grid), out)
        gx, gy = np.meshgrid(x.astype(np.float32) / 32, y.astype(np.float32) / 32)
        expected = cv2.remap(im, gx, gy, cv2.INTER_LINEAR)
        np.testing.assert_array_equal(out[0].numpy(), expected[:, :, ::-1])

    def test_kernel_batch_bounds_are_checked_before_memory_access(self):
        src = torch.zeros((1, 640, 640, 3), dtype=torch.uint8)
        table = torch.zeros((1, warp.COMPACT), dtype=torch.int32)
        dst = torch.full((1, 384, 288, 3), 29, dtype=torch.uint8)
        for base in (-1, 1, 640 * 640):
            table[0, :4] = torch.tensor([base, 640, 640, 640])
            self.launch(src, table, dst)
            self.assertTrue(torch.all(dst == 29))
        table.fill_(1000 * 32)
        table[0, :4] = torch.tensor([0, 640, 1024, 1024])
        self.launch(src, table, dst)
        self.assertTrue(torch.all(dst == 29))
        with self.assertRaises(ValueError):
            self.launch(src, table[:, :20], dst)
        with self.assertRaises(ValueError):
            self.launch(src, table, dst[:, :1])

    def test_mixed_fractional_clipped_boxes_and_metadata(self):
        shapes = [(388, 641), (640, 1), (379, 640), (200, 190)]
        boxes = np.float32([[1, 2, 504, 290], [-.1, 3.4, .9, 637.2],
                            [88.7311, 100.70808, 708.40393, 622.9921], [0, 0, 190, 200]])
        rows = [(self.image(*shape), box) for shape, box in zip(shapes, boxes, strict=True)]
        canvas = torch.empty((4, 640, 640, 3), dtype=torch.uint8)
        fast_jpeg._detector([im for im, _ in rows], canvas.numpy())
        p, c, s = gpu._prepare(rows, (canvas, object()), self.rule, self.fast._pose.tensor, self.fast._scratch)
        self.assertEqual(p.cpu_slots, (0, 3))
        self.assertEqual(p.table[:, 0].tolist(), [640 * 640, 2 * 640 * 640])
        self.pose._bind(4)
        for launch in (self.launch, gpu._torch_kernel):
            self.pose.source.fill_(177)
            p.write(self.pose, launch)
            for i, (image, box) in enumerate(rows):
                expected, center, scale = native_cpu.pose_input(image, box)
                np.testing.assert_array_equal(self.pose.source[i].numpy(), expected)
                np.testing.assert_array_equal(c[i], center)
                np.testing.assert_array_equal(s[i], scale)

    def test_torch_all_gpu_and_serialized_counters(self):
        self.adapter.launch = gpu._torch_kernel
        fast = gpu._Inputs(self.fast.model, 4, self.rule, pin_memory=False, backend="torch",
                           version=str(torch.__version__))
        feed = fast.feed_info()
        self.assertEqual(feed["warp"]["backend"], "torch")
        evidence.check(feed, fast.execution([]), "torch")
        images = [self.image(640, 37), self.image(), self.image(640, 638), self.image(72, 640)]
        rows = fast.detect_people(images)
        boxes = rows[0][1].batch.boxes
        fast.estimate_poses(rows)
        for i, im in enumerate(images):
            np.testing.assert_array_equal(self.pose.source[i].numpy(), native_cpu.pose_input(im, boxes[i])[0])
        fast([self.image(), self.image(123, 456)])
        report = json.loads(json.dumps(fast.execution([4, 2])))
        self.assertEqual(report["pose"]["warp"]["gpu"], 5)
        self.assertEqual(report["pose"]["warp"]["cpu"], 1)
        evidence.check(feed, report, "torch")
        with self.assertRaises(ValueError):
            evidence.check(feed, report, "triton")
        for key in ("gpu", "images", "table_h2d_bytes", "crop_h2d_bytes", "logical_pose_bytes",
                    "snapshot_d2d_bytes", "gpu_batches", "mixed_batches", "snapshot_batches"):
            bad = json.loads(json.dumps(report))
            bad["pose"]["warp"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                evidence.check(feed, bad, "torch")

    def test_context_local_confidence_preserved(self):
        self.fast.model.confidence = self.pose.confidence = self.det.confidence = True
        self.pose.summary_bytes = 133 * 4 * 4
        self.pose._infer = lambda n: torch.ones((n, 133, 4), dtype=torch.float32)
        with self.fast.collect_scores() as scores:
            self.fast([self.image(), self.image(50, 500)])
            self.assertEqual(scores["det"].shape, (2, 2))
            self.assertEqual(scores["pose"].shape, (2, 133))
        self.assertFalse(scores)
        self.assertEqual(self.fast.execution([2])["pose"]["read_bytes"], 2 * self.pose.summary_bytes)

    def test_pending_batches_and_thread_overlap(self):
        # 앞 배치의 관절 워커가 시작한 뒤 다음 검출로 공유 입력을 덮어쓴다.
        first = [self.image(), self.image(640, 288)]
        second = [self.image(700, 610), self.image(640, 640), self.image(403, 537)]
        third = [self.image(289, 317)]
        pipeline = trt_precision.PrecisionFallback(self.fast, rule="off")
        rows = pipeline.detect_people(first)
        batch = rows[0].box.batch
        canvas, event = batch.snapshot
        event.record.assert_called_once_with(self.det.stream)
        self.assertNotEqual(canvas.data_ptr(), self.det.input.data_ptr())
        expected = [native_cpu.pose_input(im, b)[0] for im, b in zip(first, batch.boxes, strict=True)]
        entered, release = Event(), Event()
        errors = []

        def pause(canvas, table, dst):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("두 작업자가 동시에 진행되지 못했습니다.")
            self.launch(canvas, table, dst)

        def consume():
            try:
                self.assertEqual(len(pipeline.estimate_poses(rows)), 2)
            except BaseException as exc:
                errors.append(exc)

        self.adapter.launch = pause
        worker = Thread(target=consume)
        worker.start()
        try:
            self.assertTrue(entered.wait(5))
            pending = pipeline.detect_people(second)
            last = pipeline.detect_people(third)
        finally:
            release.set()
            worker.join(5)
        self.assertFalse(worker.is_alive())
        if errors:
            raise errors[0]
        self.assertIsNone(batch.snapshot)
        self.assertEqual(batch.boxes, ())
        np.testing.assert_array_equal(self.pose.source.numpy(), np.stack(expected))
        self.pose.stream.wait_event.assert_called_once_with(event)
        self.assertEqual(self.recorded, [self.pose.stream])
        self.adapter.launch = self.launch
        for group in (last, pending):
            self.assertEqual(len(pipeline.estimate_poses(group)), len(group))
        result = pipeline.execution([2, 3, 1])["fast"]
        self.assertEqual(result["pose"]["graph_replays"], {2: 1, 1: 1, 3: 1})
        stats = self.fast.warp_stats()
        self.assertEqual((stats["gpu"], stats["cpu"], stats["mixed_batches"]), (3, 3, 1))
        self.assertEqual(stats["logical_pose_bytes"], result["pose"]["input_bytes"])
        self.assertEqual(stats["snapshot_d2d_bytes"], 5 * 640 * 640 * 3)
        self.assertEqual(stats["crop_h2d_bytes"], 3 * 384 * 288 * 3)
        self.assertIn(stats["table_h2d_bytes"], (3 * 2704, 2 * 2704 + 5392, 2 * 5392 + 2704, 3 * 5392))
        pipeline.reset_counters()
        self.assertFalse(any(self.fast.warp_stats().values()))

    def test_tied_detection_keeps_dense_order_and_rgb(self):
        self.det.tie = True
        raw = np.full((84, 8400), -20., np.float32)
        raw[0, [405, 411]] = 3.
        raw[80:, [405, 411]] = np.float32([[29, 30, 31, 32], [20, 23, 21, 19]]).T
        im = self.image()
        expected_box = tie_order.person_box(*tie_order.unpack_dense(raw), im.shape)
        with patch.object(direct.ort_fastpath, "_one_image", return_value=raw) as dense:
            rows = self.fast.detect_people([im])
            dense.assert_called_once_with((), 0)
        self.assertEqual(self.det.dense_reads, 1)
        np.testing.assert_array_equal(rows[0][1].batch.boxes[0], expected_box)
        self.fast.estimate_poses(rows)
        np.testing.assert_array_equal(self.pose.source[0].numpy(), native_cpu.pose_input(im, expected_box)[0])
        self.assertEqual(self.fast.execution([1])["det"]["dense_images"], 1)

    def test_non_640_cpu_path_and_invalid_or_unsafe_geometry(self):
        images = [self.image(128, 100), self.image(642, 643)]
        rows = self.fast.detect_people(images)
        batch = rows[0][1].batch
        self.assertIsNone(batch.snapshot)
        boxes = batch.boxes
        self.adapter.launch = Mock(side_effect=AssertionError("잘못된 GPU 요청입니다."))
        self.fast.estimate_poses(rows)
        for i, (image, box) in enumerate(zip(images, boxes, strict=True)):
            np.testing.assert_array_equal(self.pose.source[i].numpy(), native_cpu.pose_input(image, box)[0])
        self.assertEqual(self.fast.warp_stats()["cpu"], 2)
        im = self.image()
        for box in (np.float64([0, 0, 611, 330]), np.float32([-5000, 0, 0, 1])):
            p, _, _ = gpu._prepare([(im, box)], None, self.rule, self.fast._pose.tensor[:1], self.fast._scratch)
            self.assertIsNone(p.table)
        for box in (np.float32([0, 1, 0, 2]), np.float32([0, 0, np.nan, 2])):
            with self.assertRaises(ValueError):
                gpu._prepare([(im, box)], None, self.rule, self.fast._pose.tensor[:1], self.fast._scratch)
        for slots in ((0, 0), (-1,), (1,), ()):
            with self.assertRaises(ValueError):
                gpu._grid([(im, boxes[0])], slots, self.rule)

    def test_one_time_and_batch_lifetime(self):
        a, b = self.fast.detect_people([self.image(), self.image()]), self.fast.detect_people([self.image()])
        for wrong in ([a[0]], [a[0], b[0]], a[::-1], [(a[1][0], a[0][1]), a[1]]):
            with self.assertRaises(ValueError):
                self.fast.estimate_poses(wrong)
        self.fast.estimate_poses(a)
        with self.assertRaises(ValueError):
            self.fast.estimate_poses(a)
        canvas = weakref.ref(b[0][1].batch.snapshot[0])
        del b
        self.assertIsNone(canvas())
        stale = self.fast.detect_people([self.image()])
        self.fast.reset_counters()
        with self.assertRaises(ValueError):
            self.fast.estimate_poses(stale)

    def test_failed_kernel_poisoned_and_never_replayed(self):
        self.adapter.launch = Mock(side_effect=ArithmeticError("모의 커널 오류"))
        with self.assertRaises(ArithmeticError):
            self.fast([self.image()])
        self.assertTrue(self.pose.failed and self.pose.resource.failed and self.fast._pose.failed)
        self.pose.stream.synchronize.assert_called_once()
        with self.assertRaises(RuntimeError):
            self.fast([self.image()])
        self.assertFalse(self.pose.calls)
        self.assertFalse(any(self.fast.warp_stats().values()))


if __name__ == "__main__":
    unittest.main()
