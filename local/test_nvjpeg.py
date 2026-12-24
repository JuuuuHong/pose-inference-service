"""로컬 CPU에서 nvJPEG 호출 경계와 동일 입력 비교 및 좌표 검산을 확인한다."""
from contextlib import nullcontext
import ctypes as ct
from hashlib import sha256
from importlib.util import find_spec
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import l4_warp as warp
import nvjpeg_decode as jpeg
import nvjpeg_review as review


HAS_CV = all(find_spec(lib) for lib in ("cv2", "numpy"))
HAS_TORCH = find_spec("torch") is not None
TOL = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25.)


def pose(x=0., z=0.):
    return [[[x, 0.]] * 133, [[0., 0., z]] * 133]


def record():
    def sample():
        return dict(predictions=[pose() for _ in range(8)], thread_ms=[.5, .8], model_ms=[1., 2.],
                    decode_ms=[1., 1.])
    hashes = {key: "a" * 64 for key in ("det", "pose")}
    stages = {k: dict(engine_sha256=v) for k, v in hashes.items()}
    pair = dict(status="complete", engine=hashes, version=jpeg.PACKAGE, library=jpeg.LIB_SHA256,
                backend="DEFAULT", output="BGRI", batch=4, source="b" * 64, jpeg_bytes=1600,
                copies_ms=[.1, .2], pixels=[[2, 3, 3, 0, 0, 0, 0] for _ in range(8)],
                first=["opencv", "nvjpeg"], execution=dict(fast=dict(det={}, pose={})),
                runs={mode: sample() for mode in jpeg.MODES})
    return dict(config=dict(warp="opencv"), task=dict(kind="validation", batch=4, name="x", n=8),
                observed=dict(placement=dict(fast=stages)), runtime={},
                data=dict(jpeg=pair, predictions=sample()["predictions"]))


class ReviewTests(unittest.TestCase):
    def test_warp_measure_is_opt_in(self):
        for kind, mode, real in (("validation", "opencv", True), ("validation", "opencv", False),
                                 ("validation", "triton", True), ("http", "opencv", True)):
            with patch.object(warp.flow, "measure", return_value=({"n": 1}, {"base": 3})), \
                    patch.object(jpeg, "measure", return_value={"status": "complete"}) as sub:
                data, observed = warp.measure(None, {"warp": mode}, {}, None, [], {"kind": kind},
                                              Mock() if real else None, 1)
                expected = real and mode == "opencv" and kind == "validation"
                self.assertEqual("jpeg" in data, expected)
                self.assertEqual(sub.call_count, int(expected))
                self.assertEqual(observed, {"base": 3})

    def test_scope_and_replayed_sizes(self):
        item = record()
        with patch.object(review.refine, "check_stage") as stage, \
                patch.object(review.refine, "check_fallback") as fallback:
            review.check(item)
            self.assertEqual(stage.call_count, 2)
            self.assertEqual(stage.call_args.args[4], [4] * 4)
            self.assertEqual(fallback.call_args.args[1], [4] * 4)
        for task in (dict(kind="http"), dict(kind="transition")):
            with self.assertRaises(ValueError):
                review.check(dict(item, task=task))
        with self.assertRaises(ValueError):
            review.check(dict(item, data={}))
        with self.assertRaises(ValueError):
            review.check(dict(item, config=dict(warp="triton")))
        review.check(dict(item, config=dict(warp="torch"), data={}))

    def test_failed_is_not_a_completed_test(self):
        item = record()
        pair = item["data"]["jpeg"]
        for key in ("jpeg_bytes", "source", "copies_ms", "pixels", "first", "execution", "runs"):
            del pair[key]
        pair.update(status="failed", api="nvjpegDecodeBatched", code=7)
        review.check(item)
        self.assertEqual(review.summarize(item, [], TOL), dict(status="failed", api="nvjpegDecodeBatched", code=7))
        for key, value in (("code", True), ("code", 0), ("api", "http"), ("runs", {})):
            with self.assertRaises(ValueError):
                review.check(dict(item, data=dict(jpeg=dict(pair, **{key: value}))))

    def test_malformed_or_unpaired_trace(self):
        for field, value in (("engine", {}), ("version", "12"), ("library", "a" * 64), ("status", "ignore"),
                             ("batch", True), ("batch", 4.0), ("output", "RGB"), ("backend", "cpu"),
                             ("source", "f" * 20), ("jpeg_bytes", 1), ("copies_ms", [1., -1.]),
                             ("copies_ms", [1., float("inf")]), ("first", ["nvjpeg", "opencv"]),
                             ("first", ["opencv"] * 2), ("runs", {}), ("pixels", [])):
            item = record()
            item["data"]["jpeg"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                review.check(item)
        for row in ([2, 2, 3, 1, 2, 2, 2], [2, 2, 3, 0, 0, 0, 1], [1, 1, 3, 2, 2, 2, 1],
                    [2, 3, 3, 1, 0, 1, 1], [2, 3, 3, 1, 1, 1, True], [2, 3, 3, 1, 4, 4, 1],
                    [2, 3, 3, 1, 1, 256, 256], [640, 641, 3, 1, 1, 4, 4], [2, 2, 4, 1, 1, 4, 4]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                review._pixels([row], 1)
        for field, value in (("predictions", [pose()] * 7), ("predictions", [pose(float("nan"))] * 8),
                             ("model_ms", [0., 1.]), ("decode_ms", [1.]), ("thread_ms", [True, 1.])):
            item = record()
            item["data"]["jpeg"]["runs"]["opencv"][field] = value
            with self.assertRaises(ValueError):
                review.check(item)

    def test_distances_and_flips_are_not_averages_of_counts(self):
        item = record()
        pair = item["data"]["jpeg"]
        pair["pixels"][4] = [2, 3, 3, 1, 2, 8, 5]
        pair["runs"]["opencv"]["predictions"][0] = pose(3.51)
        pair["runs"]["nvjpeg"]["predictions"][1] = pose(3.5)
        pair["runs"]["nvjpeg"]["predictions"][2] = pose(0., .026)
        pair["runs"]["nvjpeg"]["model_ms"] = [.5, 1.5]
        answers = [dict(k2=pose()[0], k3=pose()[1]) for _ in range(8)]
        result = review.summarize(item, answers, TOL)
        self.assertEqual(result["coordinates"]["regressions"], 1)
        self.assertEqual(result["coordinates"]["fixes"], 1)
        self.assertEqual(result["coordinates"]["control_repeat_identical"], 7)
        self.assertEqual(result["coordinates"]["identical"], 5)
        self.assertEqual(result["coordinates"]["mean_mm"]["max"], 26.)
        self.assertEqual(result["tests"]["nvjpeg"]["correct"], 7)
        self.assertEqual(result["pixels"]["exact_images"], 7)
        self.assertEqual(result["pixels"]["changed_pixels"], 1)
        self.assertEqual(result["pixels"]["mean_absolute_channel_delta"], 8 / 144)
        self.assertEqual(result["bgr_d2h_bytes"], 144)
        self.assertEqual(result["speed_ratio"], 1.25)
        self.assertNotIn("predictions", json.dumps(result))

    def test_binding_struct_and_close(self):
        self.assertEqual(ct.sizeof(jpeg._Image), 4 * (ct.sizeof(ct.c_size_t) + ct.sizeof(ct.c_void_p)))
        lib = Mock()
        lib.nvjpegJpegStateDestroy.return_value = lib.nvjpegDestroy.return_value = 0
        decoder = jpeg.Decoder.__new__(jpeg.Decoder)
        decoder.lib, decoder.stream, decoder.active = lib, Mock(), True
        decoder.state, decoder.handle = ct.c_void_p(2), ct.c_void_p(1)
        decoder.close()
        decoder.close()
        self.assertFalse(decoder.active)
        self.assertEqual(lib.nvjpegDestroy.call_count, 1)
        self.assertEqual(lib.nvjpegJpegStateDestroy.call_count, 1)

    def test_backend_failure_preserves_main_model(self):
        model = Mock()
        model.fast.model.stages = {k: SimpleNamespace(report=dict(engine_sha256="d" * 64))
                                   for k in ("det", "pose")}
        cuda = Mock()
        with patch.object(jpeg, "Decoder", side_effect=jpeg.DecodeError("nvjpegCreateEx", 7)):
            outcome = jpeg.measure(model, Mock(), [], cuda, 0.)
        self.assertEqual(outcome["status"], "failed")
        self.assertEqual(outcome["code"], 7)
        self.assertNotIn("runs", outcome)
        cuda.synchronize.assert_called_once()
        model.reset_counters.assert_called_once()
        model.assert_not_called()

    def test_header_bounds(self):
        for shape in ((0, 640, 1, 6), (1, 641, 1, 6), (640, 640, 4, 0), (640, 640, 3, 2)):
            def nvjpegGetImageInfo(handle, raw, length, count, kind, ws, hs):
                hs[0], ws[0], count._obj.value, kind._obj.value = shape
                return 0
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                jpeg._shape(SimpleNamespace(nvjpegGetImageInfo=nvjpegGetImageInfo), None, b"x")


@unittest.skipUnless(HAS_CV, "OpenCV와 NumPy가 필요합니다.")
class SourceTests(unittest.TestCase):
    def setUp(self):
        import cv2
        import numpy as np
        self.raw = []
        for i in range(8):
            image = ((np.arange((i+2)*11) + 2 * i) % 255).astype("uint8").reshape(i+2, 11)
            data = cv2.imencode(".jpg", image)[1].tobytes()
            self.raw.append(data[:2] + b"\xff\xfe\x00\x12" + bytes([0, i]) * 8 + data[2:])
        self.decode = lambda blob: cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)

    def test_identical_bytes_alternation_and_pixel_differences(self):
        events = []

        def gpu(batch):
            events.append(("device", batch))
            rows = [self.decode(b) for b in batch]
            rows[-1][0, 0, 0] = 255
            return rows, [1] * 4, .5

        def cpu(b):
            events.append(("cpu", b))
            return self.decode(b)

        model = Mock(side_effect=lambda images: [pose(float(im[0, 0, 0])) for im in images])
        model.execution.return_value = {}
        result = jpeg.paired(model, cpu, gpu, self.raw, lambda: None, float("inf"))
        self.assertEqual(model.call_count, 4)
        model.execution.assert_called_once_with([4] * 4)
        self.assertEqual([e[0] for e in events], ["cpu"] * 4 + ["device"] * 2 + ["cpu"] * 4)
        self.assertEqual([b for name, b in events if name == "cpu"], self.raw)
        self.assertEqual([b for name, batch in events if name == "device" for b in batch], self.raw)
        self.assertEqual(result["source"], sha256(b"".join(sha256(b).digest() for b in self.raw)).hexdigest())
        self.assertEqual(sum(row[3] for row in result["pixels"]), 2)
        self.assertEqual(result["pixels"][3][-1], 255 - int(self.decode(self.raw[3])[0, 0, 0]))
        self.assertEqual(result["jpeg_bytes"], sum(map(len, self.raw)))
        review._trace(json.loads(json.dumps(result)), 8)

    def test_invalid_image_and_deadline(self):
        model = Mock()
        sync = lambda: None
        for blobs in ([], self.raw[:4], [b"bad"] + self.raw[1:]):
            with self.assertRaises(ValueError):
                jpeg.paired(model, self.decode, None, blobs, sync, float("inf"))
        with self.assertRaises(TimeoutError):
            jpeg.paired(model, self.decode, None, self.raw, sync, 0.)
        with self.assertRaises(ValueError):
            jpeg.paired(model, lambda b: None, None, self.raw, sync, float("inf"))
        self.assertEqual(model.call_count, 0)
        image = self.decode(self.raw[0])
        with self.assertRaises(ValueError):
            jpeg.diff(image, image[:, :-1], 1)

    @unittest.skipUnless(HAS_TORCH, "CPU PyTorch가 필요합니다.")
    def test_pointers_stream_order_and_transport_without_a_gpu(self):
        import torch
        log = []
        class Runtime:
            @staticmethod
            def nvjpegGetImageInfo(handle, raw, length, count, kind, ws, hs):
                if length != len(raw):
                    raise ValueError
                count._obj.value, kind._obj.value = 1, 6
                hs[0], ws[0] = self.decode(raw).shape[:2]
                return 0

            @staticmethod
            def nvjpegDecodeBatched(handle, state, data, lengths, dest, stream):
                slots = ct.cast(data, ct.POINTER(ct.c_void_p))
                for j in range(4):
                    img = self.decode(ct.string_at(slots[j], lengths[j]))
                    self.assertEqual(dest[j].pitch[0], img.strides[0])
                    self.assertFalse(any(dest[j].channel[k] for k in range(1, 4)))
                    ct.memmove(dest[j].channel[0], img.ctypes.data, img.nbytes)
                log.append("decode")
                return 0
        decoder = jpeg.Decoder.__new__(jpeg.Decoder)
        decoder.lib, decoder.active, decoder.handle, decoder.state = Runtime(), True, None, None
        decoder.stream = SimpleNamespace(cuda_stream=14, synchronize=lambda: log.append("sync"))
        decoder.begin = SimpleNamespace(record=lambda stream: log.append("start"), elapsed_time=lambda event: 1.)
        decoder.end = SimpleNamespace(record=lambda stream: log.append("end"))
        decoder.device = torch.zeros((4, 512), dtype=torch.uint8)
        decoder.host = torch.full_like(decoder.device, 237)
        decoder.views = decoder.host.numpy()
        decoder.dst = (jpeg._Image * 4)()
        for j in range(4):
            decoder.dst[j].channel[0] = decoder.device[j].data_ptr()
        with patch.object(torch.cuda, "stream", return_value=nullcontext()):
            for batch in (self.raw[:4], self.raw[4:]):
                rows, channels, seconds = decoder(batch)
                self.assertEqual(channels, [1] * 4)
                self.assertEqual(seconds, 1.)
                for i, (raw, row) in enumerate(zip(batch, rows, strict=True)):
                    self.assertTrue((row == self.decode(raw)).all())
                    self.assertTrue((decoder.views[i, row.size:] == 237).all())
        self.assertEqual(log, ["decode", "start", "end", "sync"] * 2)
        with self.assertRaises(ValueError):
            decoder(self.raw[:2])


if __name__ == "__main__":
    unittest.main()
