"""격리된 L4에서만 쓰는 nvJPEG와 OpenCV의 동일 입력 대조 실험.

CUDA 12.4.1 공식 nvJPEG 문서의 nvjpegDecodeBatched API를 사용한다.
https://docs.nvidia.com/cuda/archive/12.4.1/nvjpeg/index.html
단일 작업자가 4장씩 처리하며, 반환한 BGR 뷰는 다음 배치 전까지만 유효하다.
입력은 검증된 연습 패키지의 순차 압축·EXIF 없는 4:4:4 또는 회색조로 한정한다.
"""
import ctypes as ct
from hashlib import sha256
from importlib.metadata import distribution
from time import monotonic, perf_counter_ns, thread_time_ns


PACKAGE = "12.3.1.117"
# PyPI nvidia-nvjpeg-cu12 12.3.1.117의 manylinux2014_x86_64 휠 내부 공유 라이브러리.
LIB_SHA256 = "6ed2eaa5a2cdff393bc95c543474b96117a67188bbea46ea74d12f7f83874797"
BATCH, SIDE = 4, 640
DEFAULT, BGRI = 0, 6
MODES = ("opencv", "nvjpeg")


class _Image(ct.Structure):
    _fields_ = [("channel", ct.c_void_p * 4), ("pitch", ct.c_size_t * 4)]


def _library():
    dist = distribution("nvidia-nvjpeg-cu12")
    path = dist.locate_file("nvidia/nvjpeg/lib/libnvjpeg.so.12")
    if dist.version != PACKAGE or sha256(path.read_bytes()).hexdigest() != LIB_SHA256:
        raise RuntimeError("CUDA 12.4.1 비교용 nvJPEG 패키지와 라이브러리 해시가 다릅니다.")
    lib = ct.CDLL(str(path))
    p, i, ptr = ct.c_void_p, ct.c_int, ct.POINTER
    types = {
        "nvjpegCreateEx": [i, p, p, ct.c_uint, ptr(p)],
        "nvjpegDestroy": [p],
        "nvjpegJpegStateCreate": [p, ptr(p)],
        "nvjpegJpegStateDestroy": [p],
        "nvjpegGetImageInfo": [p, ct.c_char_p, ct.c_size_t, ptr(i), ptr(i), ptr(i), ptr(i)],
        "nvjpegDecodeBatchedInitialize": [p, p, i, i, i],
        "nvjpegDecodeBatched": [p, p, ptr(ct.c_char_p), ptr(ct.c_size_t), ptr(_Image), p],
    }
    for name, args in types.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, i
    return lib


class DecodeError(RuntimeError):
    def __init__(self, api, status):
        super().__init__(f"{api} 오류 코드 {status}")
        self.api, self.status = api, status


def _call(fn, *args):
    status = fn(*args)
    if status:
        raise DecodeError(fn.__name__, status)


def _shape(lib, handle, raw):
    channels, kind = ct.c_int(), ct.c_int()
    widths, heights = (ct.c_int * 4)(), (ct.c_int * 4)()
    _call(lib.nvjpegGetImageInfo, handle, raw, len(raw), ct.byref(channels), ct.byref(kind), widths, heights)
    h, w = heights[0], widths[0]
    if (not 1 <= w <= SIDE or not 1 <= h <= SIDE or (channels.value, kind.value) not in ((1, 6), (3, 0))
            or any(widths[j] != w or heights[j] != h for j in range(channels.value))):
        raise ValueError("검증한 연습 JPEG 범위에서 벗어난 해상도·채널·색차 표본입니다.")
    return h, w, channels.value


class Decoder:
    """한 프로세스의 고정 배치용이다. 상태와 전송 버퍼는 다른 작업자와 공유하지 않는다."""

    def __init__(self):
        import torch
        if torch.cuda.current_device() != 0 or torch.version.cuda != "12.4":
            raise ValueError("검증된 CUDA 12.4 기본 장치에서만 실행하세요.")
        self.lib = _library()
        self.handle, self.state = ct.c_void_p(), ct.c_void_p()
        self.stream = torch.cuda.Stream(device=0)
        self.begin, self.end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        shape = (BATCH, SIDE * SIDE * 3)
        with torch.cuda.stream(self.stream):
            self.device = torch.empty(shape, device="cuda:0", dtype=torch.uint8)
        self.host = torch.empty(shape, device="cpu", dtype=torch.uint8, pin_memory=True)
        self.views = self.host.numpy()
        self.dst = (_Image * BATCH)()
        for j in range(BATCH):
            self.dst[j].channel[0] = self.device[j].data_ptr()
        self.active = False

    def __enter__(self):
        if self.handle or self.state:
            raise ValueError("이미 사용 중인 nvJPEG 상태입니다.")
        lib = self.lib
        _call(lib.nvjpegCreateEx, DEFAULT, None, None, 0, ct.byref(self.handle))
        try:
            _call(lib.nvjpegJpegStateCreate, self.handle, ct.byref(self.state))
            _call(lib.nvjpegDecodeBatchedInitialize, self.handle, self.state, BATCH, 1, BGRI)
        except BaseException:
            self.close()
            raise
        self.active = True
        return self

    def close(self):
        self.active = False
        try:
            self.stream.synchronize()
        finally:
            try:
                if self.state:
                    state, self.state = self.state, ct.c_void_p()
                    _call(self.lib.nvjpegJpegStateDestroy, state)
            finally:
                if self.handle:
                    handle, self.handle = self.handle, ct.c_void_p()
                    _call(self.lib.nvjpegDestroy, handle)

    def __exit__(self, *_):
        self.close()

    def __call__(self, sources):
        import torch
        if not self.active or len(sources) != BATCH or not all(type(b) is bytes for b in sources):
            raise ValueError("활성 상태와 JPEG 원본 네 장이 필요합니다.")
        self.active = False
        shapes = [_shape(self.lib, self.handle, raw) for raw in sources]
        data = (ct.c_char_p * BATCH)(*sources)
        lengths = (ct.c_size_t * BATCH)(*map(len, sources))
        for slot, (_, w, _) in zip(self.dst, shapes, strict=True):
            slot.pitch[0] = w * 3
        # 비동기 호출의 모든 포인터와 JPEG 원본은 스트림 종료까지 이 호출이 보유한다.
        try:
            with torch.cuda.stream(self.stream):
                _call(self.lib.nvjpegDecodeBatched, self.handle, self.state, data, lengths, self.dst,
                      self.stream.cuda_stream)
                self.begin.record(self.stream)
                for j, (h, w, _) in enumerate(shapes):
                    n = h * w * 3
                    self.host[j, :n].copy_(self.device[j, :n], non_blocking=True)
                self.end.record(self.stream)
        finally:
            self.stream.synchronize()
        arrays = [self.views[j, :h*w*3].reshape(h, w, 3) for j, (h, w, _) in enumerate(shapes)]
        self.active = True
        return arrays, [c for _, _, c in shapes], self.begin.elapsed_time(self.end)


def diff(left, right, components):
    import cv2
    import numpy as np
    if (left.shape != right.shape or left.dtype != np.uint8 or right.dtype != np.uint8
            or left.ndim != 3 or left.shape[2] != 3 or not left.size):
        raise ValueError("같은 크기의 BGR uint8 두 장이 필요합니다.")
    h, w, _ = left.shape
    delta = cv2.absdiff(left, right)
    b, g, r = cv2.split(delta)
    changed = cv2.countNonZero(cv2.max(cv2.max(b, g), r))
    return [h, w, components, changed, int(np.count_nonzero(delta)), int(delta.sum()), int(delta.max())]


def paired(model, decode, device_decode, blobs, sync, deadline):
    """배치 순서를 교대하고 같은 JPEG를 두 번 새로 추론한다. 픽셀 차이·입출력 검사는 시간에서 뺀다."""
    if not blobs or len(blobs) % (2 * BATCH):
        raise ValueError("두 처리 순서를 같은 횟수로 비교하려면 8장 단위 표본이 필요합니다.")
    sync()
    model.reset_counters()
    rows = {mode: dict(predictions=[], decode_ms=[], model_ms=[], thread_ms=[]) for mode in MODES}
    pixels, copies, first, sizes = [], [], [], []
    compressed = 0
    source = sha256()
    for j in range(0, len(blobs), BATCH):
        # 묶음을 만들 때 이미 16바이트 난수 COM을 넣었다. 세 번의 추론이 같은 원본을 보도록 유지한다.
        raw = tuple(blobs[j:j+BATCH])
        for b in raw:
            if type(b) is not bytes or not b.startswith(b"\xff\xd8\xff\xfe\x00\x12") or len(b) <= 22:
                raise ValueError("연습 패키지의 JPEG COM 형식이 다릅니다.")
            source.update(sha256(b).digest())
        compressed += sum(map(len, raw))
        order = MODES if (j // BATCH) % 2 == 0 else MODES[::-1]
        first.append(order[0])
        inputs = {}
        for mode in order:
            if monotonic() >= deadline:
                raise TimeoutError("JPEG 대조의 실행 시간이 초과되었습니다.")
            thread = thread_time_ns()
            start = perf_counter_ns()
            if mode == "opencv":
                images = [decode(b) for b in raw]
            else:
                images, components, transfer = device_decode(raw)
            midpoint = perf_counter_ns()
            cpu_ns = thread_time_ns() - thread
            if len(images) != BATCH or any(x is None for x in images):
                raise ValueError("대조 중 디코딩 결과가 부족합니다.")
            inputs[mode] = images
            outputs = model(images)
            sync()
            end = perf_counter_ns()
            if len(outputs) != BATCH:
                raise ValueError("대조 중 관절 결과가 부족합니다.")
            rows[mode]["predictions"].extend(outputs)
            rows[mode]["decode_ms"].append((midpoint - start) / 1e6)
            rows[mode]["model_ms"].append((end - midpoint) / 1e6)
            rows[mode]["thread_ms"].append(cpu_ns / 1e6)
            sizes.append(BATCH)
        copies.append(transfer)
        pixels.extend(diff(a, b, c) for a, b, c in zip(inputs["opencv"], inputs["nvjpeg"], components, strict=True))
    return dict(status="complete", jpeg_bytes=compressed, source=source.hexdigest(),
                copies_ms=copies, pixels=pixels, first=first,
                execution=model.execution(sizes), runs=rows)


def measure(model, decode, blobs, cuda, deadline):
    """원래 전수 검사 뒤에 독립적으로 계측한다. nvJPEG 실패는 성공한 대조로 기록하지 않는다."""
    hashes = {k: model.fast.model.stages[k].report["engine_sha256"] for k in ("det", "pose")}
    try:
        with Decoder() as nv:
            nv(tuple(blobs[:BATCH]))
            result = paired(model, decode, nv, blobs, cuda.synchronize, deadline)
    except DecodeError as exc:
        # 라이브러리 오류는 다른 경로의 실험과 구분한다. CUDA 비동기 오류는 상위에서 처리한다.
        cuda.synchronize()
        result = dict(status="failed", api=exc.api, code=exc.status)
    finally:
        model.reset_counters()
    return dict(result, engine=hashes, version=PACKAGE, library=LIB_SHA256,
                backend="DEFAULT", output="BGRI", batch=BATCH)
