"""L4 한 대에서 정해진 표본을 순서대로 처리한다. 정답 비교는 호출한 맥에서 한다."""
import gc
import platform
import time


COUNT = 64
BATCHES = (1, 2, 4, 8, 16)
CONFIGS = (
    ("base", "fp32"), ("postprocess", "fp32"), ("filtered", "fp32"),
    ("compact", "fp32"), ("compact", "fp16"),
)
GCP_CONFIGS = CONFIGS + (("direct", "fp32"), ("direct", "fp16"))
TIMEOUT = 600


def measure(model, decode, blobs, size, sync, deadline):
    """워밍업과 단계별 진단은 처리량 표본에서 제외한다."""
    if not blobs or len(blobs) % size:
        raise ValueError("완전한 배치가 필요합니다.")
    if time.monotonic() >= deadline:
        raise TimeoutError
    sample = [decode(raw) for raw in blobs[:size]]
    model(sample)
    sync()
    predictions, model_ms, decode_ms = [], [], []
    for start in range(0, len(blobs), size):
        if time.monotonic() >= deadline:
            raise TimeoutError
        t0 = time.perf_counter()
        images = [decode(raw) for raw in blobs[start:start + size]]
        t1 = time.perf_counter()
        result = model(images)
        sync()
        t2 = time.perf_counter()
        if len(result) != size:
            raise ValueError("입력과 결과 수가 다릅니다.")
        predictions.extend(result)
        decode_ms.append(1000 * (t1 - t0))
        model_ms.append(1000 * (t2 - t1))
    return dict(batch=size, predictions=predictions, model_ms=model_ms, decode_ms=decode_ms)


def trace(model, decode, blobs, sync):
    # 모델 호출에 동기화를 추가하므로 본 측정이 끝난 뒤 별도로 실행한다.
    images = [decode(blob) for blob in blobs[:4]]
    marks = {}
    sync()
    last = time.perf_counter()

    def mark(name):
        nonlocal last
        sync()
        now = time.perf_counter()
        marks[name] = round(1000 * (now - last) / len(images), 3)
        last = now

    model(images, mark)
    return marks


def run(blobs, *, checkpoint=None):
    start = time.monotonic()
    deadline = start + TIMEOUT - 45
    if len(blobs) != COUNT or not all(isinstance(b, bytes) and b.startswith(b"\xff\xd8") for b in blobs):
        raise ValueError("JPEG 64장만 허용합니다.")
    import cv2
    import torch
    from model import Model, decode_jpeg

    cuda = torch.cuda
    if cuda.device_count() != 1 or cuda.get_device_name(0).split()[-1] != "L4":
        raise RuntimeError("단일 L4 환경이 아닙니다.")
    torch.set_num_threads(2)
    runtime = dict(architecture=platform.machine(), device_name=cuda.get_device_name(0),
                   torch=str(torch.__version__), opencv=cv2.__version__, cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version())
    rows, events = [], []
    for profile, precision in (CONFIGS if checkpoint is None else GCP_CONFIGS):
        if time.monotonic() >= deadline:
            break
        model = None
        try:
            model = Model("cuda:0", precision, profile)
            model.warmup()
            for size in BATCHES:
                cuda.reset_peak_memory_stats()
                row = measure(model, decode_jpeg, blobs, size, cuda.synchronize, deadline)
                row.update(profile=profile, precision=precision, folded=model.folded,
                           peak_allocated_mib=round(cuda.max_memory_allocated() / 2**20, 1))
                rows.append(row)
                if checkpoint is not None:
                    checkpoint(runtime, row)
            if time.monotonic() < deadline:
                events.append(dict(profile=profile, precision=precision,
                                   batch4_ms_per_image=trace(model, decode_jpeg, blobs, cuda.synchronize)))
        except TimeoutError:
            events.append(dict(profile=profile, precision=precision, stopped="time"))
            break
        except torch.cuda.OutOfMemoryError:
            events.append(dict(profile=profile, precision=precision, stopped="memory"))
        finally:
            del model
            gc.collect()
            cuda.empty_cache()
    return dict(runtime=runtime, rows=rows, events=events, seconds=round(time.monotonic() - start, 3))
