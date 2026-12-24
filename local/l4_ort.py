"""축약 ONNX 두 개만 포함한 측정 패키지에서 실행 공급자를 확인한다."""
if __package__:
    from .native_cpu import decode_jpeg
    from .onnx_bench import prepare
else:
    from native_cpu import decode_jpeg
    from onnx_bench import prepare


def load(backend, blobs, sizes=(1, 2, 3, 4)):
    """이전 모델과 독립된 세션에서 지정 배치를 워밍업하고 실행 위치를 돌려준다."""
    if backend not in {p + suffix for p in ("cpu", "cuda", "trt-fp16") for suffix in ("", "-fixed", "-ranked")}:
        raise ValueError("ONNX 측정 장치는 cpu, cuda, trt-fp16 중에서 선택하세요.")
    sizes = tuple(sizes)
    if (not sizes or any(type(n) is not int or not 1 <= n <= 32 for n in sizes)
            or len(set(sizes)) != len(sizes) or max(sizes) > len(blobs)):
        raise ValueError("서로 다른 1~32 배치와 최대 배치 이상의 워밍업 표본이 필요합니다.")
    sample = [decode_jpeg(blob) for blob in blobs[:max(sizes)]]
    if any(image is None for image in sample):
        raise ValueError("ONNX 워밍업 사진 디코딩에 실패했습니다.")
    opt = min(3, max(sizes)) if backend in ("trt-fp16", "trt-fp16-ranked") else (4 if backend == "trt-fp16-fixed" else None)
    model, placement = prepare(backend, 2, sizes, sample, compact=True, packaged=True, trt_opt_batch=opt)
    # 첫 측정에 워밍업 출력량이 섞이지 않게 한다.
    model.output_bytes = dict.fromkeys(placement, 0)
    return model, decode_jpeg, placement
