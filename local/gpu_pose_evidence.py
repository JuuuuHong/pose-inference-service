"""CUDA 패키지 없이 관절 입력의 논리 크기와 실제 전송량을 따로 확인한다."""


DETECTOR = 640 * 640 * 3
POSE = 384 * 288 * 3
COMPACT = (4 + 288 + 384) * 4
GENERAL = (4 + 2 * (288 + 384)) * 4
FIELDS = ("batches", "images", "gpu", "cpu", "gpu_batches", "mixed_batches", "general_images",
          "snapshot_batches", "snapshot_d2d_bytes", "table_h2d_bytes", "crop_h2d_bytes", "logical_pose_bytes")


def check(feed, execution, backend):
    """feed는 placement['input'], execution은 재추론 래퍼 안의 execution['fast']다."""
    info, maximum = feed["warp"], feed["maximum"]
    if (type(maximum) is not int or not 1 <= maximum <= 4 or backend not in ("torch", "triton")
            or set(info) != {"backend", "version", "opencv", "fused_translation", "fused_row"}
            or info["backend"] != backend
            or any(type(info[k]) is not str or not info[k] for k in ("version", "opencv"))
            or any(type(info[k]) is not bool for k in ("fused_translation", "fused_row"))):
        raise ValueError("관절 입력 커널 또는 OpenCV 반올림 설정이 다릅니다.")
    det, pose = execution["det"], execution["pose"]
    stats = pose["warp"]
    if set(stats) != set(FIELDS) or any(type(v) is not int or v < 0 for v in stats.values()):
        raise ValueError("관절 입력 처리 수와 전송량은 빠짐없는 음이 아닌 정수여야 합니다.")
    n, b = stats["images"], stats["batches"]
    counts = pose["batches"]
    if (not isinstance(counts, dict) or counts != det["batches"]
            or any(type(k) not in (int, str) or str(k) not in {str(i) for i in range(1, maximum + 1)}
                   or type(v) is not int or v <= 0 for k, v in counts.items())
            or len(set(map(int, counts))) != len(counts) or b != sum(counts.values())
            or n != sum(int(k) * v for k, v in counts.items())
            or det["images"] != n or pose["images"] != n or det["input_bytes"] != n * DETECTOR
            or pose["input_bytes"] != n * POSE or stats["logical_pose_bytes"] != n * POSE):
        raise ValueError("관절 입력과 TensorRT가 처리한 장수·배치 또는 논리 크기가 다릅니다.")
    gpu, cpu, full = stats["gpu"], stats["cpu"], stats["general_images"]
    used, mixed, copied = stats["gpu_batches"], stats["mixed_batches"], stats["snapshot_batches"]
    canvases, remainder = divmod(stats["snapshot_d2d_bytes"], DETECTOR)
    if (gpu + cpu != n or not mixed <= used <= copied <= b or mixed > b - counts.get(1, counts.get("1", 0))
            or not used <= gpu <= used * maximum - mixed or not b - used + mixed <= cpu <= (b - used + mixed) * maximum
            or full > gpu or stats["table_h2d_bytes"] != (gpu - full) * COMPACT + full * GENERAL
            or stats["crop_h2d_bytes"] != cpu * POSE or remainder
            or not gpu + mixed + copied - used <= canvases <= min(n - (b - copied), copied * maximum)):
        raise ValueError("GPU·CPU 처리 수와 실제 장치 복사·호스트 전송량이 일치하지 않습니다.")
