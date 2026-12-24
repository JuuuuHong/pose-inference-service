"""한 배치의 OpenCV 전처리만 분할한다. 장치에는 기존 순서와 크기로 한 번씩 전달한다.

model, placement = trt_pipeline.Engines(sample).prepare("wide")
with Streamed(model, workers=2, pose_min=4) as candidate:
    candidate.reset_counters()
    output = candidate(images)
    evidence = candidate.execution([len(images)])
    preparation = candidate.stream_info()

원래 모델의 호스트 버퍼와 엔진을 그대로 쓰므로 측정 중에는 감싼 모델만 호출한다.
검출 전처리도 분할하려면 det_min=8처럼 별도로 지정한다.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from itertools import chain
from threading import Lock

import numpy as np
import torch

if __package__:
    from .fast_jpeg import PinnedInputs, _detector, _pose
    from .trt_precision import PrecisionFallback
else:
    from fast_jpeg import PinnedInputs, _detector, _pose
    from trt_precision import PrecisionFallback


def _split(executor, operation, parts):
    """첫 구간은 호출자에서 처리한다. 실패해도 다른 쓰기 작업이 끝나기 전에 반환하지 않는다."""
    pending = []
    try:
        for args in parts[1:]:
            pending.append(executor.submit(operation, *args))
        first = operation(*parts[0])
        return [first] + [job.result() for job in pending]
    except BaseException:
        wait(pending)
        raise


class _Inputs:
    def __init__(self, feed, workers, pose_min, det_min):
        if not isinstance(feed, PinnedInputs):
            raise ValueError("fast_jpeg.PinnedInputs로 준비한 모델이 필요합니다.")
        if (type(workers) is not int or not 2 <= workers <= len(feed._pose.tensor)
                or type(pose_min) is not int or pose_min < 2
                or det_min is not None and (type(det_min) is not int or det_min < 2)):
            raise ValueError("작업 수와 배치별 분할 시작 크기를 확인하세요.")
        self._feed = feed
        self._workers = workers
        self._minimum = {"det": det_min, "pose": pose_min}
        # 워커마다 독립된 BGR 임시 공간이 필요하다. RGB 출력은 구간별로 기존 배치에 직접 쓴다.
        self._scratch = [feed._scratch] + [np.empty_like(feed._scratch) for _ in range(workers - 1)]
        self._stats = Lock()
        self._jobs = {key: Counter() for key in self._minimum}
        self._pool = ThreadPoolExecutor(max_workers=workers - 1, thread_name_prefix="trt-pixels")
        self._closed = False

    def __getattr__(self, key):
        return getattr(self._feed, key)

    def close(self):
        self._closed = True
        self._pool.shutdown(wait=True)

    def __call__(self, images, mark=None):
        return self.estimate_poses(self.detect_people(images, mark), mark)

    def _count(self, name, size):
        threshold = self._minimum[name]
        return min(self._workers, size) if threshold is not None and size >= threshold else 1

    def _parts(self, name, items, target):
        size = len(items)
        count = self._count(name, size)
        parts = []
        for index in range(count):
            start = (size * index + count - 1) // count
            stop = (size * (index + 1) + count - 1) // count
            args = items[start:stop], target[start:stop]
            parts.append((*args, self._scratch[index]) if name == "pose" else args)
        return parts

    def _record(self, name, size, jobs):
        with self._stats:
            self._jobs[name][size] += jobs

    def stream_info(self):
        with self._stats:
            return dict(workers=self._workers, minimum=dict(self._minimum),
                        extra_scratch_bytes=sum(a.nbytes for a in self._scratch[1:]),
                        jobs={k: dict(v) for k, v in self._jobs.items()})

    def reset_counters(self):
        self._feed.reset_counters()
        with self._stats:
            for counts in self._jobs.values():
                counts.clear()

    def execution(self, batches=None):
        actual = self._feed.execution(batches)
        with self._stats:
            for name, counts in self._jobs.items():
                expected = {n: calls * self._count(name, n) for n, calls in actual[name]["batches"].items()}
                if counts != expected:
                    raise RuntimeError(f"{name} 전처리 작업 수가 실제 엔진 배치와 일치하지 않습니다.")
        return actual

    @torch.inference_mode()
    def detect_people(self, images, mark=None):
        if self._closed:
            raise RuntimeError("전처리 작업이 종료되었습니다.")
        n = len(images)
        if self._count("det", n) == 1:
            rows = self._feed.detect_people(images, mark)
            self._record("det", n, 1)
            return rows
        feed = self._feed._det
        with feed.lock:
            parts = self._parts("det", images, feed.view(n))
            inverse = np.concatenate(_split(self._pool, _detector, parts))
            if mark:
                mark("det_prepare")
            outputs = feed.run(self._feed.model.det, n)
        if mark:
            mark("det_forward")
        boxes = self._feed.model.boxes(outputs, images, inverse)
        if mark:
            mark("pick_boxes")
        rows = list(zip(images, boxes, strict=True))
        self._record("det", n, len(parts))
        return rows

    @torch.inference_mode()
    def estimate_poses(self, detections, mark=None):
        if self._closed:
            raise RuntimeError("전처리 작업이 종료되었습니다.")
        n = len(detections)
        if self._count("pose", n) == 1:
            result = self._feed.estimate_poses(detections, mark)
            self._record("pose", n, 1)
            return result
        feed = self._feed._pose
        with feed.lock:
            parts = self._parts("pose", detections, feed.view(n))
            prepared = _split(self._pool, _pose, parts)
            # 픽셀은 이미 연속이다. 현재 사진의 좌표 변환 정보만 원래 순서로 합친다.
            images, centers, scales = (list(chain.from_iterable(group)) for group in zip(*prepared, strict=True))
            if mark:
                mark("pose_prepare")
            axes = feed.run(self._feed.model.pose, n)
        if mark:
            mark("pose_forward")
        result = self._feed.model.coordinates(axes, centers, scales, images)
        if mark:
            mark("coordinates")
        self._record("pose", n, len(parts))
        return result


class Streamed(PrecisionFallback):
    """기존 trt_pipeline의 단일 호출과 검출·관절 분리 호출을 모두 지원한다."""

    def __init__(self, pipeline, *, workers=2, pose_min=4, det_min=None):
        if not isinstance(pipeline, PrecisionFallback):
            raise ValueError("trt_pipeline의 직접 추론 모델이 필요합니다.")
        fast = _Inputs(pipeline.fast, workers, pose_min, det_min)
        super().__init__(fast, pipeline.reference, rule=pipeline.rule, retry_batch=pipeline.retry_batch)

    def stream_info(self):
        return self.fast.stream_info()

    def close(self):
        self.fast.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
