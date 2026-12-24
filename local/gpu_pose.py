"""직접 TensorRT용 관절 입력 실험. 외부에 검출·관절 엔진을 따로 공유하지 않는다.

direct_trt.prepare로 예열한 모델에 대해 fast = gpu_pose.prepare(fast, maximum=4)로
PinnedInputs를 대체한다. backend="torch"는 JIT 없이 같은 정수표를 적용한다.
"""

from collections import Counter
from dataclasses import dataclass
from weakref import ref

import cv2
import numpy as np
import torch

if __package__:
    from . import fast_jpeg, gpu_pose_evidence as evidence, warp_review as warp
else:
    import fast_jpeg
    import gpu_pose_evidence as evidence
    import warp_review as warp


def _torch_kernel(src, table, dst):
    """Triton 없이 실행하는 대조군이다. 각 기기 연산과 중간 배열 비용이 더 든다."""
    rgb = warp.warp_rgb(src.view(-1, 3), table)
    if len(rgb) == len(dst):
        dst.copy_(rgb)
    else:
        slots = (table[:, 0] // (640 * 640)).long()
        dst.index_copy_(0, slots, rgb)


@dataclass(eq=False, slots=True)
class _Batch:
    """검출 결과가 전달되는 동안만 배치가 전용 장치 버퍼를 소유한다."""

    owner: object
    images: tuple
    boxes: tuple
    snapshot: object

    def take(self, owner, pairs):
        # 같은 모델의 관절 전송 잠금 안에서 한 번만 분리한다.
        if (self.owner is not owner or len(pairs) != len(self.images) or
                any(not isinstance(tag, _Tag) or tag.batch is not self or tag.index != i or
                    self.images[i]() is not image for i, (image, tag) in enumerate(pairs))):
            raise ValueError("다른 모델·배치·사진이거나 이미 사용한 검출 결과입니다.")
        rows = [(pair[0], box) for pair, box in zip(pairs, self.boxes, strict=True)]
        snapshot, self.snapshot = self.snapshot, None
        self.owner, self.images, self.boxes = None, (), ()
        return rows, snapshot


@dataclass(eq=False, frozen=True, slots=True)
class _Tag:
    batch: _Batch
    index: int


def _snapshot(stage, size):
    # 검출의 다음 호출도 이 스트림에서만 입력을 덮어쓴다. 두 칸 순환 버퍼를 쓰면
    # 워커 예열 중 여러 검출 배치가 관절 워커를 기다릴 때 문제가 생긴다.
    with stage.lock, torch.cuda.stream(stage.stream):
        if stage.failed or stage.resource.failed or stage.bound_size != size:
            raise RuntimeError("현재 배치의 검출 입력을 확인할 수 없습니다.")
        canvas = stage.source.clone()
        ready = torch.cuda.Event()
        ready.record(stage.stream)
        return canvas, ready


def _grid(rows, slots, rule):
    """압축한 표에도 원래 배치 위치를 넣어 중간 RGB 버퍼와 재정렬을 생략한다."""
    if not slots or tuple(sorted(set(slots))) != slots or not 0 <= slots[0] <= slots[-1] < len(rows):
        raise ValueError("원래 순서의 고유한 검출 위치가 필요합니다.")
    shapes = [rows[i][0].shape[:2] for i in slots]
    plan = warp.plan(shapes, [rows[i][1] for i in slots], rule, canvas=(640, 640))
    values = plan.table.numpy()
    values[:, 0] = np.asarray(slots, np.int32) * (640 * 640)
    if (values.dtype != np.int32 or values.shape not in ((len(slots), warp.COMPACT), (len(slots), warp.GENERAL))
            or not values.flags.c_contiguous or np.any(values[:, 1] != 640)
            or not np.array_equal(values[:, 2:4], shapes)):
        raise RuntimeError("검출 입력과 정수표의 크기가 일치하지 않습니다.")
    return plan


@dataclass(eq=False, slots=True)
class _Input:
    pixels: torch.Tensor
    cpu_slots: tuple
    table: object
    snapshot: object

    def write(self, stage, launch):
        dest = stage.source
        if (dest.shape != self.pixels.shape or not dest.is_contiguous() or dest.dtype != torch.uint8
                or tuple(dest.shape[1:]) != fast_jpeg.POSE):
            raise ValueError("관절 입력 주소의 형식이 다릅니다.")
        if self.table is None:
            dest.copy_(self.pixels, non_blocking=True)
            return
        canvas, ready = self.snapshot
        if (canvas.shape != (len(dest), *fast_jpeg.DETECTOR) or not canvas.is_contiguous()
                or canvas.dtype != torch.uint8 or canvas.device != dest.device):
            raise ValueError("검출 원본 버퍼가 관절 입력 배치와 다릅니다.")
        table = self.table.to(dest.device, non_blocking=True)
        for j, slot in enumerate(self.cpu_slots):
            dest[slot].copy_(self.pixels[j], non_blocking=True)
        # 검출 스트림에서 복사를 끝낸 뒤에만 읽는다. 예외·호출 종료 시에도
        # 관절 스트림이 다 읽기 전에는 할당기가 해당 장치 메모리를 재사용할 수 없다.
        stage.stream.wait_event(ready)
        canvas.record_stream(stage.stream)
        launch(canvas, table, dest)


def _prepare(rows, snapshot, rule, pixels, scratch):
    n = len(rows)
    slots = tuple(i for i, (image, box) in enumerate(rows)
                  if max(image.shape[:2]) == 640 and np.asarray(box).dtype == np.float32)
    table = None
    centers, scales = [None] * n, [None] * n
    if slots:
        try:
            plan = _grid(rows, slots, rule)
        except ValueError:
            # 수치적으로 특이한 아핀이나 큰 좌표는 기존 OpenCV의 판단을 따른다.
            slots = ()
        else:
            if snapshot is None:
                raise RuntimeError("해당 배치의 검출 원본을 전달받지 못했습니다.")
            table = plan.table.pin_memory() if pixels.is_pinned() else plan.table
            for j, i in enumerate(slots):
                centers[i], scales[i] = plan.center[j], plan.scale[j]
    cpu = tuple(i for i in range(n) if i not in slots)
    if cpu:
        _, c, s = fast_jpeg._pose([rows[i] for i in cpu], pixels.numpy()[:len(cpu)], scratch)
        for j, i in enumerate(cpu):
            centers[i], scales[i] = c[j], s[j]
    return _Input(pixels, cpu, table, snapshot), centers, scales


class _PoseStage:
    """관절 입력을 채우는 부분만 바꾼다. 그래프와 결과·동점·신뢰도 처리는 원본을 사용한다."""

    def __init__(self, stage, launch):
        self.stage, self.launch = stage, launch

    def __getattr__(self, name):
        return getattr(self.stage, name)

    def run(self, prepared, on_dense=None):
        stage = self.stage
        if not isinstance(prepared, _Input) or on_dense is not None:
            raise ValueError("관절 전용 입력이 필요합니다.")
        size = len(prepared.pixels)
        if not 1 <= size <= stage.options.maximum:
            raise ValueError("엔진의 최대 배치를 벗어났습니다.")
        with stage.lock, torch.cuda.stream(stage.stream):
            if not stage.ready or stage.failed or stage.resource.failed:
                raise RuntimeError("예열된 정상 TensorRT 문맥이 필요합니다.")
            try:
                stage._bind(size)
                prepared.write(stage, self.launch)
                result = stage._result(stage._infer(size), None)
                # 기존 input_bytes는 논리 입력 크기다. 실제 전송 바이트는 warp_stats로 분리한다.
                stage.in_bytes += stage.source.numel()
                stage.calls[size] += 1
                if size in stage.capture_batches:
                    stage.replays[size] += 1
                return result
            except BaseException:
                stage.failed = stage.resource.failed = True
                stage.stream.synchronize()
                raise


class _Inputs(fast_jpeg.PinnedInputs):
    def __init__(self, model, maximum, rule, *, pin_memory, backend, version):
        super().__init__(model, maximum=maximum, pin_memory=pin_memory)
        self._rule = rule
        self._backend, self._version = backend, version
        self._owner = object()
        self._stats = Counter()

    def feed_info(self):
        info = dict(backend=self._backend, version=self._version, opencv=cv2.__version__,
                    fused_translation=self._rule[0], fused_row=self._rule[1])
        return dict(super().feed_info(), warp=info)

    def reset_counters(self):
        with self._det.lock, self._pose.lock:
            self.model.reset_counters()
            self._owner = object()
            self._stats.clear()

    def warp_stats(self):
        """사진이나 배치별 자료 없이 완료한 관절 입력의 집계만 돌려준다."""
        with self._pose.lock:
            return {key: self._stats[key] for key in evidence.FIELDS}

    def execution(self, batches=None):
        actual = self.model.execution(batches)
        actual["pose"]["warp"] = self.warp_stats()
        evidence.check(self.feed_info(), actual, self._backend)
        return actual

    @torch.inference_mode()
    def detect_people(self, images, mark=None):
        n = len(images)
        with self._det.lock:
            inverse = fast_jpeg._detector(images, self._det.view(n))
            if mark:
                mark("det_prepare")
            outputs = self._det.run(self.model.det, n)
            # 검출 결과의 호스트 복사는 이미 끝났다. 다음 검출을 허용하기 전에
            # 같은 스트림에 이 배치만을 위한 비동기 장치 복사를 등록한다.
            snapshot = (_snapshot(self.model.stages["det"], n)
                        if any(max(im.shape[:2]) == 640 for im in images) else None)
            owner = self._owner
        if mark:
            mark("det_forward")
        boxes = tuple(self.model.boxes(outputs, images, inverse))
        if len(boxes) != n:
            raise ValueError("사진과 검출 상자의 수가 다릅니다.")
        if mark:
            mark("pick_boxes")
        batch = _Batch(owner, tuple(map(ref, images)), boxes, snapshot)
        return [(image, _Tag(batch, i)) for i, image in enumerate(images)]

    @torch.inference_mode()
    def estimate_poses(self, detections, mark=None):
        n = len(detections)
        with self._pose.lock:
            self._pose.view(n)
            tag = detections[0][1]
            if not isinstance(tag, _Tag):
                raise ValueError("해당 모델에서 만든 검출 배치가 필요합니다.")
            rows, snapshot = tag.batch.take(self._owner, detections)
            prepared, centers, scales = _prepare(rows, snapshot, self._rule, self._pose.tensor[:n], self._scratch)
            if mark:
                mark("pose_prepare")
            try:
                axes = self.model.pose(prepared)
            except BaseException:
                self._pose.failed = True
                raise
            table = prepared.table
            cpu = len(prepared.cpu_slots)
            self._stats.update(batches=1, images=n, gpu=n-cpu, cpu=cpu, mixed_batches=int(0 < cpu < n),
                               gpu_batches=int(cpu < n), snapshot_batches=int(snapshot is not None),
                               general_images=n-cpu if table is not None and table.shape[1] == warp.GENERAL else 0,
                               snapshot_d2d_bytes=snapshot[0].nbytes if snapshot is not None else 0,
                               table_h2d_bytes=table.nbytes if table is not None else 0,
                               crop_h2d_bytes=cpu * 384 * 288 * 3, logical_pose_bytes=prepared.pixels.nbytes)
        if mark:
            mark("pose_forward")
        result = self.model.coordinates(axes, centers, scales, [image for image, _ in rows])
        if mark:
            mark("coordinates")
        return result


def _verify(launch, rule, device):
    """첫 요청 전에 합성 픽셀로 압축표·전체표의 실제 커널과 OpenCV를 대조한다."""
    rng = np.random.default_rng(914)
    image = rng.integers(256, size=(353, 640, 3), dtype=np.uint8)
    canvas = np.full((2, 640, 640, 3), 114, np.uint8)
    canvas[1, :353] = image
    source = torch.from_numpy(canvas).to(device)
    box = np.float32([0, 0, 640, 353])
    simple = _grid(((image, box), (image, box)), (1,), rule)
    if simple.table.shape[1] != warp.COMPACT:
        raise RuntimeError("압축표로 검증할 수 있는 기준 입력이 필요합니다.")
    shear = np.float64([[.89, .125, 31.84], [-.04, .918, 11.77]])
    columns, lines = warp.deltas(shear, rule)
    meta = np.int32([640 * 640, 640, 353, 640])
    full = torch.from_numpy(np.concatenate((meta, columns.ravel(), lines.ravel()))[None])
    for table, matrix in ((simple.table, warp.matrix(box)[0]), (full, shear)):
        expected = cv2.warpAffine(image, matrix, (288, 384), flags=cv2.INTER_LINEAR)
        target = torch.full((2, 384, 288, 3), 177, dtype=torch.uint8, device=device)
        launch(source, table.to(device), target)
        actual = target.cpu().numpy()
        if not np.all(actual[0] == 177) or not np.array_equal(actual[1], expected[:, :, ::-1]):
            raise RuntimeError("관절 커널의 RGB 픽셀 또는 출력 위치가 OpenCV와 다릅니다.")


def prepare(model, maximum=4, *, backend="triton"):
    """예열한 독립 DirectModel 한 개의 소유권을 받는다. 원본 모델을 병행 호출하지 않는다."""
    if __package__:
        from .direct_trt import DirectModel
    else:
        from direct_trt import DirectModel
    if backend not in ("torch", "triton"):
        raise ValueError("torch 또는 triton 관절 커널을 명시하세요.")
    if type(maximum) is not int or not 1 <= maximum <= 4 or not isinstance(model, DirectModel):
        raise ValueError("배치 1~4를 지원하는 직접 TensorRT 모델이 필요합니다.")
    for name in ("det", "pose"):
        stage = model.stages[name]
        if (stage.name != name or not stage.ready or stage.failed or stage.resource.failed
                or stage.options.maximum < maximum or stage.input.device != torch.device("cuda:0")
                or stage.input.dtype != torch.uint8 or not stage.input.is_contiguous()
                or tuple(stage.input.shape[1:]) != (fast_jpeg.POSE if name == "pose" else fast_jpeg.DETECTOR)):
            raise ValueError("검출과 관절 양쪽의 CUDA 예열·입력 형식을 확인하세요.")
    if backend == "triton":
        import triton
        if __package__:
            from .gpu_pose_kernel import launch
        else:
            from gpu_pose_kernel import launch
        version = str(triton.__version__)
    else:
        launch, version = _torch_kernel, str(torch.__version__)
    rule = warp.calibrate()
    pose = model.stages["pose"]
    with torch.cuda.stream(pose.stream):
        _verify(launch, rule, pose.input.device)
    # 원본 객체의 메서드 또는 전역 상태를 교체하지 않고 신뢰도 수집 API도 유지한다.
    staged = DirectModel(dict(model.stages, pose=_PoseStage(pose, launch)), model.cfg)
    return _Inputs(staged, maximum, rule, pin_memory=True, backend=backend, version=version)
