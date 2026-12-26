"""GPU 한 대에서 사진 속 사람의 관절을 찾는 서비스. 모델은 하나이고 부하에 따라 계산하는 정밀도만 바꾼다.

한산(calm)    모든 사진을 FP32로 계산한다. GPU가 남으므로 기준 모델과 같은 답을 내는 것이 먼저다.
보통(steady)  FP16으로 답하고, 답이 FP32와 달라질 만한 사진만 검출부터 FP32로 다시 계산한다.
혼잡(rush)    FP16으로만 답한다. 큰 사람이 분명한 사진에서는 작은 사람을 찾는 출력부를 계산하지 않는다
              (fused_engine.Hurried). 요청은 한 장씩 처리하고, 검출을 곧 시작할 수 있을 때만 받는다(server.Late).

FP16과 FP32의 답이 허용 오차 넘게 다른 사진은 1% 안쪽이다. 그런데도 한산할 때와 보통일 때 FP32를 쓰는 것은 장애에서
돌아왔는지를 짧은 구간의 정답률(10초에 99%)로 판단하기 때문이다. 요청이 적으면 오답 한두 건으로 그 기준을 못 넘는다.
"""
from collections import Counter, deque
import json
import logging
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

if __package__:
    from inference.server import create_app, serve
    from . import fused_engine, joint_stability, tie_order
    from .fast_jpeg import DETECTOR, POSE, _detector, _pose, decode_jpeg
    from .native_cpu import restore_pose
    from .onnx_best import restore_cells
else:
    here = Path(__file__).resolve().parent
    if not (here / "server.py").is_file():
        sys.path.append(str(here.parent / "inference"))
    from server import create_app, serve
    import fused_engine
    import joint_stability
    import tie_order
    from fast_jpeg import DETECTOR, POSE, _detector, _pose, decode_jpeg
    from native_cpu import restore_pose
    from onnx_best import restore_cells


ROOT = Path(__file__).resolve().parent / "results"
MAXIMUM = 4
# 보통일 때 FP32로 다시 계산할 사진을 고르는 기준이다. FP16의 검출 점수는 FP32와 0.001쯤 다르므로 1·2위의 차이가
# 그 정도이면 다른 상자가 뽑힐 수 있고, 1위가 「사람 있음」 기준에 그만큼 가까우면 상자 대신 사진 전체를 쓰게 될 수
# 있다. 관절은 답이 허용 오차를 넘을 확률을 joint_stability로 구한다.
# 관절만 다시 계산하는 것은 소용이 없다. 상자가 0.01px만 달라도 잘라 낸 입력이 바뀌어, 관절을 FP32로 계산해도
# 틀리는 사진 수가 거의 줄지 않았다(5,500장 중 152장이 135장).
MARGIN = .002
CHANCE = .03


class Pace:
    """최근 도착 간격만 보고 한산·보통·혼잡을 고른다. (건수, 초)는 그 시간 안에 그만큼 왔다는 뜻이다."""
    RUSH, CALMER = (30, .3), (30, .5)
    # FP32는 한 장에 약 40ms라 초당 25장이 한계다. 그 절반에서 넘어가면 불규칙하게 몰려도 줄이 길어지지 않는다.
    STEADY, QUIET = (12, 1.), (6, 1.)

    def __init__(self):
        self.times = deque(maxlen=max(count for count, _ in (self.RUSH, self.CALMER, self.STEADY, self.QUIET)))
        self.mode = "calm"

    def _seen(self, rule, now):
        count, seconds = rule
        return len(self.times) >= count and self.times[-count] > now - seconds

    def arrival(self, now):
        # 접수하지 않을 요청도 센다. 받은 것만 세면 혼잡할수록 한산해 보인다.
        self.times.append(now)
        if self._seen(self.RUSH, now) or self.mode == "rush" and self._seen(self.CALMER, now):
            self.mode = "rush"
        elif self._seen(self.STEADY, now) or self.mode != "calm" and self._seen(self.QUIET, now):
            self.mode = "steady"
        else:
            self.mode = "calm"
        return self.mode


class Shot:
    """받은 사진과 그 검출 입력. 검출 작업자가 GPU만 돌리도록 크기 조절은 요청 스레드에서 끝낸다."""
    __slots__ = ("image", "pixels", "inverse")

    def __init__(self, image, *, pinned=True):
        self.image = image
        self.pixels = torch.empty(DETECTOR, dtype=torch.uint8, pin_memory=pinned)
        self.inverse = _detector([image], self.pixels.numpy()[None])[0]


def decode(raw):
    image = decode_jpeg(raw)
    return None if image is None else Shot(image)


class Unsure(Exception):
    """요약 한 줄로는 사람 상자를 정할 수 없다. 전체 출력이 필요하다."""


def _unsure():
    raise Unsure


def person_box(row, shot, cfg, dense=_unsure):
    """검출 요약 한 줄(fused_engine.summarize)로 사람 상자를 정한다.

    점수가 거의 같은 후보가 있거나 후보가 너무 많으면 dense()로 모든 칸의 출력을 받아 원래 후처리를 그대로 한다.
    """
    seen = []

    def read():
        seen.append(dense())
        return seen[0][None]

    rows = restore_cells(row[None, :3].astype(np.int32), row[None, 3:], read,
                         max_per_img=cfg["max_per_img"], nms_pre=cfg["nms_pre"])
    if seen:
        factors = 1 / float(shot.inverse[0]), 1 / float(shot.inverse[1])
        return tie_order.person_box(*tie_order.unpack_dense(seen[0]), shot.image.shape, factors)
    height, width = shot.image.shape[:2]
    if not len(rows):
        return np.array([0, 0, width, height], np.float32)
    # 여기까지 왔으면 유효한 후보가 하나로 정해졌다. native_cpu.person_box와 같은 식으로 원본 사진의 상자로 되돌린다.
    cell, edges = int(rows[0, 1]), rows[0, 82:]
    level = int(cell >= fused_engine.STARTS[1]) + int(cell >= fused_engine.STARTS[2])
    y, x = divmod(cell - fused_engine.STARTS[level], fused_engine.SIDES[level])
    point = np.array([x, y], np.float32) * fused_engine.STRIDES[level]
    box = np.concatenate((point - edges[:2], point + edges[2:]))
    return np.clip(box, 0, np.float32(DETECTOR[0])) * shot.inverse


class Model:
    """검출 작업자와 관절 작업자가 서로 다른 배치를 동시에 처리한다. 방식은 검출을 시작할 때 정해 관절까지 유지한다."""

    def __init__(self, engine, cfg, *, pinned=True):
        self.engine, self.cfg, self.pinned = engine, cfg, pinned
        self.pace, self.counts = Pace(), Counter()
        # 사람이 있다고 보는 최소 점수를 검출 요약과 같은 로짓으로 바꾼 값이다.
        self.floor = math.log(cfg["threshold"] / (1 - cfg["threshold"]))
        self.crops = torch.empty((MAXIMUM, *POSE), dtype=torch.uint8, pin_memory=pinned)
        self.scratch = np.empty(POSE, np.uint8)

    def on_arrival(self, now):
        """이번 접수부터 쓸 규칙. 혼잡하면 직전 접수 한 장, 아니면 두 배치까지 기다리게 한다."""
        return ("late", 1) if self.pace.arrival(now) == "rush" else (2, 0)

    def broken(self):
        return self.engine.failed

    def report(self):
        """15초 집계에 덧붙일 방식별 사진 수와 FP32로 다시 계산한 수(again)."""
        counts, self.counts = self.counts, Counter()
        return dict(counts)

    def detect_people(self, shots, mark=None):
        mode = self.pace.mode
        self.counts[mode] += len(shots)
        if mode == "calm":
            # 검출까지 관절 작업자가 FP32로 한다.
            return [(shot, None, True) for shot in shots]
        rows = self.engine.detect([shot.pixels for shot in shots], mode == "rush")
        return [(shot, row, mode == "steady") for shot, row in zip(shots, rows, strict=True)]

    def _quick_box(self, shot, row, careful):
        """FP16 검출로 정한 상자. FP32로 다시 봐야 할 사진이면 None이다."""
        if row is None or careful and min(row[3] - row[4], abs(row[3] - self.floor)) < MARGIN:
            return None
        try:
            return person_box(row, shot, self.cfg)
        except Unsure:
            return None

    def _crop(self, pairs):
        _, centers, scales = _pose(pairs, self.crops[:len(pairs)].numpy(), self.scratch)
        return centers, scales

    def exact(self, shot):
        """검출부터 관절까지 FP32로 계산한다."""
        box = person_box(self.engine.exact_detect(shot.pixels), shot, self.cfg, self.engine.exact_dense)
        (center,), (scale,) = self._crop([(shot.image, box)])
        return restore_pose(self.engine.exact_joints(self.crops[0]), center, scale, shot.image.shape, self.cfg)

    def quick(self, shots, boxes, careful):
        """FP16 관절 계산. 값을 쓸 수 없거나, careful일 때 답이 흔들릴 만한 사진의 자리에는 None을 둔다."""
        centers, scales = self._crop([(shot.image, box) for shot, box in zip(shots, boxes, strict=True)])
        cells, signals = self.engine.joints(self.crops[:len(shots)], careful)
        good = np.isfinite(cells).all(axis=(1, 2))
        if careful and good.any():
            good[good] = joint_stability.wrong_probability(signals[good], np.stack(boxes)[good], self.cfg) <= CHANCE
        return [restore_pose(c, center, scale, shot.image.shape, self.cfg) if ok else None
                for c, center, scale, shot, ok in zip(cells, centers, scales, shots, good, strict=True)]

    def estimate_poses(self, found, mark=None):
        results = [None] * len(found)
        careful = found[0][2]
        boxes = {i: box for i, (shot, row, _) in enumerate(found)
                 if (box := self._quick_box(shot, row, careful)) is not None}
        if boxes:
            answers = self.quick([found[i][0] for i in boxes], list(boxes.values()), careful)
            for i, answer in zip(boxes, answers, strict=True):
                results[i] = answer
        for i, (shot, row, _) in enumerate(found):
            if results[i] is None:
                if row is not None:
                    self.counts["again"] += 1
                results[i] = self.exact(shot)
        return results

    def warmup(self):
        """검출 작업자에서 부른다. 배치 크기마다 한 번씩 돌리고 그 사진들을 관절 작업자의 예열에 넘긴다."""
        blank = np.full((480, 640, 3), 114, np.uint8)
        # 요청이 몰릴 때 고정 메모리를 새로 잡느라 늦지 않도록 미리 잡아 둔다.
        shots = [Shot(blank, pinned=self.pinned) for _ in range(4 * MAXIMUM)]
        batches = [shots[:n] for n in range(1, MAXIMUM + 1)]
        for batch in batches:
            self.engine.detect([shot.pixels for shot in batch])
        self.engine.detect([shots[0].pixels], True)
        return batches

    def pose_warmup(self, batches):
        # 빈 사진에서는 상자가 정해지지 않을 수 있으므로 사진 전체를 상자로 쓴다.
        whole = np.array([0, 0, 640, 480], np.float32)
        for batch in batches:
            self.quick(batch, [whole] * len(batch), True)
        self.quick(batches[0], [whole], False)
        self.exact(batches[0][0])
        self.counts.clear()


def load():
    import onnx

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA 장치 한 대가 필요합니다.")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg = json.loads((ROOT / "native-graphs/config.json").read_text())
    if (cfg["threshold"], cfg["strides"], cfg["input_size"], cfg["iou"]) != (.3, [8, 16, 32], [288, 384, 288], .65):
        raise ValueError("기준 모델의 설정이 다릅니다.")
    graphs = [onnx.load(ROOT / f"onnx-compact/{name}.onnx") for name in ("det", "pose")]
    return Model(fused_engine.Engine(*graphs, MAXIMUM), cfg)


def build_app(model):
    return create_app(model.estimate_poses, decode, detect=model.detect_people, warmup=model.warmup,
                      pose_warmup=model.pose_warmup, on_arrival=model.on_arrival, broken=model.broken,
                      report=model.report, batch_size=MAXIMUM, pending_batches=2, adaptive_wait=True, wait_ms=2,
                      admission_ms=0, overload_wait_ms=0, overload_window_ms=100)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    serve(build_app(load()))
