"""GPU 한 대에서 사진 속 사람의 관절을 찾는 서비스. 모델은 하나이고 부하에 따라 계산하는 정밀도만 바꾼다.

한산(calm)    모든 사진을 FP32로 계산한다. GPU가 남으므로 기준 모델과 같은 답을 내는 것이 먼저다.
보통(steady)  FP16으로 답하고, 답이 FP32와 달라질 만한 사진만 검출부터 FP32로 다시 계산한다.
혼잡(rush)    FP16으로만 답한다. 큰 사람이 분명한 사진에서는 작은 사람을 찾는 출력부를 계산하지 않는다
              (fused_engine.Hurried). 혼잡이 이어지면 요청을 한 장씩 처리하고, 검출을 곧 시작할 수 있을 때만 받는다
              (server.Late).

FP16과 FP32의 답이 허용 오차 넘게 다른 사진은 1% 안팎이다. 그런데도 한산할 때와 보통일 때 FP32를 쓰는 것은 장애에서
돌아왔는지를 짧은 구간의 정답률(10초에 99%)로 판단하기 때문이다. 요청이 적으면 오답 한두 건으로 그 기준을 못 넘는다.
"""
from collections import Counter, deque
import json
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import torch

if __package__:
    from inference.server import create_app, serve
    from . import fused_engine, joint_stability, tie_order
    from .fast_jpeg import DETECTOR, POSE, _detector, _pose, decode_jpeg, frame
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
    from fast_jpeg import DETECTOR, POSE, _detector, _pose, decode_jpeg, frame
    from native_cpu import restore_pose
    from onnx_best import restore_cells


ROOT = Path(__file__).resolve().parent / "results"
MAXIMUM = 4
# 보통일 때 FP32로 다시 계산할 사진을 고르는 기준이다. FP16의 검출 점수는 FP32와 0.001쯤 다르므로 1·2위의 차이가
# 그 정도이면 다른 상자가 뽑힐 수 있고, 1위가 「사람 있음」 기준에 그만큼 가까우면 상자 대신 사진 전체를 쓰게 될 수
# 있다. 관절은 답이 허용 오차를 넘을 확률을 joint_stability로 구한다.
# 관절만 다시 계산하는 것은 소용이 없다. 상자가 0.01px만 달라도 잘라 낸 입력이 바뀌어, 관절을 FP32로 계산해도
# 틀리는 사진 수가 거의 줄지 않았다(5,500장 중 152장이 135장).
# 다시 계산한 답은 50ms쯤 걸려 전체 응답 시간의 p99를 정한다. 기준이 .002와 .03이던 이미지는 사진의 8.6%를 다시
# 계산했고 p99가 50ms였다(AWS 실측). 지금 커널로 5,500장의 답을 구해 세면(확률표는 다섯 조각으로 나눠 교차 검증) 표본
# 831장에서 다시 계산하는 사진이 7.7%에서 3.5%로 줄고, 남는 오답은 5장에서 6장(0.72%)이 된다. 다시 계산하지 않으면
# 11장(1.32%)이다. 5,500장 전체로는 10.7%가 7.0%로 줄고, 남는 오답은 0.69%에서 0.87%가 된다.
MARGIN = .0005
CHANCE = .10


class Pace:
    """최근 도착 간격만 보고 한산·보통·혼잡을 고른다. (건수, 초)는 그 시간 안에 그만큼 왔다는 뜻이다."""
    # 0.3초에 30건이 몰리면 바로 빠른 계산으로 바꾼다. 요청을 골라 받는 것(직전 접수)은 그 속도가 1초 이어질 때(FULL)만
    # 하고, FULL 아래로 내려가면 혼잡에서 나온다. 잠깐 몰린 것까지 골라 받으면 처리할 수 있는 요청을 거절한다. 두 대만 남아
    # 한 대에 초당 83건이 올 때 그렇다(한 대는 초당 120장을 처리한다). 재생하면(local/pace_replay.py) 503이 1~7%에서 0~0.7%로
    # 준다. 들어가는 기준을 높이면 안 된다. 여덟 대가 혼잡할 때 일부가 보통 방식에 남는다. 그런 호스트는 답이 늦어 로드
    # 밸런서가 요청을 덜 보내므로 높은 기준에는 끝내 닿지 못한다.
    RUSH, FULL = (30, .3), (100, 1.)
    # FP32는 한 장에 31ms(AWS 실측)라 초당 32장이 한계다. 그 절반에서 넘어가면 불규칙하게 몰려도 줄이 길어지지 않는다.
    # 돌아오는 기준은 FP32로 넉넉히(3할) 처리할 수 있는 만큼으로 둔다. 더 낮추면 다른 호스트를 잃어 몫이 늘었을 때 잠깐
    # 몰린 것만으로 FP16에 들어가 돌아오지 못한다. 요청이 적을 때는 오답 두 건으로도 10초 정답률이 99% 아래로 내려간다.
    STEADY, QUIET = (16, 1.), (10, 1.)

    def __init__(self):
        self.times = deque(maxlen=max(count for count, _ in (self.RUSH, self.FULL, self.STEADY, self.QUIET)))
        self.mode = "calm"

    def _seen(self, rule, now):
        count, seconds = rule
        return len(self.times) >= count and self.times[-count] > now - seconds

    def full(self, now):
        """혼잡이 1초 넘게 이어져 요청을 골라 받아야 하면 참이다."""
        return self.mode == "rush" and self._seen(self.FULL, now)

    def arrival(self, now):
        # 접수하지 않을 요청도 센다. 받은 것만 세면 혼잡할수록 한산해 보인다.
        self.times.append(now)
        if self._seen(self.RUSH, now) or self.full(now):
            self.mode = "rush"
        elif self._seen(self.STEADY, now) or self.mode != "calm" and self._seen(self.QUIET, now):
            self.mode = "steady"
        else:
            self.mode = "calm"
        return self.mode


class Pulse:
    """호스트가 직접 센 도착 수를 5초마다 한 줄로 표준 출력에 쓴다. 몰리기 시작한 것과 혼잡이 끝난 것을 먼저 알린다.

    로드 밸런서의 요청 수는 1분 단위이고 1~3분 늦게 나온다. 그것만 보면 늘릴 때는 준비가 늦고, 줄일 때는 한가한
    호스트가 켜져 있다. 줄은 CloudWatch 지표 형식(EMF)이라 로그 드라이버가 그대로 보내면 지표가 된다. 지표는 둘이다.
    Arrivals는 그 5초에 온 요청 수이고, 템플릿의 경보가 모든 호스트의 값을 더해 대수를 늘린다. Quiet은 0 또는 1이고,
    호스트 여섯 대 이상이 1일 때만 줄이므로 대상에서 빠져 요청이 끊긴 호스트 몇 대로는 줄지 않는다.

    Quiet은 혼잡(초당 HOT건 이상)이 HOT_TICKS번 이어진 적이 있고, 최근 LOW_TICKS번에 온 요청이 LOW건 이하일 때
    1이다. 처음부터 한산한 호스트는 늘 0이다. LOW는 기존 축소 기준(분당 200건)을 최대 대수 8로 나눈 30초 몫이라,
    줄어서 두 대만 남으면 요청이 분당 50건만 와도 한 대의 몫이 이 값을 넘어 다시 0이 된다.
    """
    TICK = 5
    # Pace.FULL과 같은 초당 100건이다. 60초 이어져야 혼잡을 겪은 것으로 본다.
    HOT, HOT_TICKS = 100, 12
    LOW, LOW_TICKS = 12, 6
    VARIABLE = "METRIC_NAMESPACE"

    def __init__(self, namespace, total):
        self.namespace, self.total = namespace, total
        self.seen = self.streak = 0
        self.armed = False
        self.recent = deque(maxlen=self.LOW_TICKS)

    def tick(self, stamp):
        """stamp(초)까지 온 요청으로 한 줄을 만든다. 호스트마다 10초에 두 줄이 되도록 stamp는 5의 배수로 준다."""
        total = self.total()
        count, self.seen = total - self.seen, total
        self.recent.append(count)
        self.streak = self.streak + 1 if count >= self.HOT * self.TICK else 0
        self.armed = self.armed or self.streak >= self.HOT_TICKS
        quiet = self.armed and len(self.recent) == self.LOW_TICKS and sum(self.recent) <= self.LOW
        metric = {"Namespace": self.namespace, "Dimensions": [["Service"]],
                  "Metrics": [{"Name": name, "Unit": "Count", "StorageResolution": 1} for name in ("Quiet", "Arrivals")]}
        return json.dumps({"_aws": {"Timestamp": int(stamp * 1000), "CloudWatchMetrics": [metric]},
                           "Service": "inference", "Quiet": int(quiet), "Arrivals": count, "Armed": self.armed},
                          separators=(",", ":"))

    def run(self, clock=time.time, sleep=time.sleep, turns=None):
        """5초 눈금마다 한 줄을 쓴다. 늦게 깨어 눈금을 건너뛰면 그동안의 요청은 다음 줄에 합쳐진다."""
        while turns is None or turns > 0:
            now = clock()
            due = (now // self.TICK + 1) * self.TICK
            sleep(due - now)
            try:
                # 로그 한 줄이 JSON 객체 하나여야 지표가 된다. 그래서 줄을 한 번에 쓴다. 다른 로그는 표준 오류로 나가고,
                # 표준 출력에는 기동할 때 웹 서버가 쓰는 안내 줄만 더 있다.
                sys.stdout.write(self.tick(due) + "\n")
                sys.stdout.flush()
            except Exception:
                # 신호를 못 써도 추론은 계속한다. 신호가 없으면 대수 조절은 로드 밸런서 지표만으로 한다.
                logging.exception("도착 수 신호를 쓰지 못했습니다.")
            turns = None if turns is None else turns - 1

    @classmethod
    def start(cls, model, environ=os.environ):
        """지표 이름 공간이 환경 변수로 왔을 때만 신호를 낸다. 없으면 아무것도 하지 않는다."""
        namespace = environ.get(cls.VARIABLE, "").strip()
        if not namespace:
            return None
        pulse = cls(namespace, lambda: model.arrived)
        threading.Thread(target=pulse.run, name="pulse", daemon=True).start()
        return pulse


class Shot:
    """받은 사진과 그 검출 입력. 검출 작업자가 GPU만 돌리도록 크기 조절은 요청 스레드에서 끝낸다."""
    __slots__ = ("image", "pixels", "inverse", "source")

    def __init__(self, image, *, pinned=True):
        self.image, self.source = image, None
        self.pixels = torch.empty(DETECTOR, dtype=torch.uint8, pin_memory=pinned)
        self.inverse = _detector([image], self.pixels.numpy()[None])[0]
        height, width = image.shape[:2]
        if max(height, width) < 640:
            # 사람은 원본에서 잘라낸다. 긴 변이 640이면 검출 입력이 곧 원본이고, 작은 사진은 늘려 넣으므로 따로 올린다.
            self.source = torch.empty(DETECTOR, dtype=torch.uint8, pin_memory=pinned)
            np.copyto(self.source.numpy()[:height, :width], image)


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


class Batch:
    """검출이 끝난 배치. 상자를 정한 사진(picked)은 관절 계산까지 GPU에 올라가 있고, ticket으로 그 결과를 받는다."""

    def __init__(self, shots, mode):
        self.shots, self.mode = shots, mode
        self.picked, self.boxes, self.frames, self.ticket = [], [], [], None

    def __len__(self):
        return len(self.shots)


class Model:
    """검출 작업자 둘과 관절 작업자가 서로 다른 배치를 동시에 처리한다. 방식은 검출을 시작할 때 정해 관절까지 유지한다.

    검출 작업자는 상자를 정하자마자 관절 계산까지 GPU에 올린다. 결과를 넘겨받은 다른 작업자가 올리면 스레드가 바뀌고
    이벤트 루프를 거치는 동안 GPU가 다음 일을 기다린다.
    """

    def __init__(self, engine, cfg, *, pinned=True):
        self.engine, self.cfg, self.pinned = engine, cfg, pinned
        self.pace, self.counts = Pace(), Counter()
        # 접수하지 않은 것까지 지금까지 온 요청 수. 요청 스레드만 올리고 Pulse가 읽는다.
        self.arrived = 0
        # 사람이 있다고 보는 최소 점수를 검출 요약과 같은 로짓으로 바꾼 값이다.
        self.floor = math.log(cfg["threshold"] / (1 - cfg["threshold"]))
        self.crop = torch.empty((1, *POSE), dtype=torch.uint8, pin_memory=pinned)
        self.scratch = np.empty(POSE, np.uint8)

    def on_arrival(self, now):
        """이번 접수부터 쓸 규칙. 혼잡이 이어지면 직전 접수 한 장, 아니면 두 배치까지 기다리게 한다."""
        self.arrived += 1
        self.pace.arrival(now)
        return ("late", 1) if self.pace.full(now) else (2, 0)

    def broken(self):
        return self.engine.failed

    def report(self):
        """15초 집계에 덧붙일 방식별 사진 수와 FP32로 다시 계산한 수(again)."""
        counts, self.counts = self.counts, Counter()
        return dict(counts)

    def _quick_box(self, shot, row, careful):
        """FP16 검출로 정한 상자. FP32로 다시 봐야 할 사진이면 None이다."""
        if careful:
            if min(row[3] - row[4], abs(row[3] - self.floor)) < MARGIN:
                return None
        elif row[2] >= 0 and np.isfinite(row).all():
            # 혼잡할 때는 둘째와의 점수 차나 후보 수를 보지 않고 최고점 후보를 쓴다. 같은 점수로 치는 1e-6은 FP16 오차
            # (0.001)보다 훨씬 작고, 후보가 300개를 넘은 10장(5,500장 중)은 모두 최고점의 사람이 기준 답의 상자였다.
            # 이런 사진은 드물지만 한 장을 다시 계산하면 뒤의 네 장까지 60~80ms가 된다(L4 실측).
            row = row.copy()
            row[2], row[4] = 1, -50
        try:
            return person_box(row, shot, self.cfg)
        except Unsure:
            return None

    def _follow(self, lane, batch, boxes):
        """상자를 정한 사진(번호: 상자)을 잘라 관절 계산까지 올린다."""
        cuts = []
        for i, box in boxes.items():
            image, source = batch.shots[i].image, batch.shots[i].source
            center, scale, matrix = frame(box)
            height, width = image.shape[:2]
            if max(height, width) > 640:
                # 큰 사진은 통째로 올리는 것보다 CPU에서 잘라 올리는 편이 싸다. GPU에서는 잘라낸 것을 그대로 옮긴다.
                height, width, _ = POSE
                source = torch.empty(POSE, dtype=torch.uint8, pin_memory=self.pinned)
                cv2.warpAffine(image, matrix, (width, height), dst=source.numpy(), flags=cv2.INTER_LINEAR)
                matrix = np.eye(2, 3)
            cuts.append((i, source, width, height, matrix))
            batch.frames.append((center, scale))
        batch.picked, batch.boxes = list(boxes), list(boxes.values())
        batch.ticket = self.engine.follow(lane, cuts, batch.mode == "steady")

    def detect_people(self, shots, mark=None):
        batch = Batch(shots, self.pace.mode)
        if batch.mode == "calm":
            return batch                                    # 검출까지 관절 작업자가 FP32로 한다
        with self.engine.detected([shot.pixels for shot in shots], batch.mode == "rush") as (rows, lane):
            boxes = {i: box for i, (shot, row) in enumerate(zip(shots, rows, strict=True))
                     if (box := self._quick_box(shot, row, batch.mode == "steady")) is not None}
            if boxes:
                self._follow(lane, batch, boxes)
        return batch

    def quick(self, batch):
        """이어 올린 관절 계산의 답(번호: 답). 값을 쓸 수 없거나, 보통일 때 답이 흔들릴 만한 사진은 뺀다."""
        cells, signals = self.engine.settle(batch.ticket)
        good = np.isfinite(cells).all(axis=(1, 2))
        if batch.mode == "steady" and good.any():
            good[good] = joint_stability.wrong_probability(signals[good], np.stack(batch.boxes)[good], self.cfg) <= CHANCE
        return {i: restore_pose(c, center, scale, batch.shots[i].image.shape, self.cfg)
                for i, c, (center, scale), ok in zip(batch.picked, cells, batch.frames, good, strict=True) if ok}

    def exact(self, shot):
        """검출부터 관절까지 FP32로 계산한다."""
        box = person_box(self.engine.exact_detect(shot.pixels), shot, self.cfg, self.engine.exact_dense)
        _, (center,), (scale,) = _pose([(shot.image, box)], self.crop.numpy(), self.scratch)
        return restore_pose(self.engine.exact_joints(self.crop[0]), center, scale, shot.image.shape, self.cfg)

    def estimate_poses(self, batch, mark=None):
        self.counts[batch.mode] += len(batch)
        answers = self.quick(batch) if batch.ticket is not None else {}
        if batch.mode != "calm" and len(answers) < len(batch):
            self.counts["again"] += len(batch) - len(answers)
        return [answers[i] if i in answers else self.exact(shot) for i, shot in enumerate(batch.shots)]

    def warmup(self):
        """검출 작업자에서 부른다. 방식과 배치 크기마다 돌려 보고 그 배치들을 관절 작업자의 예열에 넘긴다."""
        blank = np.full((480, 640, 3), 114, np.uint8)
        # 요청이 몰릴 때 고정 메모리를 새로 잡느라 늦지 않도록 미리 잡아 둔다. 결과 자리도 같은 까닭으로 여러 벌을 만든다.
        shots = [Shot(blank, pinned=self.pinned) for _ in range(4 * MAXIMUM)]
        batches = [Batch(shots[:1], "rush") for _ in range(4)]
        batches += [Batch(shots[:n], "steady") for n in range(1, MAXIMUM + 1) for _ in range(2)]
        # 빈 사진에서는 상자가 정해지지 않을 수 있으므로 사진 전체를 상자로 쓴다.
        whole = np.array([0, 0, 640, 480], np.float32)
        for batch in batches:
            with self.engine.detected([shot.pixels for shot in batch.shots], batch.mode == "rush") as (_, lane):
                self._follow(lane, batch, dict.fromkeys(range(len(batch)), whole))
        return batches

    def pose_warmup(self, batches):
        for batch in batches:
            self.quick(batch)
        self.exact(batches[0].shots[0])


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
                      report=model.report, detect_workers=2, batch_size=MAXIMUM, pending_batches=2, adaptive_wait=True,
                      wait_ms=2, admission_ms=0, overload_wait_ms=0, overload_window_ms=100)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    model = load()
    Pulse.start(model)
    serve(build_app(model))
