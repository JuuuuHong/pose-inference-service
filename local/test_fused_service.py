"""부하에 따른 정밀도 전환, 흔들리는 사진의 재계산, 검출 요약 복원, HTTP까지의 조립을 가짜 실행기로 확인한다."""
import asyncio
import functools
import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


AVAILABLE = all(find_spec(key) is not None for key in ("numpy", "torch", "onnx", "onnxruntime", "cv2", "aiohttp"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cv2
    import numpy as np
    import torch
    from aiohttp.test_utils import TestClient, TestServer
    import fused_service as service
    import tie_order
    from native_cpu import person_box, pose_input, restore_pose
    from ort_fastpath import summary
    from server import ABORT_CODE, ABORT_DELAY_S, BATCHER

CFG = {"threshold": .3, "strides": [8, 16, 32], "nms_pre": 30000, "max_per_img": 300, "iou": .65, "split": 2.,
       "z_range": 2.1744869, "root_z": 5.14388, "input_size": [288, 384, 288]}


def picture(seed=0, height=480, width=640):
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)


@unittest.skipUnless(AVAILABLE, "수치 환경이 필요합니다.")
class PaceTests(unittest.TestCase):
    def run_at(self, pace, rate, count, start):
        for i in range(count):
            pace.arrival(start + i / rate)
        return start + count / rate

    def test_each_stage_rate_selects_its_mode(self):
        pace = service.Pace()
        self.assertEqual(pace.mode, "calm")
        now = self.run_at(pace, 2.1, 30, 100.)
        self.assertEqual(pace.mode, "calm")
        now = self.run_at(pace, 20.8, 60, now)
        self.assertEqual(pace.mode, "steady")
        now = self.run_at(pace, 41.7, 90, now)
        self.assertEqual(pace.mode, "steady")
        now = self.run_at(pace, 208, 30, now)
        self.assertEqual(pace.mode, "rush")
        now = self.run_at(pace, 750, 500, now)
        self.assertEqual(pace.mode, "rush")
        # 한가해지면 첫 요청부터 다시 FP32로 답한다.
        self.assertEqual(pace.arrival(now + 1.01), "calm")

    def test_modes_do_not_flap_between_their_limits(self):
        pace = service.Pace()
        now = self.run_at(pace, 120, 60, 0.)
        self.assertEqual(pace.mode, "rush")
        # 들어갈 기준(초당 100건)보다 느려도 나올 기준(초당 60건)보다 빠르면 그대로다.
        now = self.run_at(pace, 75, 120, now)
        self.assertEqual(pace.mode, "rush")
        now = self.run_at(pace, 50, 60, now)
        self.assertEqual(pace.mode, "steady")
        now = self.run_at(pace, 75, 120, now)
        self.assertEqual(pace.mode, "steady")
        now = self.run_at(pace, 8, 20, now)
        self.assertEqual(pace.mode, "steady")
        now = self.run_at(pace, 5, 10, now)
        self.assertEqual(pace.mode, "calm")
        self.run_at(pace, 8, 20, now)
        self.assertEqual(pace.mode, "calm")

    def test_arrivals_choose_the_admission_policy(self):
        model = service.Model(None, CFG, pinned=False)
        self.assertEqual(model.on_arrival(0.), (2, 0))
        for i in range(29):
            policy = model.on_arrival(.001 * (i + 1))
        self.assertEqual(policy, ("late", 1))
        self.assertEqual(model.on_arrival(5.), (2, 0))


@unittest.skipUnless(AVAILABLE, "수치 환경이 필요합니다.")
class BoxTests(unittest.TestCase):
    def outputs(self, seed, spread=1.):
        """실제 검출기처럼 낮은 배경 점수 위에 사람 몇 명과 다른 물체가 있는 출력."""
        rng = np.random.default_rng(seed)
        logits = rng.normal(-9, spread, (80, 8400)).astype(np.float32)
        edges = rng.uniform(5, 200, (4, 8400)).astype(np.float32)
        for label in (0, 0, 0, 3, 17):
            logits[label, rng.integers(0, 8400, 6)] = rng.uniform(-3, 3, 6)
        return logits, edges

    def both(self, logits, edges, shot):
        raw = np.concatenate((logits, edges))
        parts = np.split(raw, [6400, 8000], axis=1)
        levels = [torch.from_numpy(p[c].reshape(1, -1, s, s).copy())
                  for c in (slice(0, 80), slice(80, 84)) for p, s in zip(parts, (80, 40, 20))]
        row = summary(levels)[0].numpy()
        reads = []
        got = service.person_box(row, shot, CFG, lambda: reads.append(1) or raw)
        factors = 1 / float(shot.inverse[0]), 1 / float(shot.inverse[1])
        want = tie_order.person_box(*tie_order.unpack_dense(raw), shot.image.shape, factors)
        return got, want, len(reads), row

    def test_summary_row_gives_the_same_box_as_the_full_output(self):
        shot = service.Shot(picture(1, 427, 640), pinned=False)
        reads = 0
        for seed in range(40):
            got, want, read, _ = self.both(*self.outputs(seed), shot)
            np.testing.assert_allclose(got, want, atol=2e-4)
            reads += read
        # 대부분은 요약 한 줄로 끝난다.
        self.assertLess(reads, 8)

    def test_unclear_rows_ask_for_the_full_output(self):
        shot = service.Shot(picture(1), pinned=False)
        logits, edges = self.outputs(3)
        first, second = np.argsort(-logits[0])[:2]
        logits[0, second] = logits[0, first]
        got, want, reads, row = self.both(logits, edges, shot)
        np.testing.assert_allclose(got, want, atol=2e-4)
        self.assertEqual(reads, 1)
        with self.assertRaises(service.Unsure):
            service.person_box(row, shot, CFG)

    def test_picture_without_a_person_uses_the_whole_frame(self):
        shot = service.Shot(picture(1, 300, 500), pinned=False)
        logits, edges = self.outputs(5)
        logits[0] = -9
        logits[0, 7] = -8
        got, want, reads, _ = self.both(logits, edges, shot)
        np.testing.assert_array_equal(got, [0, 0, 500, 300])
        np.testing.assert_array_equal(want, got)
        self.assertEqual(reads, 0)

    def test_box_formula_matches_the_reference_postprocessing(self):
        # 640에 맞춰 줄이면 반올림 때문에 가로와 세로의 비율이 조금 다른 크기다.
        shot = service.Shot(picture(2, 500, 333), pinned=False)
        self.assertNotEqual(shot.inverse[0], shot.inverse[1])
        for cell in (0, 100, 6399 - 85, 6399, 6400, 6400 + 41, 7999 - 45, 7999, 8000, 8000 + 21, 8399 - 22, 8399):
            edges = np.float32([11.3, 12.7, 13.1, 14.9])
            row = np.concatenate(([cell, 5 if cell != 5 else 6, 1], [2., -4.], edges)).astype(np.float32)
            level = (cell >= 6400) + (cell >= 8000)
            start = (0, 6400, 8000)[level]
            scores = [np.zeros((s * s, 80), np.float32) for s in (80, 40, 20)]
            distances = [np.zeros((s * s, 4), np.float32) for s in (80, 40, 20)]
            scores[level][cell - start, 0] = .88
            distances[level][cell - start] = edges
            want = person_box(scores, distances, CFG["strides"], shot.inverse, shot.image.shape, CFG)
            np.testing.assert_array_equal(service.person_box(row, shot, CFG), want)


class Engine:
    """정해 둔 상자와 관절 칸을 돌려준다. 어느 계산이 불렸는지 남긴다."""

    def __init__(self):
        self.failed, self.calls = False, []
        self.row = np.float32([3000, 200, 1, 2., -3., 40, 41, 42, 43])
        self.exact_row = np.float32([3000, 200, 1, 2.001, -3., 50, 51, 52, 53])
        self.unstable, self.broken_cells = set(), set()
        self.dense = None

    def cells(self, hosts, base):
        cells = np.full((len(hosts), 133, 3), base, np.float32)
        for i, host in enumerate(hosts):
            if int(host[0, 0, 0]) in self.broken_cells:
                cells[i, 3] = np.nan
        return cells

    def detect(self, hosts, hurried=False):
        self.calls.append(("hurried" if hurried else "detect", len(hosts)))
        return np.stack([self.row] * len(hosts))

    def joints(self, hosts, judged):
        self.calls.append(("joints", len(hosts), judged))
        signals = np.zeros((len(hosts), 133, 3, 3), np.float32)
        signals[..., 0] = np.inf
        for i, at in enumerate(self.order[:len(hosts)]):
            if at in self.unstable:
                signals[i, ..., 0], signals[i, ..., 1] = 0, 300
        self.order = self.order[len(hosts):]
        return self.cells(hosts, 100.), signals if judged else None

    def exact_detect(self, host):
        self.calls.append(("exact_detect",))
        return self.exact_row

    def exact_dense(self):
        self.calls.append(("exact_dense",))
        return self.dense

    def exact_joints(self, host):
        self.calls.append(("exact_joints",))
        return np.full((133, 3), 200., np.float32)


@unittest.skipUnless(AVAILABLE, "수치 환경이 필요합니다.")
class ModelTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.engine.order = list(range(8))
        self.model = service.Model(self.engine, CFG, pinned=False)
        self.shots = [service.Shot(picture(i), pinned=False) for i in range(3)]

    def ask(self, mode, shots=None):
        self.model.pace.mode = mode
        return self.model.estimate_poses(self.model.detect_people(self.shots if shots is None else shots))

    def expected(self, shot, row, cells):
        box = service.person_box(row, shot, CFG)
        _, center, scale = pose_input(shot.image, box)
        return restore_pose(np.full((133, 3), cells, np.float32), center, scale, shot.image.shape, CFG)

    def test_calm_answers_come_only_from_full_precision(self):
        answers = self.ask("calm")
        self.assertEqual(self.engine.calls, [("exact_detect",), ("exact_joints",)] * 3)
        self.assertEqual(answers, [self.expected(s, self.engine.exact_row, 200.) for s in self.shots])
        self.assertEqual(self.model.report(), dict(calm=3))

    def test_steady_recomputes_only_the_shaky_pictures(self):
        self.engine.unstable = {1}
        answers = self.ask("steady")
        self.assertEqual(self.engine.calls, [("detect", 3), ("joints", 3, True), ("exact_detect",), ("exact_joints",)])
        self.assertEqual(answers, [self.expected(self.shots[0], self.engine.row, 100.),
                                   self.expected(self.shots[1], self.engine.exact_row, 200.),
                                   self.expected(self.shots[2], self.engine.row, 100.)])
        self.assertEqual(self.model.report(), dict(steady=3, again=1))
        self.assertEqual(self.model.report(), {})

    def test_steady_recomputes_when_two_people_score_almost_the_same(self):
        self.engine.row[2:5] = 2, 2., 2. - service.MARGIN / 2
        answers = self.ask("steady")
        # 검출부터 다시 하므로 FP16 관절 계산은 부르지 않는다.
        self.assertEqual(self.engine.calls, [("detect", 3)] + [("exact_detect",), ("exact_joints",)] * 3)
        self.assertEqual(answers[0], self.expected(self.shots[0], self.engine.exact_row, 200.))
        self.assertEqual(self.model.report(), dict(steady=3, again=3))
        self.engine.calls.clear()
        self.ask("rush")
        self.assertEqual(self.engine.calls, [("hurried", 3), ("joints", 3, False)])

    def test_steady_recomputes_when_the_best_score_is_next_to_the_person_threshold(self):
        floor = np.log(CFG["threshold"] / (1 - CFG["threshold"]))
        for offset, again in ((-.5, 1), (.5, 1), (-2, 0), (2, 0)):
            with self.subTest(offset=offset):
                self.engine.calls.clear()
                self.engine.order = list(range(8))
                self.engine.row[2:5] = 1, floor + offset * service.MARGIN, -3.
                answers = self.ask("steady", self.shots[:1])
                row, cells = (self.engine.exact_row, 200.) if again else (self.engine.row, 100.)
                self.assertEqual(answers, [self.expected(self.shots[0], row, cells)])
                self.assertEqual(self.model.report().get("again", 0), again)
        self.engine.calls.clear()
        self.engine.row[3] = floor + service.MARGIN / 2
        self.ask("rush")
        self.assertEqual(self.engine.calls, [("hurried", 3), ("joints", 3, False)])

    def test_rush_answers_without_checking_the_joints(self):
        self.engine.unstable = {0, 1, 2}
        answers = self.ask("rush")
        self.assertEqual(self.engine.calls, [("hurried", 3), ("joints", 3, False)])
        self.assertEqual(answers, [self.expected(s, self.engine.row, 100.) for s in self.shots])
        self.assertEqual(self.model.report(), dict(rush=3))

    def test_unusable_quick_results_fall_back_to_full_precision(self):
        for mode, find in (("steady", "detect"), ("rush", "hurried")):
            with self.subTest(mode=mode):
                self.engine.calls.clear()
                self.engine.order = list(range(8))
                # 요약만으로는 상자를 정할 수 없는 사진: 후보 수가 음수면 점수에 비유한 값이 있었다는 뜻이다.
                self.engine.row[2] = -1
                answers = self.ask(mode, self.shots[:1])
                self.assertEqual(self.engine.calls, [(find, 1), ("exact_detect",), ("exact_joints",)])
                self.assertEqual(answers, [self.expected(self.shots[0], self.engine.exact_row, 200.)])
                # 관절 점수에 비유한 값이 있던 사진
                self.engine.row[2] = 1
                self.engine.calls.clear()
                self.engine.order = list(range(8))
                with patch.object(self.engine, "cells", return_value=np.full((1, 133, 3), np.nan, np.float32)):
                    answers = self.ask(mode, self.shots[:1])
                self.assertEqual(self.engine.calls, [(find, 1), ("joints", 1, mode == "steady"),
                                                     ("exact_detect",), ("exact_joints",)])
                self.assertEqual(answers, [self.expected(self.shots[0], self.engine.exact_row, 200.)])

    def test_mode_chosen_at_detection_is_kept_until_the_answer(self):
        self.engine.unstable = {0}
        self.model.pace.mode = "steady"
        found = self.model.detect_people(self.shots[:1])
        self.model.pace.mode = "rush"
        self.model.estimate_poses(found)
        self.assertEqual(self.engine.calls, [("detect", 1), ("joints", 1, True), ("exact_detect",), ("exact_joints",)])

    def test_crop_matches_the_reference_input(self):
        shot = self.shots[0]
        box = np.float32([100, 50, 300, 420])
        (center,), (scale,) = self.model._crop([(shot.image, box)])
        want, c, s = pose_input(shot.image, box)
        np.testing.assert_array_equal(self.model.crops[0].numpy(), want)
        np.testing.assert_array_equal(np.stack((center, scale)), np.stack((c, s)))

    def test_warmup_runs_every_path_and_leaves_no_counts(self):
        batches = self.model.warmup()
        self.assertEqual([len(b) for b in batches], [1, 2, 3, 4])
        self.assertEqual(self.engine.calls, [("detect", 1), ("detect", 2), ("detect", 3), ("detect", 4), ("hurried", 1)])
        self.engine.order = list(range(40))
        self.engine.calls.clear()
        self.model.pose_warmup(batches)
        self.assertEqual([c for c in self.engine.calls if c[0] == "joints"],
                         [("joints", n, True) for n in (1, 2, 3, 4)] + [("joints", 1, False)])
        self.assertEqual(self.engine.calls[-2:], [("exact_detect",), ("exact_joints",)])
        self.assertEqual(self.model.report(), {})

    def test_engine_failure_is_reported_to_the_server(self):
        self.assertFalse(self.model.broken())
        self.engine.failed = True
        self.assertTrue(self.model.broken())



class Numbered:
    """사진마다 크기, 사람 상자, 관절 칸이 다르다. 사진은 한 가지 색이고 그 값이 번호라서, 가짜 실행기는 받은 화소에서
    번호를 읽는다. 답이 다른 사진 것과 바뀌거나 자른 자리가 어긋나면 드러난다."""
    SIZES = (480, 640), (640, 480), (375, 500), (500, 400), (427, 640), (900, 1200)
    # 보통일 때 다시 계산할 사진: 관절 답이 흔들리는 것, 관절 값을 쓸 수 없는 것, 요약으로 상자를 정할 수 없는 것
    SHAKY, BROKEN, UNCLEAR = {1, 6}, {3, 9}, {4}

    def __init__(self):
        self.failed, self.calls = False, []

    @classmethod
    def picture(cls, i):
        return np.full((*cls.SIZES[i % len(cls.SIZES)], 3), 5 + 10 * i, np.uint8)

    @staticmethod
    def number(pixel):
        return round((int(pixel) - 5) / 10)

    @staticmethod
    def row(i, exact):
        # 보폭 32의 칸과 네 변까지의 거리
        return np.float32([8000 + (6 + i % 3) * 20 + 7 + i % 4, 8000, 1, 2., -3., 60 + i + exact, 70 + i, 50 + 2 * i, 80 + i])

    @staticmethod
    def cells(i, exact):
        return np.tile(np.float32([200 + i + exact, 300 + 2 * i, 250 + i]), (133, 1))

    @classmethod
    def answer(cls, i, exact):
        shot = service.Shot(cls.picture(i), pinned=False)
        _, center, scale = pose_input(shot.image, service.person_box(cls.row(i, exact), shot, CFG))
        return json.loads(json.dumps(restore_pose(cls.cells(i, exact), center, scale, shot.image.shape, CFG)))

    def detect(self, hosts, hurried=False):
        self.calls.append(("hurried" if hurried else "detect", len(hosts)))
        rows = np.stack([self.row(self.number(host[0, 0, 0]), False) for host in hosts])
        for row, host in zip(rows, hosts):
            if self.number(host[0, 0, 0]) in self.UNCLEAR:
                row[2] = -1
        return rows

    def joints(self, hosts, judged):
        self.calls.append(("joints", len(hosts)))
        numbers = [self.number(host[192, 144, 0]) for host in hosts]
        cells = np.stack([self.cells(i, False) for i in numbers])
        signals = np.zeros((len(hosts), 133, 3, 3), np.float32)
        signals[..., 0] = np.inf
        for at, i in enumerate(numbers):
            if i in self.BROKEN:
                cells[at, 3] = np.nan
            if i in self.SHAKY:
                signals[at, ..., 0], signals[at, ..., 1] = 0, 300
        return cells, signals if judged else None

    def exact_detect(self, host):
        self.calls.append(("exact_detect", 1))
        return self.row(self.number(host[0, 0, 0]), True)

    def exact_dense(self):
        raise AssertionError("FP32 요약은 모두 상자를 정할 수 있다.")

    def exact_joints(self, host):
        self.calls.append(("exact_joints", 1))
        return self.cells(self.number(host[192, 144, 0]), True)


@unittest.skipUnless(AVAILABLE, "수치 환경이 필요합니다.")
class AssemblyTests(unittest.IsolatedAsyncioTestCase):
    """제출하는 조립(build_app)을 그대로 띄운다. GPU가 있어야 잡을 수 있는 고정 메모리만 쓰지 않는다."""

    async def asyncSetUp(self):
        patcher = patch.object(service, "Shot", functools.partial(service.Shot, pinned=False))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.engine = Numbered()
        self.model = service.Model(self.engine, CFG, pinned=False)
        self.app = service.build_app(self.model)
        self.exits = []
        self.app[BATCHER].abort = self.exits.append
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        # 포트를 열기 전에 끝난 예열이 부른 계산들이다.
        self.warmed = set(self.engine.calls)

    def fix(self, mode):
        def arrival(now):
            self.model.pace.mode = mode
            return mode
        self.model.pace.arrival = arrival

    async def ask(self, i):
        body = cv2.imencode(".jpg", Numbered.picture(i), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        async with self.client.post("/infer", data=body, headers={"X-Request-Id": f"r{i}"}) as reply:
            return reply.status, await reply.json() if reply.status == 200 else None

    async def test_every_request_gets_the_answer_of_its_own_picture(self):
        self.assertEqual(len({json.dumps(Numbered.answer(i, exact)) for i in range(12) for exact in (False, True)}), 24)
        again = Numbered.SHAKY | Numbered.BROKEN | Numbered.UNCLEAR
        for mode, asked, exact in (("calm", range(4), set(range(4))), ("steady", range(12), again),
                                   ("rush", (1,), set()), ("rush", (3,), {3}), ("rush", (4,), {4})):
            self.fix(mode)
            self.engine.calls.clear()
            for i, (status, body) in zip(asked, await asyncio.gather(*map(self.ask, asked)), strict=True):
                with self.subTest(mode=mode, i=i):
                    self.assertEqual((status, body["request_id"]), (200, f"r{i}"))
                    self.assertEqual([body["keypoints_2d"], body["keypoints_3d"]], Numbered.answer(i, i in exact))
            if mode == "steady":
                # 여러 장짜리 배치에서 확인해야 순서가 바뀐 것을 잡는다.
                self.assertGreater(max(n for kind, n in self.engine.calls if kind == "joints"), 1)
        batcher = self.app[BATCHER]
        self.assertEqual((len(batcher.active), len(batcher.arriving), len(batcher.running), batcher.preparing), (0, 0, 0, 0))
        # 15초 집계에 남는 방식별 사진 수
        self.assertEqual(batcher.report(), dict(calm=4, steady=12, rush=3, again=len(again) + 2))

    async def test_every_calculation_is_warmed_before_the_port_opens(self):
        self.assertEqual(self.warmed, {(kind, n) for kind in ("detect", "joints") for n in (1, 2, 3, 4)}
                         | {("hurried", 1), ("exact_detect", 1), ("exact_joints", 1)})
        self.assertEqual((await self.client.get("/health")).status, 200)

    async def test_unreadable_picture_is_refused(self):
        self.engine.calls.clear()
        async with self.client.post("/infer", data=b"\xff\xd8" + b"x" * 50, headers={"X-Request-Id": "x"}) as reply:
            self.assertEqual(reply.status, 400)
        self.assertEqual(self.engine.calls, [])

    async def test_failed_gpu_ends_the_process(self):
        self.fix("steady")

        def fail(*_):
            self.engine.failed = True
            raise RuntimeError("GPU 실행 실패")
        self.engine.detect = fail
        with self.assertLogs(level="ERROR"):
            self.assertEqual((await self.ask(1))[0], 503)
            self.assertEqual((await self.client.get("/health")).status, 503)
            await asyncio.sleep(ABORT_DELAY_S + .2)
        self.assertEqual(self.exits, [ABORT_CODE])


if __name__ == "__main__":
    unittest.main()
