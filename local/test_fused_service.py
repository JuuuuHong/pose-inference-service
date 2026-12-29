"""부하에 따른 정밀도 전환, 흔들리는 사진의 재계산, 검출 요약 복원, HTTP까지의 조립을 가짜 실행기로 확인한다."""
import asyncio
from collections import Counter
from contextlib import contextmanager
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
    import elastic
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
        now = self.run_at(pace, 120, 130, 0.)
        self.assertEqual(pace.mode, "rush")
        # 0.3초씩 끊어 보면 30건에 못 미치는 때가 있어도 1초로 보아 100건이 넘으면 그대로다.
        for _ in range(4):
            now = self.run_at(pace, 90, 29, now)
            self.assertFalse(pace._seen(pace.RUSH, pace.times[-1]))
            self.assertEqual(pace.mode, "rush")
            now = self.run_at(pace, 150, 105, now)
        # 초당 100건 아래가 이어지면 나온다. 한 대가 처리하는 양(초당 120장)보다 적으므로 골라 받을 까닭이 없다.
        now = self.run_at(pace, 90, 100, now)
        self.assertEqual(pace.mode, "steady")
        now = self.run_at(pace, 75, 120, now)
        self.assertEqual(pace.mode, "steady")
        now = self.run_at(pace, 13, 30, now)
        self.assertEqual(pace.mode, "steady")
        now = self.run_at(pace, 8.4, 12, now)
        self.assertEqual(pace.mode, "calm")
        self.run_at(pace, 13, 30, now)
        self.assertEqual(pace.mode, "calm")

    def test_a_short_burst_on_the_remaining_hosts_does_not_keep_them_off_full_precision(self):
        """세 대 가운데 하나를 잃으면 남은 두 대가 초당 8.4건씩 받는다. 그때 한꺼번에 몰려도 1초 남짓 뒤 FP32로 돌아온다."""
        pace = service.Pace()
        now = self.run_at(pace, 5.6, 40, 0.)
        now = self.run_at(pace, 8.4, 60, now)
        self.assertEqual(pace.mode, "calm")
        now = self.run_at(pace, 400, 20, now)
        self.assertEqual(pace.mode, "steady")
        modes = [pace.arrival(now + i / 8.4) for i in range(60)]
        self.assertEqual(set(modes[10:]), {"calm"})

    def test_requests_are_turned_away_only_when_the_rush_lasts(self):
        """0.3초에 30건이 몰리면 바로 빠른 계산으로 바꾸지만, 골라 받는 것은 그 속도가 1초 이어질 때부터다."""
        model, modes, policies = service.Model(None, CFG, pinned=False), [], []
        for i in range(240):
            policies.append(model.on_arrival(i / 120))
            modes.append(model.pace.mode)
        self.assertEqual((modes.index("rush"), set(modes[29:])), (29, {"rush"}))
        self.assertEqual(policies, [(2, 0)] * 99 + [("late", 1)] * 141)
        # 한 대를 잃고 두 대가 3단계를 나눠 받을 때(한 대에 초당 83건)는 모두 받는다.
        self.assertEqual({model.on_arrival(2 + i / 83) for i in range(200)[60:]}, {(2, 0)})
        self.assertEqual((model.pace.mode, model.on_arrival(9.)), ("steady", (2, 0)))


@unittest.skipUnless(AVAILABLE, "수치 환경이 필요합니다.")
class PulseTests(unittest.TestCase):
    """혼잡이 끝났다는 신호(Quiet). 5초 눈금마다 그동안 온 요청 수를 넣어 본다."""

    def setUp(self):
        self.total = 0
        self.pulse = service.Pulse("exam-r7-inference", lambda: self.total)
        self.stamp = 1_800_000_000

    def feed(self, *counts):
        rows = []
        for count in counts:
            self.total += count
            self.stamp += service.Pulse.TICK
            rows.append(json.loads(self.pulse.tick(self.stamp)))
        return rows

    def quiet(self, *counts):
        return [row["Quiet"] for row in self.feed(*counts)]

    def test_a_host_that_never_saw_a_rush_is_never_quiet(self):
        # 1단계(호스트당 초당 0.4건), 2단계(4건), 3단계(21~42건)를 거쳐 다시 한산해져도 줄이자고 하지 않는다.
        self.assertEqual(sum(self.quiet(*[2] * 24, *[21] * 24, *[208] * 24, *[1] * 24)), 0)
        self.assertFalse(self.pulse.armed)

    def test_quiet_starts_thirty_seconds_after_a_minute_long_rush_ends(self):
        self.assertEqual(sum(self.quiet(*[1042] * 11)), 0)
        self.assertFalse(self.pulse.armed)
        self.assertEqual(self.quiet(1042), [0])
        self.assertTrue(self.pulse.armed)
        # 혼잡이 눈금 중간에 끝나면 그 눈금에는 혼잡 때 온 요청이 섞인다. 그 뒤 여섯 눈금이 지나야 Quiet이다.
        self.assertEqual(self.quiet(3750 * 2, 300, 1, 2, 1, 0, 1), [0] * 7)
        self.assertEqual(self.quiet(2, 1, 0), [1, 1, 1])

    def test_a_rush_shorter_than_a_minute_does_not_count(self):
        self.assertEqual(sum(self.quiet(*[1042] * 11, 499, *[1042] * 11, *[0] * 12)), 0)
        # 초당 100건이 기준이다.
        self.assertEqual(self.quiet(*[500] * 12, *[0] * 6)[-1], 1)

    def test_quiet_stops_when_the_remaining_hosts_take_the_whole_load(self):
        self.feed(*[3750] * 12)
        self.assertEqual(self.quiet(*[1] * 6)[-1], 1)
        # 8대가 나누던 초당 1.67건을 2대가 받으면 한 대에 30초 25건이다. 기준(12건)을 넘으므로 더 줄이자고 하지 않는다.
        self.assertEqual(self.quiet(4, 4, 4)[-1], 0)
        self.assertEqual(sum(self.quiet(*[4, 4, 5, 4] * 6)), 0)
        self.assertEqual(self.quiet(2, 2, 2, 2, 2, 2)[-1], 1)
        self.assertEqual(self.quiet(3)[-1], 0)

    def test_a_new_rush_clears_quiet_at_once(self):
        self.feed(*[1042] * 12, *[0] * 6)
        self.assertEqual(self.quiet(1042, 1042), [0, 0])

    def test_each_line_is_one_metric_record_on_the_five_second_grid(self):
        self.total = 7
        line = self.pulse.tick(1_800_000_005)
        self.assertNotIn("\n", line)
        self.assertEqual((line[0], line[-1]), ("{", "}"))
        row = json.loads(line)
        directive, = row["_aws"]["CloudWatchMetrics"]
        self.assertEqual(row["_aws"]["Timestamp"], 1_800_000_005_000)
        self.assertEqual(directive, {"Namespace": "exam-r7-inference", "Dimensions": [["Service"]],
                                     "Metrics": [{"Name": "Quiet", "Unit": "Count", "StorageResolution": 1},
                                                 {"Name": "Arrivals", "Unit": "Count", "StorageResolution": 1}]})
        # 차원과 지표의 값은 같은 줄의 맨 바깥에 있어야 한다.
        self.assertEqual((row["Service"], row["Quiet"], row["Arrivals"], row["Armed"]), ("inference", 0, 7, False))
        self.assertIs(type(row["Quiet"]), int)

    def test_lines_go_out_on_the_grid_and_skipped_ticks_are_merged(self):
        now, naps, out = [1000.2], [], []

        def sleep(seconds):
            naps.append(round(seconds, 3))
            # 두 번째는 6.5초 늦게 깨어 눈금 하나를 건너뛴다.
            now[0] += seconds + (6.5 if len(naps) == 2 else .01)

        class Out:
            write, flush = staticmethod(out.append), staticmethod(lambda: None)

        self.total = 3
        with patch.object(service.sys, "stdout", Out):
            self.pulse.run(clock=lambda: now[0], sleep=sleep, turns=1)
            self.total += 5
            self.pulse.run(clock=lambda: now[0], sleep=sleep, turns=1)
            self.total += 9
            self.pulse.run(clock=lambda: now[0], sleep=sleep, turns=1)
        rows = [json.loads(line) for line in out]
        self.assertTrue(all(line.endswith("}\n") for line in out))
        self.assertEqual(naps, [4.8, 4.99, 3.5])
        self.assertEqual([row["_aws"]["Timestamp"] for row in rows], [1_005_000, 1_010_000, 1_020_000])
        self.assertEqual([row["Arrivals"] for row in rows], [3, 5, 9])

    def test_a_failed_write_does_not_stop_the_signal(self):
        class Broken:
            calls = 0

            def write(self, text):
                Broken.calls += 1
                raise OSError("닫힌 출력")

        with patch.object(service.sys, "stdout", Broken()), self.assertLogs(level="ERROR"):
            self.pulse.run(clock=lambda: 10., sleep=lambda seconds: None, turns=3)
        self.assertEqual(Broken.calls, 3)

    def test_signal_starts_only_when_the_namespace_is_given(self):
        model = service.Model(None, CFG, pinned=False)
        with patch.object(service.threading, "Thread") as thread:
            self.assertIsNone(service.Pulse.start(model, {}))
            self.assertIsNone(service.Pulse.start(model, {"METRIC_NAMESPACE": "  "}))
            thread.assert_not_called()
            pulse = service.Pulse.start(model, {"METRIC_NAMESPACE": "exam-r9-inference"})
        self.assertEqual(thread.call_args.kwargs, dict(target=pulse.run, name="pulse", daemon=True))
        thread.return_value.start.assert_called_once_with()
        # 접수하지 않을 요청도 센다.
        for i in range(40):
            model.on_arrival(.001 * i)
        self.assertEqual((pulse.namespace, json.loads(pulse.tick(5))["Arrivals"]), ("exam-r9-inference", 40))


class Host:
    def __init__(self, index, born, heard):
        # heard: 이 호스트의 신호가 지표로 도착하는가
        self.index, self.born, self.heard, self.count, self.left, self.stop = index, born, heard, 0., None, None
        self.pulse = service.Pulse("exam-r7-inference", lambda: int(self.count))


@unittest.skipUnless(AVAILABLE, "수치 환경이 필요합니다.")
class SignalTimelineTests(unittest.TestCase):
    """경보 네 개(확대, Surge, Quiet, 수요 급감)가 대수를 어떻게 바꾸는지 부하를 1초씩 재생해 본다.

    늘리는 두 경보는 울려 있는 동안 매분 8대를 다시 명령한다. 그래서 줄인 뒤에는 한 번도 울리면 안 된다. 신호가 없거나
    일부 호스트에서만 오거나 늦게 오면, 요청 수만 볼 때보다 늦게 늘리거나 줄이면 안 된다.
    """
    # (초, 초당 요청). 준비 부하, 다섯 단계, 한가한 구간.
    LOAD = ((120, 1.67), (300, 1.67), (540, 16.67), (300, 166.67), (300, 1666.67), (300, 6000.), (360, 1.67))
    OFFSETS, LAGS = (0, 13, 29, 46, 59), (60, 135, 180)
    # 경보는 울리기 시작할 때 정책을 부르고, Auto Scaling 정책은 울려 있는 동안 1분마다 다시 부른다(CloudWatch 사용 설명서).
    RECALL = 60

    def play(self, offset, alb_lag, signal_lag=5, *, heard=8, newest=False, phase=0, boot=270, stop_lag=25,
             watch=True, value=None, lost=None, settle=None, mute=None, load=None, reach=None, launch=60, ended=60,
             own=60, surge=True, turn=None):
        """offset은 부하 시작이 분 경계에서 어긋난 초, alb_lag와 signal_lag는 요청 수(그 분이 끝난 뒤)와 호스트 신호(보낸
        뒤)가 지표로 보이기까지의 초다. heard는 신호가 지표로 도착하는 호스트 수이고, newest면 나중에 뜬 호스트부터 센다.
        watch가 False면 신호를 보는 두 경보(Surge, Quiet)가 없고, surge가 False면 Surge 경보만 없다. 두 경보가 판정하는
        때는 phase이고, turn을 주면 Surge 경보는 그때 판정한다. value는 확대 경보가 보는 값이다. lost초에 호스트 한 대가 죽는다. 줄이는
        정책은 단순 조정이라 그 교체가 끝나고 settle초(그룹의 기본 대기 시간)가 더 지날 때까지 기다린다. 확대
        정책이 대수를 늘릴 때도 같다. 그 활동이 끝나기까지를 launch초로 둔다. 제출 템플릿은 그 대기 시간을 0으로 둔다.
        줄인 뒤에는 그 종료가 끝나는 ended초와 줄이는 정책에 준 대기 시간 own초가 지나야 같은 정책이 다시 응한다.
        mute는 (시작, 끝)초이고 그동안 보낸 신호는 지표가 되지 못한다. load는 LOAD 대신 재생할 부하다.
        reach는 확대 경보가 한 번에 돌아보는 분의 수다. 정하지 않으면 값이 있는 가장 최근 분을 언제나 본다.

        요청 수가 아직 없는 분에는 확대 경보의 값도 없다(IF는 조건 지표의 값이 없는 시각을 버린다). 경보는 값이 있는
        가장 최근 분들로 판정한다.
        """
        value = value or (lambda requests, beats, calm: elastic.surge(requests, beats))
        settle = elastic.GROUP_COOLDOWN if settle is None else settle
        out, hush, early = elastic.scale_out_alarm(), elastic.quiet_alarm(), elastic.surge_alarm()
        need = out.get("DatapointsToAlarm", out["EvaluationPeriods"])
        ends, end = [], offset
        for seconds, rate in load or self.LOAD:
            end += seconds
            ends.append((end, rate))
        voices = set(range(8 - heard, 8) if newest else range(heard)) | ({8, 9} if heard == 8 else set())
        hosts = [Host(i, 0, i in voices) for i in range(elastic.START)]
        requests, stamps = Counter(), {}
        pending, rings, grew, shrunk, sizes = [], [], [], [], []
        desired, mending, rang, woke = len(hosts), 0, None, None

        def seen(stamp):
            return stamps[stamp] if stamp in stamps and stamp + signal_lag <= now else (0, 0, 0)

        def grow():
            nonlocal desired, mending, pending
            if desired == 8:
                return
            grew.append(now)
            pending += [now + boot] * (8 - len(serving) - len(pending))
            desired = 8
            mending = max(mending, now + launch + settle)

        def surging():
            """Surge 경보가 울리는가. 값이 있는 가장 최근 구간들로 판정한다."""
            points = []
            for back in range(12):
                rows = [seen(now // 10 * 10 - 10 * back + step) for step in (0, 5)]
                if any(row[0] for row in rows) and len(points) < early["EvaluationPeriods"]:
                    points.append(sum(row[2] for row in rows))
            return sum(point >= early["Threshold"] for point in points) >= early["DatapointsToAlarm"]

        def shrink(why):
            nonlocal desired, mending
            # 교체하는 동안에는 줄이지 않는다. 경보는 울린 채로 정책을 다시 부르므로 기다림이 끝난 뒤 다음 호출에서 줄인다.
            if desired == 2 or now < mending:
                return
            desired = 2
            mending = now + ended + own
            pending.clear()
            shrunk.append((now, why))
            # 새 호스트부터 끈다. 대상에서는 곧 빠지고 종료 절차 동안에는 신호를 계속 보낸다.
            for host in sorted(serving, key=lambda host: -host.index)[:len(serving) - 2]:
                host.left, host.stop = now, now + stop_lag

        for now in range(1, end + 1):
            rate = 0. if now <= offset else next(r for limit, r in ends if now <= limit)
            for at in [at for at in pending if at <= now]:
                pending.remove(at)
                hosts.append(Host(len(hosts), now, len(hosts) in voices))
            serving = [host for host in hosts if host.left is None]
            requests[(now - 1) // 60] += rate
            for host in serving:
                host.count += rate / len(serving)
            if lost is not None and now == offset + lost:
                # 장애로 죽은 호스트는 신호도 끊긴다. 그룹이 대수를 채우려고 새 호스트를 띄운다.
                serving[0].left = serving[0].stop = now
                serving = serving[1:]
                pending.append(now + 30 + boot)
                mending = now + 30 + boot + settle
            if now % 5 == 0:
                lines = [(host, host.pulse.tick(now)) for host in hosts if host.stop is None or now <= host.stop]
                if not (mute and mute[0] < now <= mute[1]):
                    stamps[now] = (sum(host.heard for host, _ in lines),
                                   sum(host.heard and '"Quiet":1' in line for host, line in lines),
                                   sum(host.pulse.recent[-1] for host, _ in lines if host.heard))
            if watch and surge and now % 10 == (phase if turn is None else turn) % 10:
                woke = (now if woke is None else woke) if surging() else None
                if woke is not None and (now - woke) % self.RECALL == 0:
                    grow()
            if watch and now % 10 == phase % 10:
                first = now // 10 * 10
                if any(sum(seen(first - 10 * back + step)[1] for step in (0, 5)) >= hush["Threshold"]
                       for back in range(hush["EvaluationPeriods"])):
                    rang = now if rang is None else rang
                    if (now - rang) % self.RECALL == 0:
                        shrink("quiet")
                else:
                    rang = None
            if now % 60 == phase:
                ready = [minute for minute in range(now // 60, -1, -1) if (minute + 1) * 60 + alb_lag <= now]
                points = []
                inside = [minute for minute in ready if reach is None or minute >= now // 60 - reach]
                for minute in inside[:out["EvaluationPeriods"]]:
                    rows = [seen(stamp) for stamp in range(minute * 60, minute * 60 + 60, 5)]
                    points.append(value(round(requests[minute]), sum(row[0] for row in rows) or None,
                                        sum(row[1] for row in rows) or None))
                if sum(point >= out["Threshold"] for point in points) >= need:
                    rings.append(now)
                    grow()
                if len(ready) >= 3:
                    recent = [round(requests[minute]) for minute in ready[:3]]
                    if elastic.demand_dropped(recent[1:], recent[0], None, len(serving), 2):
                        shrink("drop")
            sizes.append(len([host for host in hosts if host.left is None]))
        return dict(rings=rings, grew=grew, shrunk=shrunk, sizes=sizes, desired=desired, surge_end=ends[5][0],
                    stamps=stamps)

    def plain(self, offset, alb_lag, phase=0, **options):
        """호스트 신호가 없는 구성: 확대 경보가 요청 수만 보고 Surge와 Quiet 경보는 없다."""
        return self.play(offset, alb_lag, phase=phase, watch=False, value=lambda requests, beats, calm: requests, **options)

    def grown_once(self, run, plain):
        """대수를 한 번만 늘리고, 요청 수만 볼 때보다 늦지 않다. 늘린 시각을 돌려준다."""
        self.assertEqual((len(run["grew"]), len(plain["grew"])), (1, 1))
        self.assertLessEqual(run["grew"][0], plain["grew"][0])
        return run["grew"][0]

    def test_a_rush_grows_the_fleet_within_a_minute_and_before_the_next_step(self):
        """초당 100건을 넘기 시작하면(3단계) 신호가 30초 늦게 와도 1분 안에 늘린다. 요청 수만 보면 2분 넘게 걸린다.

        2회차 측정에서 새 호스트는 명령 215초 뒤에 답하기 시작했다. 그대로면 부하가 열 배가 되는 4단계 전에 8대가 된다.
        처음 띄운 세 대 가운데 두 대의 신호만 와도 같다. 한 대뿐이면 기준에 못 미쳐 요청 수로 늘린다.
        """
        start = sum(seconds for seconds, _ in self.LOAD[:3])
        for offset, phase, signal_lag, heard in ((o, p, lag, n) for o in self.OFFSETS for p in (0, 5, 45)
                                                 for lag in (5, 15, 30) for n in (1, 2, 8)):
            with self.subTest(offset=offset, phase=phase, lag=signal_lag, heard=heard):
                plain = self.plain(offset, 135, phase, boot=215)
                run = self.play(offset, 135, signal_lag, heard=heard, phase=phase, boot=215)
                begin = offset + start
                self.assertGreater(plain["grew"][0] - begin, 120)
                if heard == 1:
                    self.assertEqual(run["grew"], plain["grew"])
                    continue
                self.assertTrue(10 <= self.grown_once(run, plain) - begin <= 25 + signal_lag, run["grew"][0] - begin)
                self.assertEqual(set(run["sizes"][begin + 300:run["surge_end"]]), {8})
                self.assertEqual(set(plain["sizes"][begin + 300:begin + 330]), {3})

    def test_the_fleet_waits_until_the_load_passes_the_threshold(self):
        # 분당 6,000건이 기준이다. 못 미치면 아무리 길어도 세 대로 처리하고, 넘으면 신호와 요청 수 어느 쪽으로도 늘린다.
        for rate, expected in ((16.67, 0), (95., 0), (105., 1)):
            for options in ({}, dict(heard=0), dict(surge=False)):
                with self.subTest(rate=rate, options=options):
                    run = self.play(13, 60, load=((120, 1.67),) * 5 + ((600, rate),), **options)
                    self.assertEqual((len(run["grew"]), run["sizes"][-1]), (expected, 8 if expected else 3))

    def test_enough_signals_shrink_early_and_the_fleet_stays_small(self):
        for offset, alb_lag, phase in ((o, lag, p) for o in self.OFFSETS for lag in self.LAGS for p in (0, 45)):
            plain = self.plain(offset, alb_lag, phase)
            # 요청 수만 보던 때는 혼잡이 끝나고 2분 넘게 지나 요청 수 지표가 나온 뒤에야 줄인다.
            (cut, why), = plain["shrunk"]
            self.assertEqual(why, "drop")
            self.assertGreaterEqual(cut - plain["surge_end"], 120)
            for heard, newest, signal_lag in ((8, False, 5), (8, False, 30), (7, True, 5), (6, False, 30), (6, True, 5)):
                with self.subTest(offset=offset, alb_lag=alb_lag, phase=phase, heard=heard, newest=newest, lag=signal_lag):
                    run = self.play(offset, alb_lag, signal_lag, heard=heard, newest=newest, phase=phase)
                    self.assertEqual(run["sizes"][self.grown_once(run, plain) + 270], 8)
                    # 혼잡이 끝나고 30초 뒤부터 Quiet이다. 10초 구간에 두 줄이 다 들어오고 신호가 도착하면 줄인다.
                    (early, why), = run["shrunk"]
                    self.assertEqual(why, "quiet")
                    self.assertTrue(30 <= early - run["surge_end"] <= 55 + signal_lag, early - run["surge_end"])
                    # 요청 수 지표가 가장 빨리 나오는 경우(1분 뒤)에도 그보다 40초 넘게 먼저 줄인다.
                    self.assertLess(early, cut - 40)
                    # 다섯 대분 이상의 신호가 온 뒤로는 확대 경보가 울리지 않는다. 혼잡이 끝나기 전에 이미 쉬고 있다.
                    self.assertLess(max(run["rings"], default=0), run["surge_end"] - 30)
                    self.assertEqual((set(run["sizes"][early:]), run["desired"]), ({2}, 2))
                    # 남은 두 대는 한가한 구간의 몫이 한 대에 30초 25건이라 Quiet이 꺼진다. 경보가 스스로 풀린다.
                    late = {row[1] for stamp, row in run["stamps"].items() if stamp > early + 60}
                    self.assertEqual(late, {0})

    def test_missing_or_few_signals_shrink_exactly_when_the_request_count_does(self):
        for offset, alb_lag, phase in ((o, lag, p) for o in self.OFFSETS for lag in self.LAGS for p in (0, 45)):
            plain = self.plain(offset, alb_lag, phase)
            for heard, newest in ((0, False), (1, False), (2, False), (3, True), (4, False), (4, True), (5, False), (5, True)):
                with self.subTest(offset=offset, alb_lag=alb_lag, phase=phase, heard=heard, newest=newest):
                    run = self.play(offset, alb_lag, 5, heard=heard, newest=newest, phase=phase)
                    self.grown_once(run, plain)
                    self.assertEqual((run["shrunk"], run["sizes"][-1]), (plain["shrunk"], 2))
                    # 처음 띄운 세 대 가운데 두 대의 신호가 오면 먼저 늘린다. 아니면 요청 수만 볼 때와 모든 것이 같다.
                    first = {n for n in range(3) if n >= 8 - heard} if newest else set(range(min(heard, 3)))
                    if len(first) < 2:
                        self.assertEqual((run["grew"], run["sizes"]), (plain["grew"], plain["sizes"]))
                    else:
                        self.assertLess(run["grew"][0], plain["grew"][0])

    def test_late_signals_never_grow_the_fleet_again(self):
        # 신호가 요청 수보다도 늦게 도착하는 경우까지 본다. 줄이는 시각은 달라져도 다시 늘리지는 않는다.
        for offset, alb_lag in ((o, lag) for o in self.OFFSETS for lag in (60, 75, 135, 180)):
            plain = self.plain(offset, alb_lag)
            for heard, signal_lag in ((8, 60), (8, 90), (8, 120), (8, 180), (8, 240), (8, 300), (6, 90), (6, 180)):
                with self.subTest(offset=offset, alb_lag=alb_lag, heard=heard, lag=signal_lag):
                    run = self.play(offset, alb_lag, signal_lag, heard=heard)
                    self.grown_once(run, plain)
                    self.assertEqual((len(run["shrunk"]), run["desired"], run["sizes"][-1]), (1, 2, 2))
                    self.assertLessEqual(run["shrunk"][0][0], plain["shrunk"][0][0])
                    self.assertGreater(run["shrunk"][0][0], run["surge_end"])

    def test_losing_a_host_never_regrows_the_fleet_and_delays_the_shrink_only_while_it_is_replaced(self):
        # 2단계 시작 직후, 늘리는 중, 혼잡이 시작될 때, 혼잡 중, 혼잡이 끝나기 직전. 교체 뒤의 대기는 없을 때와 기본값일 때.
        for lost, settle in ((at, wait) for at in (430, 1000, 1260, 1700, 1840) for wait in (0, 300)):
            for offset, alb_lag in ((0, 60), (13, 135), (46, 180), (59, 75)):
                with self.subTest(lost=lost, settle=settle, offset=offset, alb_lag=alb_lag):
                    plain = self.plain(offset, alb_lag, lost=lost, settle=settle)
                    run = self.play(offset, alb_lag, 5, lost=lost, settle=settle)
                    self.grown_once(run, plain)
                    # 한 대를 잃어도 두 대는 남는다.
                    self.assertGreaterEqual(min(run["sizes"]), 2)
                    free, end = offset + lost + 300 + settle, len(run["sizes"])
                    if free > end:
                        # 교체와 대기가 재생이 끝난 뒤까지 이어지면 줄이지 못한다. 요청 수만 볼 때도 같다.
                        self.assertEqual((run["shrunk"], plain["shrunk"], run["sizes"][-1]), ([], [], 8))
                        continue
                    (cut, why), = run["shrunk"]
                    self.assertEqual(why, "quiet")
                    if free <= run["surge_end"] + 30:
                        self.assertTrue(30 <= cut - run["surge_end"] <= 60, cut - run["surge_end"])
                    else:
                        # 혼잡이 끝날 때 교체하는 중이었으면 기다림이 끝난 뒤 경보가 정책을 다시 부를 때(1분 안) 줄인다.
                        self.assertTrue(free <= cut < free + self.RECALL, cut - free)
                    # 요청 수만 볼 때는 기다리는 사이에 급감을 알아보는 2분이 지나가면 재생이 끝날 때까지 줄이지 못한다.
                    self.assertLessEqual(cut, min((at for at, _ in plain["shrunk"]), default=end))
                    self.assertEqual((set(run["sizes"][cut:]), run["desired"]), ({2}, 2))

    def test_signals_lost_at_the_end_of_the_rush_regrow_the_fleet(self):
        """혼잡이 끝날 무렵에 보낸 신호가 지표가 되지 못하고 그 뒤로는 정상인 경우.

        한 분에 20초분까지 빠져도 다섯 대분(60개)은 넘으므로 달라지는 것이 없다. 더 빠지면 그 분은 이미 늘린 뒤인지
        알 수 없어 확대 경보가 요청 수 그대로 울리고, Quiet 경보가 먼저 줄인 대수를 다시 8대로 명령한다. 줄이는 정책은
        단순 조정이라 진행 중인 활동(처음 줄인 종료, 다시 늘린 확대)이 끝나고 대기 시간이 지나야 경보에 다시 응한다.
        그 사이에 급감 경보(약 2분)가 끝나면 8대로 남는다. 그룹의 기본 대기 시간이 AWS 기본값 300초면 늘 그렇게 되므로
        제출 템플릿은 0으로 둔다. 그래도 활동이 끝나기까지 2분씩 걸리면 일부가, 종료가 4분 걸리면 대부분이 8대로 남는다.
        신호가 정상이면 종료가 4분 걸려도 한 번만 줄이고 2대로 끝난다.
        """
        self.assertEqual(elastic.GROUP_COOLDOWN, 0)
        regrown, late, stuck, longer = 0, 0, 0, [0, 0]
        for offset, alb_lag in ((o, lag) for o in self.OFFSETS for lag in self.LAGS):
            plain = self.plain(offset, alb_lag)
            end, before = plain["surge_end"], plain["shrunk"][0][0]
            whole = self.play(offset, alb_lag, ended=240)
            self.assertEqual((len(whole["grew"]), len(whole["shrunk"]), whole["desired"]), (1, 1, 2))
            for span, settle in ((s, w) for s in (10, 20, 40, 60, 120) for w in (0, 300)):
                with self.subTest(offset=offset, alb_lag=alb_lag, span=span, settle=settle):
                    run = self.play(offset, alb_lag, mute=(end - span, end), settle=settle)
                    self.assertLessEqual(run["grew"][0], plain["grew"][0])
                    self.assertEqual(run["shrunk"][0][1], "quiet")
                    if span <= 20:
                        self.assertEqual((len(run["grew"]), len(run["shrunk"]), run["desired"]), (1, 1, 2))
                        continue
                    self.assertEqual(len(run["grew"]), 2)
                    regrown += 1
                    if settle:
                        self.assertEqual((len(run["shrunk"]), run["desired"]), (1, 8))
                        continue
                    # 활동이 1분 안에 끝나면 다시 줄인다. 다시 늘린 호스트는 준비되기 전에 꺼져 요청을 받는 대수는 계속 2대다.
                    self.assertEqual((set(run["sizes"][run["shrunk"][0][0]:]), run["desired"]), ({2}, 2))
                    self.assertLessEqual(run["shrunk"][-1][0], before + 60)
                    late += run["shrunk"][-1][0] > before
                    slow = self.play(offset, alb_lag, mute=(end - span, end), launch=120, ended=120)
                    stuck += slow["desired"] == 8
                    for n, ended in enumerate((180, 240)):
                        longer[n] += self.play(offset, alb_lag, mute=(end - span, end), ended=ended)["desired"] == 8
        # 40초분 이상 빠지면 어느 경우든 다시 늘린다. 이 시험이 그 약점을 실제로 밟고 있는지 본다.
        self.assertEqual(regrown, 15 * 3 * 2)
        # 대기 시간이 0일 때: 요청 수만 볼 때보다 늦게(1분 안) 다시 줄인 수, 활동이 2분씩 걸릴 때 끝까지 8대로 남은 수,
        # 종료만 3분·4분 걸릴 때 8대로 남은 수.
        self.assertEqual((late, stuck, longer), (12, 12, [15, 39]))

    def test_a_pause_of_up_to_30_seconds_in_the_rush_keeps_the_fleet_and_a_longer_one_does_not(self):
        """혼잡하다가 요청이 잠깐 끊기고 다시 혼잡해지는 경우. 호스트는 30초를 꽉 채워 한가해야 Quiet을 보낸다.

        30초까지는 줄이지 않는다. 45초 넘게 끊기면 줄이고, 돌아온 혼잡을 2대로 맞는다. 요청 수만 볼 때는 60초부터
        같은 일이 생긴다. 줄이는 것을 서두른 대가다.
        """
        def again(pause, rate):
            return self.LOAD[:6] + ((pause, rate), (300, 6000.)) + self.LOAD[6:]

        for offset, alb_lag, phase in ((o, lag, p) for o in self.OFFSETS for lag in (60, 135) for p in (0, 5)):
            for pause, rate in ((p, r) for p in (10, 20, 30) for r in (0., 1.67)):
                with self.subTest(offset=offset, alb_lag=alb_lag, phase=phase, pause=pause, rate=rate):
                    run = self.play(offset, alb_lag, phase=phase, load=again(pause, rate))
                    back = run["surge_end"] + pause
                    self.assertEqual((len(run["grew"]), set(run["sizes"][back:back + 300])), (1, {8}))
                    (cut, why), = run["shrunk"]
                    self.assertTrue(30 <= cut - (back + 300) <= 60, cut - back - 300)
            with self.subTest(offset=offset, alb_lag=alb_lag, phase=phase, pause=45):
                run = self.play(offset, alb_lag, phase=phase, load=again(45, 1.67))
                back = run["surge_end"] + 45
                self.assertEqual(run["shrunk"][0][1], "quiet")
                self.assertLess(run["shrunk"][0][0], back + 30)
                self.assertLess(min(run["sizes"][back + 30:back + 240]), 8)
        # 요청 수만 볼 때도 끊김이 길면 줄인다. 분 경계와 요청 수 지표의 지연에 따라 60초부터다.
        plain = self.plain(0, 60, load=again(60, 1.67))
        self.assertLess(plain["shrunk"][0][0], plain["surge_end"] + 60 + 300)

    def test_bursts_after_the_shrink_grow_the_fleet_again(self):
        """2대로 줄인 뒤 매분 20초씩 몰리고 40초 쉬는 부하. 남은 호스트는 쉬는 동안 30초 한가해 Quiet을 보낸다.

        확대 경보는 그 신호로 쉬지 않는다. 「Quiet이 하나라도 있는 분」까지 쉬게 했던 처음 수식은, 몰림이 분 경계에서
        시작해 쉬는 40초가 같은 분에 들면 끝까지 2대였다.
        """
        load = self.LOAD[:6] + ((180, 1.67),) + ((20, 1000.), (40, 0.)) * 12
        first = lambda requests, beats, calm: 0 if (beats or 0) >= 60 or (calm or 0) > 0 else requests
        for offset, alb_lag in ((0, 60), (13, 135), (46, 180)):
            with self.subTest(offset=offset, alb_lag=alb_lag):
                plain, run = self.plain(offset, alb_lag, load=load), self.play(offset, alb_lag, load=load)
                late = self.play(offset, alb_lag, load=load, surge=False)
                self.assertEqual({r["shrunk"][0][1] for r in (run, late)}, {"quiet"})
                self.assertEqual({r["sizes"][-1] for r in (plain, run, late)}, {8})
                # Surge 경보가 없으면 다시 늘리는 시각도 요청 수만 볼 때와 같다.
                self.assertEqual((len(late["grew"]), late["grew"]), (2, plain["grew"]))
                # 있으면 첫 몰림에서 바로 늘린다. 요청 수 지표가 2분 넘게 늦으면 급감 경보가 앞 혼잡의 끝을 그제야 보고 한 번
                # 되돌리지만, 다음 몰림에서 다시 늘려 8대가 되는 때는 그래도 더 빠르다.
                self.assertLess(run["grew"][1] - run["surge_end"] - 180, 30)
                self.assertEqual([why for _, why in run["shrunk"][1:]], ["drop"] * (len(run["grew"]) - 2))
                again = [r["sizes"].index(8, r["shrunk"][0][0]) for r in (run, late)]
                self.assertLess(again[0], again[1])
        old = self.play(0, 60, load=load, value=first, surge=False)
        self.assertEqual((len(old["grew"]), old["sizes"][-1]), (1, 2))

    def test_the_minute_of_the_shrink_still_carries_five_hosts_of_signals(self):
        """Quiet 경보가 줄이는 분에도 신호는 다섯 대분을 넘어 확대 경보가 쉰다. 줄이는 기준이 여섯 대이기 때문이다.

        끈 호스트가 신호를 곧바로 멈추고 신호가 여섯 대에서만 오는 경우까지, 혼잡이 끝나는 시각을 2초씩 바꿔 본다.
        """
        for offset, alb_lag in ((o, lag) for o in range(0, 60, 2) for lag in (60, 135)):
            plain = self.plain(offset, alb_lag, stop_lag=0)
            for heard, newest in ((8, False), (6, False), (6, True)):
                with self.subTest(offset=offset, alb_lag=alb_lag, heard=heard, newest=newest):
                    run = self.play(offset, alb_lag, heard=heard, newest=newest, stop_lag=0)
                    self.grown_once(run, plain)
                    self.assertEqual((len(run["shrunk"]), run["desired"]), (1, 2))

    def test_a_short_evaluation_range_changes_the_alarm_exactly_as_it_did_before(self):
        """경보가 한 번에 돌아보는 범위의 크기는 AWS 문서에 없다. 다른 시험은 값이 있는 가장 최근 분을 언제나 본다고 둔다.

        범위가 좁아 요청 수 지표가 그 밖에서 도착하면 요청 수만 보는 경보도 울리지 못한다. 범위가 어떻든 확대 경보가
        늘리는 시각은 요청 수만 볼 때와 같아야 하고, 줄인 뒤에 다시 늘리면 안 된다. Surge 경보가 있으면 언제나 늘어난다.
        """
        grown = 0
        for reach, offset, alb_lag in ((r, o, lag) for r in (3, 5, 10) for o in self.OFFSETS for lag in self.LAGS):
            with self.subTest(reach=reach, offset=offset, alb_lag=alb_lag):
                both = self.play(offset, alb_lag, reach=reach)
                self.assertEqual((len(both["grew"]), both["shrunk"][0][1], both["sizes"][-1]), (1, "quiet", 2))
                plain = self.plain(offset, alb_lag, reach=reach)
                run = self.play(offset, alb_lag, reach=reach, surge=False)
                self.assertEqual(run["grew"], plain["grew"])
                self.assertLessEqual(len(run["grew"]), 1)
                if run["grew"]:
                    # 지표가 범위 안에서 도착하면 범위를 두지 않은 재생과 같다.
                    whole = self.play(offset, alb_lag, surge=False)
                    self.assertEqual((run["grew"], run["shrunk"], run["sizes"]), (whole["grew"], whole["shrunk"], whole["sizes"]))
                    grown += 1
                else:
                    # 3분만 돌아보는데 지표가 2분 넘게 늦으면 요청 수를 보는 경보는 어느 쪽도 울리지 않는다.
                    self.assertEqual((reach, alb_lag > 60, set(run["sizes"]) <= {2, 3}), (3, True, True))
        self.assertEqual(grown, 35)

    def test_the_surge_alarm_is_quiet_before_the_fleet_shrinks(self):
        """Surge 경보는 혼잡 내내 울려 있어 매분 8대를 다시 명령한다. Quiet 경보가 줄일 때는 이미 풀려 있어야 한다.

        혼잡이 끝나는 때와 두 경보가 판정하는 때를 따로 바꿔 본다. 최근 세 구간까지는 되돌리지 않고, 여섯 구간을 보면 되돌린다.
        """
        def regrown(periods, options):
            alarm = dict(elastic.surge_alarm(), EvaluationPeriods=periods)
            with patch.object(elastic, "surge_alarm", return_value=alarm):
                return sum(len(self.play(0, 60, **option)["grew"]) > 1 for option in options)

        # 3단계부터 재생한다. 급감 경보는 지난 두 분만 보므로 결과가 같다.
        load = lambda extra: ((60, 1.67), (300, 166.67), (300, 1666.67), (240 + extra, 6000.), (0, 1.), (0, 1.), (200, 1.67))
        options = [dict(signal_lag=lag, phase=phase, turn=turn, load=load(extra))
                   for extra in range(60) for lag in (4, 12) for phase, turn in ((0, 0), (0, 6), (3, 8), (9, 1))]
        self.assertEqual(regrown(elastic.SURGE_PERIODS, options), 0)
        self.assertGreater(regrown(6, options), 40)

    def test_wider_or_looser_alarms_would_undo_the_shrink(self):
        """이 재생이 잡아야 하는 세 가지. 고치기 전의 설정으로 돌리면 줄인 대수가 다시 늘어난다."""
        offset, alb_lag = 13, 135
        # 요청 수만 보는 확대 경보를 그대로 두고 Quiet 경보만 더하면, 줄인 직후에도 울려 있어 8대를 다시 명령한다.
        run = self.play(offset, alb_lag, value=lambda requests, beats, calm: requests)
        self.assertGreater(len(run["grew"]), 1)
        # 확대 경보가 최근 다섯 분 중 한 분으로 판정하면, 신호가 없을 때 수요 급감 경보가 줄인 대수를 되돌린다.
        wide = dict(elastic.scale_out_alarm(), EvaluationPeriods=5, DatapointsToAlarm=1)
        with patch.object(elastic, "scale_out_alarm", return_value=wide):
            run = self.play(offset, alb_lag, heard=0)
        self.assertEqual(run["shrunk"][0][1], "drop")
        self.assertGreater(len(run["grew"]), 1)
        # Quiet 경보가 세 대로 울리면, 신호가 서너 대에서만 올 때 확대 경보는 쉬지 않고 있어 곧 되돌린다.
        loose = dict(elastic.quiet_alarm(), Threshold=6)
        for heard in (3, 4):
            with patch.object(elastic, "quiet_alarm", return_value=loose):
                run = self.play(offset, alb_lag, heard=heard)
            self.assertEqual(run["shrunk"][0][1], "quiet")
            self.assertGreater(len(run["grew"]), 1)

    def test_hosts_that_send_no_signal_leave_the_alarm_as_it_was(self):
        self.assertEqual([elastic.surge(n) for n in (0, 5_999, 6_000, 100_000)], [0, 5_999, 6_000, 100_000])
        # 3대로 시작한 동안(1분에 36개)은 요청 수 그대로이고, 다섯 대분부터 쉰다.
        self.assertEqual([elastic.surge(1000, beats) for beats in (36, 48, 59, 60, 96)], [1000, 1000, 1000, 0, 0])
        # 2대로 줄인 뒤(24개)에는 요청 수 그대로다. 다시 몰리면 다시 늘려야 한다.
        self.assertEqual(elastic.surge(1000, 24), 1000)

    def test_signal_and_alarms_use_the_same_names_and_counts(self):
        pulse = service.Pulse
        self.assertEqual((pulse.TICK, pulse.VARIABLE), (elastic.SIGNAL_SECONDS, elastic.SIGNAL_VARIABLE))
        # 기존 축소 기준(분당 200건)을 최대 8대로 나눈 30초 몫이다.
        self.assertEqual(pulse.LOW, elastic.SCALE_IN * pulse.LOW_TICKS * pulse.TICK // 60 // 8)
        row = json.loads(pulse(elastic.SIGNAL_NAMESPACE.replace("${RunId}", "7"), lambda: 0).tick(5))
        directive, = row["_aws"]["CloudWatchMetrics"]
        alarm, surge = elastic.quiet_alarm(), elastic.surge_alarm()
        self.assertEqual(directive["Namespace"], "exam-r7-inference")
        self.assertEqual([m["Name"] for m in directive["Metrics"]], [alarm["MetricName"], surge["MetricName"]])
        for metric in (alarm, surge, elastic.signal_metric()):
            self.assertEqual([{"Name": key, "Value": row[key]} for key, in directive["Dimensions"]], metric["Dimensions"])
        # 10초 주기의 경보는 1초 해상도 지표에만 쓸 수 있다.
        self.assertEqual({m["StorageResolution"] for m in directive["Metrics"]}, {1})
        # 두 확대 경보의 기준은 같은 속도다. 혼잡으로 보는 한 대의 기준(초당 HOT건)과도 같다.
        self.assertEqual(surge["Threshold"] * 60 // surge["Period"], elastic.SCALE_OUT)
        self.assertEqual(elastic.SCALE_OUT, pulse.HOT * 60)
        self.assertEqual(surge["AlarmActions"], elastic.scale_out_alarm()["AlarmActions"])
        # Quiet이 1이 되려면 이만큼 한가해야 한다. Surge 경보가 돌아보는 범위가 더 길면 줄인 대수를 되돌린다.
        self.assertLessEqual(surge["Period"] * surge["EvaluationPeriods"], pulse.LOW_TICKS * pulse.TICK)
        per_host = alarm["Period"] // pulse.TICK
        self.assertEqual(alarm["Threshold"], elastic.QUIET_HOSTS * per_host)
        self.assertLess(2 * per_host, alarm["Threshold"])
        grown = elastic.GROWN_HOSTS * 60 // pulse.TICK
        self.assertEqual(elastic.rested_expression(), f"IF(((requests * 0) + beats) >= {grown}, 1, 0)")
        self.assertEqual([elastic.surge(1000, grown - 1), elastic.surge(1000, grown)], [1000, 0])
        self.assertLess(elastic.START * 60 // pulse.TICK, grown)
        # 줄일 만큼 신호가 왔다면 확대 경보는 이미 쉬고 있어야 한다. 최대 대수로는 줄일 수 있어야 한다.
        self.assertLess(elastic.GROWN_HOSTS, elastic.QUIET_HOSTS)
        self.assertLessEqual(elastic.QUIET_HOSTS, 8)
        # 가장 최근 값 하나로 판정한다.
        out = elastic.scale_out_alarm()
        self.assertEqual((out["EvaluationPeriods"], out.get("DatapointsToAlarm", 1)), (1, 1))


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


class Fake:
    """fused_engine.Engine의 흉내. 검출 입력을 쥐고 있는 동안에만 이어 올릴 수 있고, 잘라내기는 OpenCV로 한다."""

    def __init__(self):
        self.failed, self.calls, self.held = False, [], 0

    @contextmanager
    def detected(self, hosts, hurried=False):
        self.held += 1
        try:
            yield self.detect(hosts, hurried and len(hosts) == 1), hosts
        finally:
            self.held -= 1

    def follow(self, lane, cuts, judged):
        assert self.held == 1, "검출 입력을 돌려준 뒤에는 잘라낼 수 없다."
        crops = []
        for at, source, width, height, matrix in cuts:
            image = (lane[at] if source is None else source).numpy()[:height, :width]
            crops.append(cv2.warpAffine(image, matrix, (288, 384), flags=cv2.INTER_LINEAR)[..., ::-1])
        # 결과는 settle에서야 준다. 그 사이에 다른 배치를 올려도 섞이면 안 된다.
        return self.joints(crops, judged)

    def settle(self, ticket):
        return ticket


class Engine(Fake):
    """정해 둔 상자와 관절 칸을 돌려준다. 어느 계산이 불렸는지 남긴다."""

    def __init__(self):
        super().__init__()
        self.row = np.float32([3000, 200, 1, 2., -3., 40, 41, 42, 43])
        self.exact_row = np.float32([3000, 200, 1, 2.001, -3., 50, 51, 52, 53])
        self.unstable = set()
        self.dense = None

    def cells(self, hosts, base):
        return np.full((len(hosts), 133, 3), base, np.float32)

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
        self.assertEqual(self.engine.calls, [("detect", 3), ("joints", 3, False)])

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
        self.assertEqual(self.engine.calls, [("detect", 3), ("joints", 3, False)])

    def test_rush_answers_without_checking_the_joints(self):
        self.engine.unstable = {0, 1, 2}
        answers = self.ask("rush")
        self.assertEqual(self.engine.calls, [("detect", 3), ("joints", 3, False)])
        self.assertEqual(answers, [self.expected(s, self.engine.row, 100.) for s in self.shots])
        self.assertEqual(self.model.report(), dict(rush=3))

    def test_rush_takes_the_best_candidate_however_close_or_many_the_others_are(self):
        """후보가 300개를 넘거나 1·2위가 같은 점수면 보통일 때는 다시 계산하지만, 혼잡할 때는 최고점 상자로 바로 답한다."""
        for count, other in ((400, -3.), (2, 2.), (400, 2.)):
            with self.subTest(count=count, other=other):
                self.engine.row[2:5] = count, 2., other
                self.engine.calls.clear()
                self.engine.order = list(range(8))
                answers = self.ask("rush", self.shots[:1])
                self.assertEqual(self.engine.calls, [("hurried", 1), ("joints", 1, False)])
                self.engine.calls.clear()
                self.ask("steady", self.shots[:1])
                self.assertEqual(self.engine.calls, [("detect", 1), ("exact_detect",), ("exact_joints",)])
                self.engine.row[2:5] = 1, 2., -3.
                self.assertEqual(answers, [self.expected(self.shots[0], self.engine.row, 100.)])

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
        """검출 입력에서 바로 자르는 사진, 작아서 원본을 따로 올리는 사진, 커서 CPU에서 자르는 사진이 모두 기준과 같다."""
        for height, width in ((480, 640), (375, 500), (900, 1200)):
            with self.subTest(height=height, width=width):
                shot, seen = service.Shot(picture(9, height, width), pinned=False), []
                box = service.person_box(self.engine.row, shot, CFG)
                with patch.object(self.engine, "joints", side_effect=lambda crops, judged: seen.extend(crops)):
                    self.model.pace.mode = "rush"
                    batch = self.model.detect_people([shot])
                want, center, scale = pose_input(shot.image, box)
                np.testing.assert_array_equal(seen[0], want)
                np.testing.assert_array_equal(np.stack(batch.frames[0]), np.stack((center, scale)))
                # FP32로 다시 계산할 때도 같은 입력을 쓴다.
                with patch.object(self.engine, "exact_joints", side_effect=lambda host: seen.append(host.numpy().copy())
                                  or np.full((133, 3), 200., np.float32)):
                    self.model.exact(shot)
                exact = service.person_box(self.engine.exact_row, shot, CFG)
                np.testing.assert_array_equal(seen[1], pose_input(shot.image, exact)[0])

    def test_warmup_runs_every_path_and_leaves_no_counts(self):
        self.engine.order = [0] * 40
        batches = self.model.warmup()
        self.assertEqual([len(b) for b in batches], [1] * 4 + [n for n in (1, 2, 3, 4) for _ in range(2)])
        self.assertEqual(self.engine.calls[:8], [("hurried", 1), ("joints", 1, False)] * 4)
        self.assertEqual(self.engine.calls[8:], [c for n in (1, 2, 3, 4) for c in [("detect", n), ("joints", n, True)] * 2])
        self.engine.calls.clear()
        self.model.pose_warmup(batches)
        self.assertEqual(self.engine.calls, [("exact_detect",), ("exact_joints",)])
        self.assertEqual((self.model.report(), self.engine.held), ({}, 0))

    def test_detection_input_is_returned_even_when_the_follow_up_fails(self):
        """돌려주지 않으면 그 자리를 기다리는 다음 검출이 영영 시작하지 못한다."""
        self.model.pace.mode = "rush"
        with patch.object(self.engine, "follow", side_effect=RuntimeError("GPU 오류")), self.assertRaises(RuntimeError):
            self.model.detect_people(self.shots[:1])
        self.assertEqual(self.engine.held, 0)
        self.assertEqual(self.ask("rush"), [self.expected(s, self.engine.row, 100.) for s in self.shots])

    def test_engine_failure_is_reported_to_the_server(self):
        self.assertFalse(self.model.broken())
        self.engine.failed = True
        self.assertTrue(self.model.broken())



class Numbered(Fake):
    """사진마다 크기, 사람 상자, 관절 칸이 다르다. 사진은 한 가지 색이고 그 값이 번호라서, 가짜 실행기는 받은 화소에서
    번호를 읽는다. 답이 다른 사진 것과 바뀌거나 자른 자리가 어긋나면 드러난다."""
    SIZES = (480, 640), (640, 480), (375, 500), (500, 400), (427, 640), (900, 1200)
    # 보통일 때 다시 계산할 사진: 관절 답이 흔들리는 것, 관절 값을 쓸 수 없는 것, 요약으로 상자를 정할 수 없는 것
    SHAKY, BROKEN, UNCLEAR = {1, 6}, {3, 9}, {4}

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
