"""분산 전환의 원본 시각과 일반 부하 호환을 검증한다. --full은 루프백에서 30초 발송한다."""
import asyncio
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import time
import unittest
from unittest.mock import Mock, patch

sys.path.append(str(Path(__file__).resolve().parents[1] / "inference"))
import l4_focus as focus
import l4_http as http
import l4_plan as plan
import l4_reserve as reserve
import l4_reserve_report as reserve_report
from server import Batcher, Job
from test_dual_engine import Image, Model as EngineModel


POLICY = dict(batch=4, queue=2, overload_wait_ms=0, prefetch=False, two_stage=True, admission_ms=0)
TASK = dict(kind="transition", name="mock", batch=4, offset=plan.offsets()["transition"],
            policy=POLICY, arrival_seed=947)
BLOBS = [b"\xff\xd8" + i.to_bytes(2, "big") for i in range(plan.COUNT)]


def decode(raw):
    return int.from_bytes(raw[-2:], "big")


class Model:
    track_backlog = True

    def reset_counters(self):
        self.backlogs, self.sizes = [], []

    def detect_people(self, images, *, backlog=None):
        self.backlogs.append(backlog)
        return images

    def estimate_poses(self, rows):
        self.sizes.append(len(rows))
        return [([[n, 0]] * 133, [[0, 0, n]] * 133) for n in rows]

    def execution(self, sizes):
        if Counter(sizes) != Counter(self.sizes) or len(sizes) != len(self.backlogs):
            raise ValueError("검출·관절 모의 실행 횟수가 다릅니다.")
        return dict(backlogs=self.backlogs)


def measure_30_seconds():
    """GPU 자리에 모형을 연결하고 실제 발송 루프, 서버, 상태 검증기를 통과한다."""
    model, cuda = Model(), Mock()
    model.reset_counters()
    cuda.max_memory_allocated.return_value = 1024**2
    started = time.monotonic()
    data, observed = focus.measure(model, {}, {}, decode, BLOBS, TASK, cuda, started + 45, trace_batches=True)
    data = json.loads(json.dumps(data, allow_nan=False))
    http.check_arrivals(TASK, data)
    backlogs = observed["execution"]["backlogs"]
    if not backlogs or any(type(x) is not int or x < 0 for x in backlogs):
        raise ValueError("실제 추론 스레드에 대기 건수가 전달되지 않았습니다.")
    for index, status, _, xy, xyz in data["records"]:
        if status != 200 or xy != [[index, 0]] * 133 or xyz != [[0, 0, index]] * 133:
            raise ValueError("모의 원본의 사진 순번 또는 좌표가 다릅니다.")
    return dict(planned=data["planned"], sent=data["sent"], status_codes=data["status_codes"],
                elapsed_s=data["elapsed_s"], max_send_lag_ms=data["max_send_lag_ms"],
                windows=dict(Counter(t // 10_000_000 for t in data["target_us"])),
                batches=data["batches"], observed_backlogs=len(backlogs))


def sample():
    targets = http.transition_targets_us()
    sent = [t + 250 for t in targets]
    rows = [[(TASK["offset"] + i) % plan.COUNT, 503 if i % 3 == 0 else 200, 1., None, None]
            for i in range(len(sent))]
    return dict(arrival_seed=947, target_us=targets, sent_us=sent, finished_us=[s + 1000 for s in sent],
                records=rows, sent=660, planned=660, schedule_ok=True, expired=False,
                max_send_lag_ms=.250, elapsed_s=30.)


class ArrivalTests(unittest.TestCase):
    def test_independent_seeded_windows(self):
        original = random.getstate()
        events = http.transition_targets_us()
        self.assertEqual(random.getstate(), original)
        self.assertEqual(events, http.transition_targets_us(947))
        self.assertEqual(events, sorted(events))
        self.assertEqual(Counter(t // 10_000_000 for t in events), {0: 210, 1: 240, 2: 210})
        self.assertEqual(events[:4], [41980, 70577, 102296, 115631])
        self.assertEqual(events[209:212], [9902323, 10025351, 10123842])
        self.assertEqual(events[449:452], [19983302, 20017873, 20034835])
        self.assertEqual(events[-4:], [29849536, 29888800, 29915938, 29961739])
        self.assertEqual(min(b - a for a, b in zip(events, events[1:])), 1)
        regular = list(http._targets(plan.TRANSITION))
        self.assertEqual([regular[i] for i in (0, 210, 450)], [0, 10, 20])
        for seed in (True, None, 947., 948, "947"):
            with self.assertRaises(ValueError):
                http.transition_targets_us(seed)

    def test_rounding_and_reordered_completion(self):
        data = sample()
        data["finished_us"][0] += 50_000
        data["records"][0][2] += 50
        # 완료 시각이 역전돼도 발송 순서대로 행을 보존한다.
        self.assertGreater(data["finished_us"][0], data["finished_us"][1])
        data["finished_us"][1] -= 1
        data["finished_us"][2] += 1
        data["max_send_lag_ms"] = .251
        http.check_arrivals(TASK, data)
        http.check_arrivals(TASK, dict(data, arrival_us=data["finished_us"]))
        http.check_arrivals(dict(kind="http"), dict(arrival_us=[1]))

    def test_invalid_schema_and_time_limits(self):
        data = sample()
        for key in ("target_us", "sent_us", "finished_us", "arrival_seed", "records", "max_send_lag_ms"):
            with self.subTest(missing=key), self.assertRaises(ValueError):
                http.check_arrivals(TASK, {k: v for k, v in data.items() if k != key})
        for change in (dict(planned=660.), dict(sent=659), dict(schedule_ok=1), dict(expired=True),
                       dict(arrival_seed=947.), dict(arrival_seed=948), dict(max_send_lag_ms=.252),
                       dict(elapsed_s=29.99), dict(elapsed_s=float("nan")), dict(max_send_lag_ms=1000.001),
                       dict(arrival_us=data["target_us"]), dict(target_us=data["target_us"][:-1])):
            with self.subTest(changed=tuple(change)), self.assertRaises(ValueError):
                http.check_arrivals(TASK, dict(data, **change))
        for task in (dict(kind="transition"), dict(TASK, kind="http"), dict(TASK, arrival_seed=False),
                     dict(TASK, offset=None), None):
            with self.assertRaises(ValueError):
                http.check_arrivals(task, data)

    def test_original_request_timestamps(self):
        data = sample()
        for key, value in (("target_us", data["target_us"][0] + 1),
                           ("sent_us", data["target_us"][0] - 1),
                           ("finished_us", data["finished_us"][0] + 2),
                           ("finished_us", 30_000_001), ("sent_us", 0.0), ("finished_us", True)):
            changed = deepcopy(data)
            changed[key][0] = value
            with self.subTest(changed=key), self.assertRaises(ValueError):
                http.check_arrivals(TASK, changed)
        for field, value in ((0, 0), (1, True), (1, 600), (2, 1.002), (2, 1.0001), (2, float("inf"))):
            changed = deepcopy(data)
            changed["records"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                http.check_arrivals(TASK, changed)
        # 시각이 아주 가까운 두 건의 순서를 바꾸되 응답 지연은 보존한다.
        pos = next(i for i, s in enumerate(data["sent_us"]) if data["sent_us"][i + 1] - s == 1)
        for key in ("sent_us", "finished_us"):
            data[key][pos] += 2
        data["max_send_lag_ms"] = .252
        with self.assertRaises(ValueError):
            http.check_arrivals(TASK, data)

    def test_send_and_response_boundaries(self):
        data = sample()
        data["elapsed_s"] = 31.
        data["max_send_lag_ms"] = 1000.
        data["sent_us"][-1] = data["target_us"][-1] + 1_000_000
        data["finished_us"][-1] = data["sent_us"][-1] + 1000
        http.check_arrivals(TASK, data)
        data["sent_us"][-1] += 1
        data["finished_us"][-1] += 1
        with self.assertRaises(ValueError):
            http.check_arrivals(TASK, data)
        data = sample()
        data["finished_us"][1] += 10_000_000
        data["records"][1][2] += 10000.
        with self.assertRaises(ValueError):
            http.check_arrivals(TASK, data)
        data["records"][1][1] = 0
        http.check_arrivals(TASK, data)

    def test_mock_unchanged_and_record_validation(self):
        model = Model()
        model.reset_counters()
        model.track_backlog = False
        with patch.object(http, "run_stage", wraps=http.run_stage) as stage:
            result = focus.measure(model, {}, {}, decode, BLOBS, TASK, None, time.monotonic() + 4)
        self.assertEqual(result, (dict(checked=3), {}))
        self.assertNotIn("arrival_seed", stage.call_args.kwargs)
        suite = Mock()
        suite.configurations.return_value = {"mock": {}}
        state = dict(mode="L4")
        record = dict(task=TASK, config={}, key="transition", state=state, runtime=dict(device="NVIDIA L4"),
                      data=sample())
        focus.validate_record(record, "transition", TASK, state, suite)
        record["data"]["target_us"][1] += 1
        with self.assertRaises(ValueError):
            focus.validate_record(record, "transition", TASK, state, suite)

    def test_only_transition_may_request_new_plan(self):
        for task in (dict(TASK, kind="http"), dict(TASK, kind="validation"), dict(TASK, arrival_seed=None),
                     dict(TASK, arrival_seed=948), dict(TASK, policy=dict(POLICY, arrival_seed=947))):
            with self.assertRaises(ValueError):
                focus.measure(Model(), {}, {}, decode, BLOBS, task, Mock(), time.monotonic() + 2)


class BacklogTests(unittest.IsolatedAsyncioTestCase):
    async def _burst(self, count, strategy, *, tracked=True):
        model = reserve.runtime.Engine(EngineModel("normal"), EngineModel("busy"))
        model.configure(strategy, 8, trace=True)
        batcher = Batcher(model.estimate_poses, detect=model.detect_people, batch_size=4,
                          pending_batches=2, track_backlog=tracked)
        life = batcher.lifespan(None)
        try:
            await anext(life)
            now = time.monotonic()
            replies = []
            # 이벤트 루프에 제어를 넘기기 전에 모두 준비해 두면 두 번째 collect가 바로 실행된다.
            for i in range(count):
                model.on_arrival(0.)
                reply = asyncio.get_running_loop().create_future()
                replies.append(reply)
                batcher.enqueue(Job(Image(i), now, now + 3, reply))
            results = await asyncio.wait_for(asyncio.gather(*replies), 2)
        finally:
            await life.aclose()
        self.assertEqual([idx for _, idx in results], list(range(count)))
        proof = model.execution([4, count - 4])
        self.assertEqual((proof["routes"]["entered"], proof["routes"]["final"]), (0, "normal"))
        return [mode for mode, _ in results], model.routes, proof

    async def test_burst_snapshot_before_next_collect_and_replay(self):
        for strategy, minimum in (("guard", None), ("reserve", 2), ("tight", 3)):
            for count in (6, 7, 8):
                with self.subTest(strategy=strategy, count=count):
                    response, routes, proof = await self._burst(count, strategy)
                    pending = count - 4
                    fast = minimum is not None and pending >= minimum
                    first = "busy" if fast else "normal"
                    self.assertEqual(response, [first]*4 + ["normal"]*pending)
                    self.assertEqual(routes.choices, [[count, 4, pending, first], [count, pending, 0, "normal"]])
                    self.assertEqual(proof["demand"]["rescued"], int(fast))
                    task = reserve.tasks()[f"http-reserve-fast-{strategy}-normal"]
                    data = dict(planned=count, arrivals=routes.times, decisions=routes.choices, elapsed_s=1.)
                    # 요약과 출력 배치가 도착·대기 수 선택 기록에서 그대로 복원되어야 한다.
                    reserve_report.replay(task, data, proof)
                    damaged = deepcopy(data)
                    damaged["decisions"][0][2] = 0
                    with self.assertRaises(ValueError):
                        reserve_report.replay(task, damaged, proof)

    async def test_untracked_batches_do_not_collect_or_forward_backlog(self):
        with patch.object(Batcher, "_with_backlog", side_effect=AssertionError("대기 수 관측이 꺼져 있습니다.")) as submit:
            output, routes, proof = await self._burst(8, "reserve", tracked=False)
            submit.assert_not_called()
        self.assertEqual(output, ["normal"] * 8)
        self.assertEqual(routes.choices, [[8, 4, None, "normal"], [8, 4, None, "normal"]])
        self.assertEqual(proof["demand"]["by_backlog"], [0] * 13)


class StageTests(unittest.IsolatedAsyncioTestCase):
    async def test_old_server_and_backlog_opt_in(self):
        for flag in (False, 1, True):
            model = Model()
            model.reset_counters()
            model.track_backlog = flag
            with patch.object(http, "create_app", wraps=http.create_app) as create:
                data = await http.run_stage(model, decode, BLOBS, **POLICY, rps=100, seconds=.02,
                                            deadline=time.monotonic() + 4)
            self.assertEqual(data["status_codes"], {200: 2})
            self.assertFalse({"arrival_seed", "target_us", "sent_us", "finished_us"}.intersection(data))
            if flag is True:
                self.assertIs(create.call_args.kwargs["track_backlog"], True)
                self.assertTrue(all(type(x) is int for x in model.backlogs))
            else:
                self.assertNotIn("track_backlog", create.call_args.kwargs)
                self.assertTrue(all(x is None for x in model.backlogs))

    async def test_mismatched_schedule_and_incomplete_run(self):
        options = dict(POLICY, rps=1, seconds=1, deadline=time.monotonic() - 1, arrival_seed=947)
        with self.assertRaises(ValueError):
            await http.run_stage(Model(), decode, BLOBS, **options)
        data = await http.run_stage(Model(), decode, BLOBS, **options, rate_schedule=plan.TRANSITION)
        self.assertEqual((data["sent"], data["planned"]), (0, 660))
        self.assertFalse(data["schedule_ok"])
        self.assertFalse({"arrival_seed", "target_us", "sent_us", "finished_us"}.intersection(data))
        with self.assertRaises(ValueError):
            http.check_arrivals(TASK, data)


if __name__ == "__main__":
    if sys.argv[1:] == ["--full"]:
        print(json.dumps(measure_30_seconds(), ensure_ascii=False))
    else:
        unittest.main()
