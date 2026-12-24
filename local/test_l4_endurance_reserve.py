"""예비 경로의 워커 예열, 실제 대기 건수, 37분 원본과 실행 재생을 모의 자료로 확인한다."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import l4_continuous as client
import l4_endurance as plan
import l4_endurance_report as judge
import l4_reserve_report as reserve
import l4_sweep as sweep
import sustained_http as bench
import test_dual_evidence as dual
from test_dual_engine import Image
import test_l4_endurance_full as sample
from test_l4_endurance_routes import _Synthetic
from test_l4_reserve import device_record, new_engine


NAME = "reserve-fast"
CANDIDATE = NAME + "-reserve"
BLOBS = [bytes((255, 216, i % 256)) for i in range(1000)]


def _server(policy):
    return dict({k: v for k, v in policy.items() if k not in ("spare", "strategy", "busy_wait_ms")},
                track_backlog=True)


def _raw(state, engine, sizes, data):
    # 모의 검출·관절 수는 실제 선택 결과를 따르고 GPU 메타데이터만 기존 합성 자료로 대체한다.
    trace = dict(data, arrivals=engine.routes.times, decisions=engine.routes.choices)
    record = device_record("final-" + NAME + "-b4", trace, engine.execution(sizes))
    observed = record["observed"]
    return dict(state=state, config=record["config"], runtime=record["runtime"], data=trace,
                placement=observed.pop("placement"), startup_s=observed.pop("startup_s"), observed=observed,
                reserve_trace_sha256=plan.trace_digest(state, trace))


def _fixtures(folder):
    state = plan.identity(sample.MANIFEST, "reserve", CANDIDATE, False)
    _, task, _, policy = plan.selection("reserve", CANDIDATE)
    engine = new_engine()
    engine.configure("guard", None, trace=True)
    images = [Image(i) for i in range(4)]
    for _ in range(250):
        engine(images)
    data = dict(predictions=[[a["k2"], a["k3"]] for a in sample.ANSWERS],
                model_ms=[12.] * 250, decode_ms=[1.] * 250)
    direct = _raw(state, engine, [4] * 250, data)
    direct["task"] = task
    sweep.save(folder / "state.gz", state)
    sweep.save(folder / "initial.gz", direct)
    engine.configure("reserve", 8, trace=True)
    engine.reset_counters()
    sizes = []
    burst = [1, 1] + [4] * 62
    batches = ([1] * 25, [1] * 63, [1] * 1105 + [4] * 5, burst, burst, burst, [1, 1] + [4] * 18)
    for part, group in zip(bench.segments(0), batches, strict=True):
        for _, now, _ in part.targets():
            engine.on_arrival(now)
        # 3단계는 평시라도 가득 찬 한 배치에서만 대기 건수를 2로 만들어 임시 가속을 유도한다.
        for pos, size in enumerate(group):
            waiting = 2 if part.name == "3" and pos == 2 else 0
            engine.estimate_poses(engine.detect_people(images[:size], backlog=waiting))
            sizes.append(size)
    summary = dict(ready_s=.5, elapsed_s=2220.25, batches=sample.BATCHES, planned=295038, sent=295038,
                   expired=False, schedule_ok=True, status_codes=sample.HTTP_COUNTS,
                   max_send_lag_ms=1000, parts=222, peak_inflight=24, max_inflight=256,
                   server_policy=_server(policy))
    end = _raw(state, engine, sizes, summary)
    sample._write_windows(folder, state)
    sweep.save(folder / "summary.gz", end)
    return state, end


class ReserveEnduranceTests(unittest.TestCase):
    def test_plan_keeps_full_schedule_and_rejects_wrong_policy(self):
        states = [plan.identity(sample.MANIFEST, "reserve", NAME + "-" + kind, False)
                  for kind in ("base", "guard", "reserve", "tight")]
        self.assertEqual(len({s["plan"] for s in states}), 4)
        self.assertEqual([s["policy"]["spare"] for s in states], [None, None, 2, 3])
        self.assertFalse(any("arrival_seed" in s or "arrival_seed" in s["policy"] for s in states))
        with self.assertRaises(ValueError):
            plan.identity(dict(sample.MANIFEST, files={"l4_surge.py": "legacy"}), "reserve", CANDIDATE, False)
        for change in (dict(strategy="guard"), dict(spare=3), dict(busy_wait_ms=0), dict(track_backlog=False)):
            state = deepcopy(states[2])
            state["policy"].update(change)
            with tempfile.TemporaryDirectory() as tmp, patch.object(sweep, "device", side_effect=AssertionError), \
                    self.assertRaises(ValueError):
                plan.measure(Path(tmp) / "bad", state, BLOBS, time.monotonic() + 60)

    def test_rehearsal_replays_true_server_without_warmup_or_raw_logs(self):
        state = plan.identity(sample.MANIFEST, "reserve", CANDIDATE, True)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(output), \
                patch.object(judge.bundle, "verify", return_value=sample.MANIFEST):
            folder = Path(tmp) / "mock"
            result = plan.measure(folder, state, BLOBS, time.monotonic() + 45)
            expected = bench.describe(0, bench.QUICK)["planned"]
            reviewed = judge.review_rehearsal(folder, folder, state)
            self.assertEqual((reviewed["verified"], reviewed["arrivals"]["arrivals"]), (expected, expected))
            self.assertEqual(result["server_policy"], _server(state["policy"]))
            self.assertGreater(reviewed["arrivals"]["busy"], 0)
            self.assertNotIn("decisions", output.getvalue())
            self.assertNotIn("arrivals", result)
            self.assertNotIn("decisions", result)
            end = sweep.read(folder / "summary.gz")
            self.assertEqual(len(end["data"]["arrivals"]), expected)
            self.assertEqual(len(end["data"]["decisions"]), sum(result["batches"].values()))
            self.assertFalse(end["observed"])
            _, task, _, policy = plan.selection("reserve", CANDIDATE)
            changed = dict(end, data=dict(end["data"], elapsed_s=6.99))
            with self.assertRaisesRegex(ValueError, "실행 시간"):
                judge._replay_reserve_mock(task, policy, changed)
            changed = deepcopy(end)
            changed["reserve_mock"]["admission"]["busy_queue"] = True
            with self.assertRaisesRegex(ValueError, "접수 정책"):
                judge._replay_reserve_mock(task, policy, changed)
            end["data"]["decisions"][0][2] = None
            end["reserve_trace_sha256"] = plan.trace_digest(state, end["data"])
            sweep.save(folder / "summary.gz", end)
            with self.assertRaises(ValueError):
                judge.review_rehearsal(folder, folder, state)

    def test_short_real_worker_pair_and_model_reconfiguration(self):
        # 모델 내부만 가볍게 대체하고 실제 HTTP 워커 및 두 단계 예열·측정 루프를 그대로 쓴다.
        stages = (("4", 1, 1920, True), ("idle", 2, 16, False))
        model = new_engine(_Synthetic)
        cuda = Mock()
        cuda.max_memory_allocated.return_value = 1024**2
        setup = ({NAME: (model, {}, {})}, lambda b: Image(b[-1]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "FULL", stages), \
                patch.object(plan.l4_reserve, "model_setup", return_value=setup), \
                patch.object(sweep, "device", return_value=(dual.RUNTIME.copy(), cuda)), \
                patch.object(model, "configure", wraps=model.configure) as configure, \
                patch.object(client.l4_http, "create_app", wraps=client.l4_http.create_app) as create, \
                patch.object(plan.os, "environ", {}), redirect_stdout(io.StringIO()):
            state = plan.identity(sample.MANIFEST, "reserve", CANDIDATE, False)
            original = deepcopy(state)
            folder = Path(tmp) / "run"
            result = plan.measure(folder, state, BLOBS, time.monotonic() + 45)
            self.assertEqual(original, state)
            self.assertEqual([(c.args, c.kwargs) for c in configure.call_args_list],
                             [(("guard", None), {"trace": True}), (("reserve", 8), {"trace": True})])
            self.assertIs(create.call_args.kwargs["track_backlog"], True)
            self.assertIs(create.call_args.kwargs["on_arrival"].__self__, model)
            self.assertEqual(result["server_policy"], _server(state["policy"]))
            self.assertEqual(set(result["status_codes"]), {200, 503})
            self.assertEqual(result["sent"], 242)
            self.assertNotIn("arrivals", sweep.read(folder / "http-only.gz")["data"])
            start = sweep.read(folder / "initial.gz")
            end = sweep.read(folder / "summary.gz")
            for row in (start, end):
                self.assertEqual(row["reserve_trace_sha256"], plan.trace_digest(state, row["data"]))
            self.assertEqual((len(start["data"]["arrivals"]), len(start["data"]["decisions"])), (0, 250))
            self.assertEqual(len(end["data"]["arrivals"]), 242)
            self.assertTrue(all(type(c[2]) is int for c in end["data"]["decisions"]))
            reserve.replay(start["task"], start["data"], start["observed"]["execution"])
            http = dict(kind="http", stage="duration", name=NAME, batch=4, policy=state["policy"])
            reserve.replay(http, end["data"], end["observed"]["execution"])
            self.assertEqual(end["observed"]["execution"]["routes"]["final"], "normal")

    def test_full_37_minute_replay_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(judge.bundle, "verify", return_value=sample.MANIFEST), \
                patch.object(judge.bundle, "answers", return_value=(sample.ANSWERS, sample.TOLERANCE)):
            root = Path(tmp)
            state, end = _fixtures(root)
            self.assertLess(sum(p.stat().st_size for p in root.iterdir()), 50_000_000)
            with patch.object(reserve, "replay", wraps=reserve.replay) as replay:
                result = judge.collect(root, root)
            self.assertEqual([c.args[0]["kind"] for c in replay.call_args_list], ["validation", "http"])
            self.assertEqual(result["direct"]["correct"], 1000)
            self.assertEqual(result["review"]["measured"]["sent"], 294938)
            self.assertEqual(result["report"]["overall"]["status_codes"], sample.HTTP_COUNTS)
            self.assertEqual(len(result["report"]["windows"]), 222)
            counts = result["review"]["settings"]["arrivals"]
            self.assertEqual((counts["arrivals"], counts["rescued"]), (295038, 1))
            self.assertEqual((counts["entered"], counts["left"], counts["final"]), (1, 1, "normal"))
            self.assertEqual(counts["normal"] + counts["busy"], 295038)
            self.assertNotIn('"decisions"', json.dumps(result))
            self.assertNotIn('"arrivals": [', json.dumps(result))
            end["data"]["server_policy"]["track_backlog"] = False
            sweep.save(root / "summary.gz", end)
            with self.assertRaisesRegex(ValueError, "서버의 시작 설정"):
                judge.inputs(root, root, False)
            end["data"]["server_policy"]["track_backlog"] = True
            # 시각 순서가 깨지지 않아도 한 도착만 바뀌면 원본 대조에 실패해야 한다.
            end["data"]["arrivals"][1] += .000001
            sweep.save(root / "summary.gz", end)
            with self.assertRaisesRegex(ValueError, "배치 선택 원본"):
                judge.inputs(root, root, False)
            engine = end["observed"]["execution"]
            choice = next(c for c in end["data"]["decisions"] if c[2] == 2)
            choice[2] = 1
            http = dict(kind="http", stage="duration", name=NAME, batch=4, policy=state["policy"])
            with self.assertRaisesRegex(ValueError, "선택된 엔진"):
                reserve.replay(http, end["data"], engine)


if __name__ == "__main__":
    unittest.main()
