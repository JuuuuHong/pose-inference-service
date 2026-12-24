"""접수 한도·검출 분기 연속 실험의 시간표, 실제 도착 기록과 구버전 호환을 검증한다."""
import base64
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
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
import l4_sweep as sweep
import sustained_http as bench
import test_dual_evidence as dual
import test_l4_endurance_full as sample
import test_l4_endurance_report as paired
import test_l4_tensor_report as tensor
from test_dual_engine import Image, Model


def _server(policy):
    return {k: v for k, v in policy.items() if k != "busy_wait_ms"}


def _fixtures(folder, source, candidate):
    state = plan.identity(sample.MANIFEST, source, candidate, False)
    suite, task, config, policy = plan.selection(source, candidate)
    sizes = [int(k) for k, count in sample.BATCHES.items() for _ in range(count)]
    base = dict(state=state, config=config, startup_s=1., runtime=dual.RUNTIME.copy())
    extra = {}
    if source == "surge":
        item, _ = dual.fixture()
        initial = item["observed"]
        base["placement"] = {}
        for mode, group in (("normal", [4] * 250), ("busy", [])):
            base["placement"][mode], initial["execution"]["engines"][mode] = dual._engine(config[mode], group)
        observed = paired._observed(config)
        trace = plan.Arrivals(None, policy, True)
        counts = Counter(trace(t)[0] for part in bench.segments(0) for _, t, _ in part.targets())
        observed["execution"]["admission"] = dict(normal=counts[2], busy=counts[1], normal_queue=2, busy_queue=1,
                                                  busy_wait_ms=policy["busy_wait_ms"])
        extra["arrival_trace"] = trace.encode(state)
    else:
        item = tensor.fixture(task["name"], experiment=suite)
        initial = item["observed"]
        base.update(placement=initial["placement"], runtime=item["runtime"])
        _, execution = dual._engine(config, sizes)
        observed = dict(peak_allocated_mib=600., execution=execution)
    before = {k: initial[k] for k in ("peak_allocated_mib", "execution")}
    direct = dict(item["data"], predictions=[[a["k2"], a["k3"]] for a in sample.ANSWERS])
    summary = dict(ready_s=.5, elapsed_s=2220.25, batches=sample.BATCHES, planned=295038, sent=295038,
                   expired=False, schedule_ok=True, status_codes=sample.HTTP_COUNTS,
                   max_send_lag_ms=1000, parts=222, peak_inflight=24, max_inflight=256, server_policy=_server(policy))
    sample._write_windows(folder, state)
    sweep.save(folder / "state.gz", state)
    sweep.save(folder / "initial.gz", dict(base, task=task, data=direct, observed=before))
    end = dict(base, data=summary, observed=observed, **extra)
    sweep.save(folder / "summary.gz", end)
    return state, end


class _Synthetic(Model):
    def estimate_poses(self, rows, mark=None):
        if self.name == "busy":
            time.sleep(.03)
        return [([[x, 0]] * 133, sample.XYZ) for _, x in super().estimate_poses(rows, mark)]


class EnduranceRouteTest(unittest.TestCase):
    def test_legacy_identity_and_new_package_requirements(self):
        manifest = dict(seed=233, count=1000, onnx=True, suite="endurance")
        old = plan.identity(manifest, "dual", "dual-head-split", False)
        self.assertEqual(old["plan"], "98e3b613b33a503282e1470298e9874ff2f40a61401a70b3b267e798f3cfc9f6")
        for source, candidate in (("surge", "surge-fast-fill"), ("branches", "branch-reg-opt-split")):
            with self.subTest(source=source), self.assertRaises(ValueError):
                plan.identity(dict(manifest, files={"l4_dual.py": "old"}), source, candidate, False)
        names = ("surge-head-split", "surge-head-fill", "surge-head-trim")
        self.assertEqual(len({plan.identity(manifest, "surge", n, False)["plan"] for n in names}), 3)

    def test_full_surge_and_branch_records(self):
        for source, candidate in (("surge", "surge-fast-fill"), ("branches", "branch-reg-opt-split")):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(judge.bundle, "verify", return_value=sample.MANIFEST), \
                    patch.object(judge.bundle, "answers", return_value=(sample.ANSWERS, sample.TOLERANCE)):
                root = Path(tmp)
                state, end = _fixtures(root, source, candidate)
                result = judge.collect(root, root)
                self.assertEqual(result["state"], state)
                self.assertEqual(result["direct"]["correct"], 1000)
                self.assertEqual(result["review"]["measured"]["sent"], 294938)
                self.assertEqual(result["report"]["overall"]["status_codes"], sample.HTTP_COUNTS)
                self.assertEqual(len(result["report"]["windows"]), 222)
                self.assertNotIn("arrival_trace", json.dumps(result))
                if source == "surge":
                    arrivals = result["review"]["settings"]["arrivals"]
                    self.assertEqual(arrivals["normal"] + arrivals["busy"], 295038)
                    self.assertEqual((arrivals["entered"], arrivals["left"], arrivals["final"]), (1, 1, "normal"))
                    self.assertGreater(arrivals["busy"], sample.HTTP_COUNTS["200"])
                    end["observed"]["execution"]["admission"]["busy"] -= 1
                    end["observed"]["execution"]["admission"]["normal"] += 1
                    with self.assertRaisesRegex(ValueError, "모델 관측"):
                        judge._replay(state, end, False)
                else:
                    self.assertNotIn("arrivals", result["review"]["settings"])
                end["data"]["server_policy"]["queue"] = 0
                sweep.save(root / "summary.gz", end)
                with self.assertRaisesRegex(ValueError, "서버의 시작 설정"):
                    judge.inputs(root, root, False)
                (root / "state.gz").write_bytes(gzip.compress(b'{"id":0,"id":1}'))
                with self.assertRaisesRegex(ValueError, "state.gz"):
                    judge.inputs(root, root, False)

    def test_replay_detects_altered_time_policy_or_origin(self):
        for suffix in ("split", "fill", "trim"):
            state = plan.identity(sample.MANIFEST, "surge", "surge-reg-" + suffix, True)
            recorder = plan.Arrivals(None, state["policy"], True)
            for part in bench.segments(0, bench.QUICK):
                for _, now, _ in part.targets():
                    recorder(now)
            schedule = bench.describe(0, bench.QUICK)
            summary = dict(sent=schedule["planned"], elapsed_s=schedule["seconds"])
            end = dict(arrival_trace=recorder.encode(state), data=summary)
            verified = judge._replay(state, end, True)
            self.assertEqual(verified["arrivals"], schedule["planned"])
            self.assertGreater(verified["busy"], 0)
            with self.assertRaises(ValueError):
                judge._replay(dict(state, bundle="wrong"), end, True)
            for raw in (b"", b"bad", bytes(recorder.raw[:-1]), bytes(recorder.raw) + b"x"):
                changed = dict(end["arrival_trace"], events=base64.b64encode(raw).decode())
                with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                    judge._replay(state, dict(end, arrival_trace=changed), True)
            # 요약 해시까지 다시 만들었더라도 실제 요구되는 정책 또는 도착 순서와 달라야 한다.
            old = recorder.raw[:plan.ARRIVAL.size]
            for event in ((0., 1, 0), (float("nan"), 2, 0), (3., 2, 0)):
                recorder.raw[:plan.ARRIVAL.size] = plan.ARRIVAL.pack(*event)
                with self.subTest(suffix=suffix, event=event), self.assertRaises(ValueError):
                    judge._replay(state, dict(end, arrival_trace=recorder.encode(state)), True)
            recorder.raw[:plan.ARRIVAL.size] = old

    def test_actual_loopback_records_arrivals_and_excludes_worker_warmup(self):
        # 실제 두 단계 서버와 수요 전환만 사용한다. 모델·GPU는 작은 합성 객체로 대체한다.
        stages = (("4", 1, 1920, True), ("idle", 2, 16, False))
        name = "surge-fast"
        runtime = plan.l4_surge.runtime
        model = runtime.Engine(_Synthetic("normal"), _Synthetic("busy"))
        cuda = Mock()
        cuda.max_memory_allocated.return_value = 1024**2
        setup = ({name: (model, {}, {})}, lambda b: Image(b[-1]))
        blobs = [bytes((255, 216, i % 256)) for i in range(1000)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "FULL", stages), \
                patch.object(plan.l4_surge, "model_setup", return_value=setup), \
                patch.object(sweep, "device", return_value=(dual.RUNTIME.copy(), cuda)), \
                patch.object(model, "set_admission", wraps=model.set_admission) as configure, \
                patch.object(plan.os, "environ", {}), redirect_stdout(io.StringIO()):
            state = plan.identity(sample.MANIFEST, "surge", name + "-fill", False)
            before = deepcopy(state)
            root = Path(tmp) / "full"
            result = plan.measure(root, state, blobs, time.monotonic() + 40)
            self.assertEqual(state, before)
            self.assertEqual([c.args for c in configure.call_args_list], [(None,), (8,)])
            self.assertEqual(result["server_policy"], _server(state["policy"]))
            self.assertNotIn("arrival_trace", result)
            self.assertEqual(set(result["status_codes"]), {200, 503})
            end = sweep.read(root / "summary.gz")
            checked = judge._replay(state, end, False)
            self.assertEqual(checked["arrivals"], 242)
            self.assertEqual((checked["entered"], checked["left"], checked["final"]), (1, 1, "normal"))
            self.assertGreater(checked["busy"], 0)
            self.assertEqual(checked["busy_wait_ms"], 8)
            self.assertEqual(end["observed"]["execution"]["routes"]["arrivals"], 242)

    def test_invalid_dynamic_settings_never_start(self):
        state = plan.identity(sample.MANIFEST, "surge", "surge-fast-fill", False)
        with tempfile.TemporaryDirectory() as tmp:
            for change in (dict(busy_wait_ms=0), dict(queue=1), dict(admission_ms=1)):
                bad = dict(state, policy=dict(state["policy"], **change))
                with patch.object(sweep, "device", side_effect=AssertionError), self.assertRaises(ValueError):
                    plan.measure(Path(tmp) / "unused", bad, [b""] * 1000, time.monotonic() + 40)
                self.assertFalse((Path(tmp) / "unused").exists())


if __name__ == "__main__":
    unittest.main()
