"""단일 L4의 두 정밀도 경로에 대한 37분 원본 집계를 합성 자료로 검사한다."""
from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import l4_dual_report
import l4_endurance as protocol
import l4_endurance_report as report
import l4_sweep as sweep
import request_rate
import sustained_http as bench
import test_dual_evidence as dual
import test_l4_endurance_full as sample


def _observed(config):
    # 합성 원본의 단계별 HTTP 200 수와 크기별 서버 배치 합계를 모두 맞춘다.
    burst = [1, 1] + [4] * 62
    batches = ([1] * 25, [1] * 63, [1] * 1105 + [4] * 5, burst, burst, burst, [1, 1] + [4] * 18)
    routes = request_rate.Routes("normal", "busy")
    groups = {mode: [] for mode in request_rate.MODES}
    for part, sizes in zip(bench.segments(protocol.WORKER), batches, strict=True):
        # 실제 시간표의 각 도착을 전달한다. 배치 합계만 각 단계 종료 시점의 경로로 기록한다.
        for _, timestamp, _ in part.targets():
            routes.arrival(timestamp)
        for size in sizes:
            groups[routes.choose(size)].append(size)
            routes.complete(size, 0)
    execution = dict(routes=routes.report(), batches={}, engines={})
    for mode, sizes in groups.items():
        execution["batches"][mode] = dict(Counter(sizes))
        _, execution["engines"][mode] = dual._engine(config[mode], sizes)
    return dict(peak_allocated_mib=600., execution=execution)


class DualEnduranceTest(unittest.TestCase):
    def test_full_schedule_and_missing_burst(self):
        name = "dual-head-split"
        state = protocol.identity(sample.MANIFEST, "dual", name, False)
        _, task, config, policy = protocol.selection("dual", name)
        validation, _ = dual.fixture()
        original = validation["observed"]
        base = dict(state=state, config=config, runtime=dual.RUNTIME.copy(), placement=original["placement"],
                    startup_s=original["startup_s"])
        direct = dict(validation["data"], predictions=[[a["k2"], a["k3"]] for a in sample.ANSWERS])
        before = dict(peak_allocated_mib=original["peak_allocated_mib"], execution=original["execution"])
        summary = dict(ready_s=.5, elapsed_s=2220.25, batches=sample.BATCHES, planned=295038, sent=295038,
                       expired=False, schedule_ok=True, status_codes=sample.HTTP_COUNTS,
                       max_send_lag_ms=1000, parts=222, peak_inflight=24, max_inflight=256)
        observed = _observed(config)
        sink = sample._ObservedResponses()
        with tempfile.TemporaryDirectory(prefix="dual-endurance-") as tmp:
            folder = Path(tmp)
            self.assertEqual(sample._write_windows(folder, state), (sample.TOTALS, sample.HTTP_COUNTS))
            sweep.save(folder / "state.gz", state)
            sweep.save(folder / "initial.gz", dict(base, task=task, data=direct, observed=before))
            sweep.save(folder / "summary.gz", dict(base, data=summary, observed=observed))
            with patch.object(report.bundle, "verify", return_value=sample.MANIFEST), \
                 patch.object(report.bundle, "answers", return_value=(sample.ANSWERS, sample.TOLERANCE)), \
                 patch.object(report, "Responses", return_value=sink):
                result = report.collect(folder, folder)
        self.assertEqual((sink.calls, len(sink)), (222, 295038))
        self.assertEqual(result["direct"]["correct"], 1000)
        self.assertEqual(result["review"]["measured"]["sent"], 294938)
        self.assertEqual(result["report"]["overall"]["status_codes"], sample.HTTP_COUNTS)
        self.assertEqual(result["http_observed"]["execution"]["routes"], observed["execution"]["routes"])
        routes = observed["execution"]["routes"]
        self.assertEqual((routes["entered"], routes["left"], routes["final"]), (1, 1, "normal"))
        self.assertEqual((routes["modes"]["normal"]["images"], routes["modes"]["busy"]["images"]),
                         (1537, 500))

        # 원본, 배치 합계, 엔진 재생 수를 모두 맞춰도 37분 전부 평시였다는 기록은 불가능하다.
        execution = observed["execution"]
        routes.update(entered=0, left=0)
        for mode, sizes in (("normal", [1] * 1201 + [4] * 209), ("busy", [])):
            routes["modes"][mode] = dict(batches=len(sizes), images=sum(sizes), repeated=0)
            execution["batches"][mode] = dict(Counter(sizes))
            _, execution["engines"][mode] = dual._engine(config[mode], sizes)
        http = dict(name=task["name"], kind="http", stage="duration", batch=task["batch"], policy=policy)
        with self.assertRaisesRegex(ValueError, "혼잡 전환"):
            l4_dual_report.check_evidence(dict(
                state=state, task=http, config=config, runtime=base["runtime"],
                observed=dict(observed, placement=base["placement"], startup_s=base["startup_s"]),
                data=dict(summary, records=sink, admission_ms=policy["admission_ms"])))


if __name__ == "__main__":
    unittest.main()
