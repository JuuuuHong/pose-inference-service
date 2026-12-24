"""실측 파일 형식과 전체 발송 수를 합성 입력으로 검증한다. GPU나 HTTP 서버를 시작하지 않는다."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import l4_continuous as client
import l4_continuous_report as continuous
import l4_endurance as protocol
import l4_endurance_report as judge
import l4_sweep
import sustained_http as bench


MANIFEST = dict(suite="endurance", count=1000, seed=233, onnx=True, synthetic=True)
TOLERANCE = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25.)
XYZ = [[0, 0, 0]] * 133
ANSWERS = [dict(k2=[[i, 0]] * 133, k3=XYZ) for i in range(1000)]
TOTALS = (25, 63, 1125, 6250, 62500, 225000, 75)
HTTP_COUNTS = {"200": 2037, "503": 292998, "504": 1, "0": 2}
BATCHES = {"1": 1201, "4": 209}


def _response(index, stage, position):
    # 저부하는 전건 응답한다. 3~5단계는 각각 정확히 250건만 HTTP 200을 받는다.
    if stage == "4" and position == 1234:
        return 504, 9500, None, None
    if stage == "5" and position in (156, 157):
        return 0, (10001 if position == 156 else 23), None, None
    if position % {"3": 25, "4": 250, "5": 900}.get(stage, 1) or (stage == "idle" and position == 0):
        return 503, 2, None, None
    xy = ANSWERS[index]["k2"]
    if (stage, position) in (("2", 321), ("5", 900)):
        return 200, 777, [[index + 4, 0]] * 133, XYZ
    if (stage, position) == ("3", 125):
        return 200, 778, xy, [[0, 0, .026]] * 133
    if (stage, position) == ("4", 1250):
        return 200, 779, None, None
    return 200, {"1": 12, "2": 16, "3": 21, "4": 35, "5": 47}.get(stage, 800), xy, XYZ


def _write_windows(folder, state):
    counts, status = Counter(), Counter()
    number = 0
    for part, (header, targets) in enumerate(client._windows(0, bench.FULL, 10)):
        records = []
        stage = header["stage"]
        for _ in targets:
            index = number % 1000
            fields = _response(index, stage, counts[stage])
            # 지연 1초와 초과의 경계도 분리한다.
            records.append([index, *fields, 1000 if number == 194998 else .125])
            status[str(fields[0])] += 1
            counts[stage] += 1
            number += 1
        client._save(folder, dict(header, state=state, part=part), records)
    return tuple(counts[name] for name, *_ in bench.FULL), dict(status)


def _observation(config, batches):
    # 원본의 배치 누계와 재생 횟수도 독립적으로 대조할 수 있게 합성한다.
    n = sum(int(k) * v for k, v in batches.items())
    calls = dict(first=n, received=n, completed=n, selected=0, repeated=0, replaced=0,
                 batches=sum(batches.values()), retry_batches=0, redetected=0, reused_current_boxes=0,
                 failed_batches=0)
    fallback = dict(config, calls=calls, reasons={}, selected_fraction=0., retry_fraction=0.)
    return dict(peak_allocated_mib=1., fallback=fallback,
                replays={"fp16-det": batches, "fp16-pose": batches, "fp32-det": {}, "fp32-pose": {}})


class _ObservedResponses(judge.Responses):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def add(self, rows):
        self.calls += 1
        super().add(rows)


class EnduranceFullTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="pose-synthetic-")
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.state = protocol.identity(MANIFEST, "focus", "half-main", False)
        _, task, config, _ = protocol.selection("focus", "half-main")
        cls.totals, cls.codes = _write_windows(cls.folder, cls.state)
        cls.summary = dict(ready_s=.5, elapsed_s=2220.25, batches=BATCHES, planned=295038, sent=295038,
                           expired=False, schedule_ok=True, status_codes=HTTP_COUNTS,
                           max_send_lag_ms=1000, parts=222, peak_inflight=24, max_inflight=256)
        base = dict(state=cls.state, config=config, startup_s=1., runtime=dict(device="synthetic L4"),
                    placement={"fp16": {"converted": {"saved_bytes": 8}}})
        # 좌표 1,000건 중 직접 실행에서만 틀리는 한 건을 따로 둔다.
        predictions = [[a["k2"], a["k3"]] for a in ANSWERS]
        predictions[-1] = predictions[0]
        direct = dict(predictions=predictions, model_ms=[10.] * 250, decode_ms=[1.] * 250)
        l4_sweep.save(cls.folder / "state.gz", cls.state)
        l4_sweep.save(cls.folder / "initial.gz", dict(base, task=task, data=direct,
                                                      observed=_observation(config, {"4": 250})))
        l4_sweep.save(cls.folder / "summary.gz", dict(base, data=cls.summary, observed=_observation(config, BATCHES)))

    def test_complete_37_minute_report(self):
        self.assertEqual(self.totals, TOTALS)
        self.assertEqual(self.codes, HTTP_COUNTS)
        self.assertEqual(len(list(self.folder.glob("part-*.json.gz"))), 222)
        self.assertLess(sum(p.stat().st_size for p in self.folder.iterdir()), 50_000_000)
        sink = _ObservedResponses()
        # 실제 모델 묶음과 연습 정답만 대체한다. 채점, 재생 횟수, 시간표와 합계 검증은 그대로 실행한다.
        with patch.object(judge.bundle, "verify", return_value=MANIFEST), \
             patch.object(judge.bundle, "answers", return_value=(ANSWERS, TOLERANCE)), \
             patch.object(judge, "Responses", return_value=sink):
            result = judge.collect(self.folder, self.folder)
        report, review = result["report"], result["review"]
        self.assertEqual(result["direct"]["correct"], 999)
        self.assertEqual(result["distances"]["distinct_wrong"], 1)
        self.assertEqual((len(sink), sink.calls), (295038, 222))
        self.assertTrue(all(index == i % 1000 for i, (index, _) in enumerate(sink)))
        self.assertEqual(Counter(map(str, sink.status)), HTTP_COUNTS)
        self.assertTrue(review["schedule_ok"])
        self.assertFalse(review["all_correct"])
        self.assertFalse(report["transport_ok"])
        self.assertEqual(report["plan"]["global_measured"], 2359500)
        self.assertEqual(report["overall"]["status_codes"], HTTP_COUNTS)
        self.assertEqual(report["overall"]["correct"], 2033)
        self.assertEqual(report["overall"]["failed"], 293001)
        self.assertEqual(report["overall"]["p99_ms"], 800)
        measured = review["measured"]
        self.assertEqual((measured["sent"], measured["correct"], measured["wrong"], measured["failed"]),
                         (294938, 1934, 4, 293000))
        self.assertEqual((measured["judged"], measured["http_503"], measured["http_504"],
                          measured["transport_errors"]), (1938, 292997, 1, 2))
        self.assertEqual(measured["counts"], dict(ok=1934, wrong=3, bad_format=1, id_mismatch=0,
                                                  timeout=1, conn_error=1, http_error=292998))
        self.assertEqual(measured["accuracy"], 1934 / 1938)
        self.assertEqual(measured["success_rate"], 1934 / 294938)
        self.assertEqual([measured[f"p{q}_ms"] for q in (50, 95, 99)], [16, 47, 47])
        self.assertEqual(measured["max_send_lag_ms"], 1000)
        self.assertAlmostEqual(review["five_stage_success_mean"],
                               (1 + 1124 / 1125 + 249 / 6250 + 249 / 62500 + 249 / 225000) / 5)
        self.assertEqual([r["correct"] for r in review["stages"]], [25, 63, 1124, 249, 249, 249, 74])
        self.assertEqual([r["windows"] for r in review["stages"]], [12, 30, 54, 30, 30, 30, 36])
        self.assertEqual(report["idle_return"]["stable_99_after_s"], 10)
        self.assertEqual(review["stages"][-1]["below_99_windows"], 1)
        self.assertEqual(len(report["windows"]), 222)
        for i, window in enumerate(report["windows"]):
            self.assertEqual((window["part"], window["start_s"], window["seconds"]), (i, 10 * i, 10))
            original = (self.folder / f"part-{i:04d}.json.gz").read_bytes()
            self.assertEqual(window["sha256"], hashlib.sha256(original).hexdigest())
        for name, digest in result["receipts"].items():
            self.assertEqual(digest, hashlib.sha256((self.folder / name).read_bytes()).hexdigest())
        self.assertNotIn('"records"', json.dumps(result, allow_nan=False))

    def test_reject_missing_last_chunk(self):
        last = self.folder / "part-0221.json.gz"
        backup = self.folder / "last.gz"
        last.rename(backup)
        try:
            with self.assertRaisesRegex(ValueError, "누락"):
                continuous.collect(self.folder, self.state, self.summary, ANSWERS, TOLERANCE)
        finally:
            backup.rename(last)

    def test_reject_corruption_before_delivery_to_responses(self):
        # 3단계 첫 창이 잘못되면 앞선 96개 창까지만 콜백으로 전달한다.
        path = self.folder / "part-0096.json.gz"
        original = path.read_bytes()
        try:
            for change in (lambda data: data["records"].pop(),
                           lambda data: data["records"][0].__setitem__(0, 999),
                           lambda data: data["records"][1].__setitem__(5, 1000.001),
                           lambda data: data["state"].update(seed=234)):
                altered = json.loads(gzip.decompress(original))
                change(altered)
                path.write_bytes(gzip.compress(json.dumps(altered).encode(), mtime=0))
                sink = _ObservedResponses()
                with self.assertRaises(ValueError):
                    continuous.collect(self.folder, self.state, self.summary, ANSWERS, TOLERANCE, on_chunk=sink.add)
                self.assertEqual((sink.calls, len(sink)), (96, 1213))
        finally:
            path.write_bytes(original)

    def test_reject_incompatible_transmission_summary(self):
        for invalid in (dict(parts=221), dict(expired=True), dict(schedule_ok=False), dict(sent=295037),
                        dict(elapsed_s=2219.999), dict(max_send_lag_ms=1000.001), dict(batches={"8": 1})):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                continuous.collect(self.folder, self.state, dict(self.summary, **invalid), ANSWERS, TOLERANCE)


if __name__ == "__main__":
    unittest.main()
