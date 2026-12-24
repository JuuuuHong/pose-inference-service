"""연습 판정의 분모·중복 가중·전수 대조와 전체 모의 기록을 검사한다."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import l4_coverage_report as report
import l4_photo_coverage as coverage
import test_l4_endurance_full as fixture


class CoverageTest(unittest.TestCase):
    def test_unequal_repeats_and_missing(self):
        t = coverage.Traffic(5)
        # 네 원본을 각 네 번씩 요청했다. 다섯 번째 원본은 요청조차 없었다.
        for i, sequence in enumerate(("++++", "-...", "+-..", "....")):
            for label in sequence:
                status, result = {"+": (200, "ok"), "-": (200, "wrong"), ".": (503, "http_error")}[label]
                t.add(i, status, result)
        r = t.report(direct=dict(busy=[True, False, True, False, True]))
        self.assertEqual((r["sent"], r["judged"], r["wrong"], r["failed"]), (16, 7, 2, 9))
        self.assertEqual(r["accuracy"], 5 / 7)
        self.assertEqual(r["success_rate"], 5 / 16)
        self.assertEqual(r["photos_offered"], 4)
        self.assertEqual(r["photos_judged"], 3)
        self.assertEqual(r["equal_photo_accuracy"]["rate"], .5)
        self.assertEqual(r["equal_photo_accuracy"]["unjudged_bounds"], [3 / 8, 5 / 8])
        d = r["dispersion"]
        self.assertEqual((d["photos_only_wrong"], d["photos_mixed"], d["repeated_judgments"]), (1, 1, 4))
        self.assertEqual((d["never_judged"], d["photos_only_503"]), (1, 1))
        self.assertEqual((d["sampling"]["under"], d["sampling"]["over"]), (2, 2))
        self.assertAlmostEqual(d["expected_covered_uniform"], 4 * (1 - math.comb(12, 7) / math.comb(16, 7)))
        self.assertAlmostEqual(d["sampling"]["kish_effective_photos"], 49 / 21)
        b = r["comparisons"]["busy"]
        self.assertEqual(b["direct_correct"]["wrong"], 1)
        self.assertEqual(b["direct_wrong"]["failed"], 7)
        self.assertEqual(b["direct_if_sent_mix"], .5)
        self.assertEqual(b["direct_if_judged_mix"], 6 / 7)
        self.assertEqual(b["direct_if_failed_mix"], 2 / 9)
        self.assertAlmostEqual(b["direct_accuracy"] + b["offered_delta"] + b["selection_delta"]
                               + b["paired_http_delta"]["rate"], r["accuracy"])

    def test_duplicate_traffic_does_not_narrow_interval(self):
        sample = [(9, 10), (0, 1), (4, 6), (7, 7), (2, 2), (3, 4), (0, 0)]
        original = coverage.cluster_interval(sample)
        repeated = coverage.cluster_interval([(100 * c, 100 * n) for c, n in sample])
        self.assertEqual(original, repeated)
        self.assertEqual(original["photos"], 6)
        self.assertLess(original["ci95"][0], original["rate"])
        self.assertGreater(original["ci95"][1], original["rate"])
        self.assertIsNone(coverage.cluster_interval([(1, 1)] * 50)["ci95"])
        self.assertIsNone(coverage.cluster_interval([(3, 4)])["ci95"])

    def test_boundary_and_failure_types(self):
        t = coverage.Traffic(4)
        for i in range(19):
            t.add(i % 4, 200, "ok")
        t.add(0, 200, "bad_format")
        t.add(1, 200, "timeout")
        t.add(2, 503, "http_error")
        t.add(3, 0, "conn_error")
        r = t.report()
        self.assertEqual((r["correct"], r["wrong"], r["failed"]), (19, 1, 3))
        self.assertEqual((r["accuracy"], r["success_rate"]), (.95, 19 / 23))
        self.assertTrue(r["diagnostic"]["at_least_95"])
        self.assertEqual(r["diagnostic"]["fixed_judged_headroom"], 0)
        t.add(0, 200, "wrong")
        self.assertFalse(t.report()["diagnostic"]["at_least_95"])
        with self.assertRaises(ValueError):
            t.add(4, 200, "ok")
        with self.assertRaises(ValueError):
            t.add(1, 503, "wrong")
        with self.assertRaises(ValueError):
            t.check(r)

    def test_empty_and_no_judgment(self):
        t = coverage.Traffic(4)
        self.assertIsNone(t.report()["success_rate"])
        t.add(1, 503, "http_error")
        row = t.report(direct=dict(normal=[True] * 4))
        self.assertIsNone(row["accuracy"])
        self.assertIsNone(row["diagnostic"]["at_least_95"])
        self.assertIsNone(row["dispersion"]["sampling"])
        self.assertEqual(row["equal_photo_accuracy"]["unjudged_bounds"], [0, 1])
        self.assertEqual(row["success_rate"], 0)
        with self.assertRaises(ValueError):
            t.report(direct=dict(normal=[True] * 3))

    def test_wrong_jpeg_order(self):
        # 모든 경로가 같은 임시 폴더에 있는 합성 JPEG 바이트를 사용한다.
        local = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=local) as tmp:
            folder = Path(tmp)
            (folder / "sample").mkdir()
            originals = []
            for i in range(4):
                p = folder / f"raw{i}"
                p.write_bytes(b"\xff\xd8" + b"q" * i)
                originals.append((p, {}))
                (folder / "sample" / f"{i:04d}.jpg").write_bytes(
                    b"\xff\xd8\xff\xfe\x00\x12" + b"x" * 16 + b"q" * i)
            with patch.object(report.bundle, "_items", return_value=(originals, {})), \
                 patch.object(report.bundle, "COUNT", 4):
                self.assertEqual(report.practice(folder)[2], [0, 1, 2, 3])
                originals.reverse()
                with self.assertRaises(ValueError):
                    report.practice(folder)

    def test_incomplete_run(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            with self.assertRaisesRegex(ValueError, "완료"):
                report.endurance_report(Path(tmp), Path(tmp))


class EnduranceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 기존 37분 모의 기록을 사용한다. 종료 시 합성 응답 파일도 모두 폐기한다.
        scenario = fixture.EnduranceFullTest
        cls.addClassCleanup(scenario.doClassCleanups)
        with patch.object(tempfile, "tempdir", str(Path(__file__).resolve().parent)):
            scenario.setUpClass()
        cls.folder = scenario.folder
        cls.data = fixture.ANSWERS, fixture.TOLERANCE, [i // 250 for i in range(1000)]
        with patch.object(report.bundle, "verify", return_value=fixture.MANIFEST), \
             patch.object(report.bundle, "answers", return_value=cls.data[:2]):
            cls.verified = report.endurance.collect(cls.folder, cls.folder)

    def test_complete_full(self):
        with patch.object(report.endurance, "collect", return_value=self.verified), \
             patch.object(report, "practice", return_value=self.data):
            r = report.endurance_report(self.folder, self.folder)
        self.assertEqual((r["checked_windows"], r["overall_sent"]), (222, 295038))
        self.assertEqual([row["sent"] for row in r["stages"].values()], list(fixture.TOTALS))
        self.assertEqual(r["measured"]["sent"], 294938)
        self.assertEqual((r["measured"]["correct"], r["measured"]["wrong"], r["measured"]["failed"]),
                         (1934, 4, 293000))
        self.assertEqual(r["measured"]["accuracy"], 1934 / 1938)
        self.assertEqual(r["measured"]["counts"]["bad_format"], 1)
        self.assertEqual(r["measured"]["status_codes"]["0"], 2)
        self.assertEqual(r["measured"]["status_codes"]["504"], 1)
        self.assertEqual(r["measured"]["http_503"], 292997)
        self.assertEqual(r["overload"]["sent"], 287500)
        self.assertEqual(r["overload"]["correct"], 498)
        self.assertEqual(r["overload"]["accuracy"], 498 / 500)
        self.assertEqual(r["stages"]["4"]["photos_judged"], 4)
        self.assertEqual(r["stages"]["5"]["photos_judged"], 10)
        self.assertEqual(r["stages"]["5"]["dispersion"]["repeated_judgments"], 240)
        self.assertEqual(r["stages"]["5"]["ten_seconds"]["windows"], 30)
        self.assertEqual(r["stages"]["5"]["comparisons"]["normal"]["direct_accuracy"], .999)
        self.assertEqual(r["five_stage_success_mean"], self.verified["report"]["five_stage_success_mean"])
        encoded = json.dumps(r, allow_nan=False)
        for field in ("predictions", "records", "k2", "k3", "index", "state", "placement", "request_id", "sha256"):
            self.assertNotIn(f'"{field}"', encoded)

    def test_changed_window_receipt(self):
        summary = self.verified["report"]
        changed = dict(summary["windows"][0], sha256="0" * 64)
        fake = dict(self.verified, report=dict(summary, windows=[changed, *summary["windows"][1:]]))
        with self.assertRaisesRegex(ValueError, "변경"):
            report.recheck(self.folder, fake, *self.data, dict(normal=[True] * 1000))


if __name__ == "__main__":
    unittest.main()
