"""혼합 정밀도 연속 부하의 구간 판정과 모의 결과 구분을 검사한다."""
import unittest

if __package__:
    from .check_rate import summarize
else:
    from check_rate import summarize


class RateReportTest(unittest.TestCase):
    def setUp(self):
        self.xy = [[1., 2.]] * 133
        self.xyz = [[0., 0., 0.]] * 133
        self.tol = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)
        self.answers = [dict(k2=self.xy, k3=self.xyz), dict(k2=self.xy, k3=[[0., 1., 0.]] * 133)]
        self.schedule = [(1, 1), (2, 1)]
        self.data = dict(records=[[0, 200, 12., self.xy, self.xyz], [1, 200, 20., self.xy, self.xyz],
                                  [0, 503, 1., None, None]], sent=3, planned=3, schedule_ok=True,
                         expired=False, max_send_lag_ms=1.)

    def test_only_formats_in_simulation(self):
        report = summarize(self.data, self.schedule, 2)
        self.assertNotIn("records", report)
        first, second = report["segments"]
        self.assertEqual(first["shape_200_p50_ms"], 12.)
        self.assertEqual(second["status_codes"], {200: 1, 503: 1})
        self.assertNotIn("accuracy", second)
        self.assertNotIn("correct", first)

    def test_offsets_and_wrong_and_failed(self):
        report = summarize(self.data, self.schedule, 2, self.answers, self.tol)
        first, second = report["segments"]
        self.assertEqual(first["correct"], 1)
        self.assertEqual((second["correct"], second["wrong"], second["failed"]), (0, 1, 1))
        self.assertEqual(second["offset"], 1)
        self.assertIsNone(second["p95_ms"])

    def test_no_unjudged_success(self):
        for key, value in (("sent", 2), ("expired", True), ("schedule_ok", False), ("max_send_lag_ms", 1001)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(dict(self.data, **{key: value}), self.schedule, 2)
        with self.assertRaises(ValueError):
            summarize(self.data, self.schedule, 2, [None, None], self.tol)
        self.data["records"][1][0] = 0
        with self.assertRaises(ValueError):
            summarize(self.data, self.schedule, 2)

    def test_null_coordinates(self):
        self.data["records"][0][3] = None
        with self.assertRaises(ValueError):
            summarize(self.data, self.schedule, 2)
        first = summarize(self.data, self.schedule, 2, self.answers, self.tol)["segments"][0]
        self.assertEqual(first["bad_format"], 1)
        self.assertEqual(first["wrong"], 1)
