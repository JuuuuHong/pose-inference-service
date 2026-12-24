"""같은 사진을 반복한 경우와 동시에 200을 받은 경우를 섞지 않도록 검사한다."""
import unittest
from policy_pairs import outcomes, paired


class PolicyPairs(unittest.TestCase):
    def test_net_delta_is_split_into_service_and_verdict(self):
        a = [(0, 1, "correct"), (1, 1, "wrong"), (2, 0, "failed"), (3, 0, "failed"), (4, 1, "wrong")]
        b = [(0, 0, "failed"), (1, 2, "correct"), (2, 1, "correct"), (3, 2, "correct"), (4, 1, "correct")]
        p = paired(a, b)
        self.assertEqual(p["delta_correct_from_service"], 1)
        self.assertEqual(p["delta_correct_from_judged"], 2)
        self.assertEqual(p["delta_wrong_from_service"], 0)
        self.assertEqual(p["both_judged"], 2)
        self.assertEqual(p["changed_same_batch"], 1)
        self.assertEqual(p["changed_different_batch"], 1)
        self.assertEqual(sum(p["matrix"].values()), 5)
        self.assertEqual(p["common_photos_outcomes_differ"], 2)
        self.assertEqual(p["before_only_photos"], 1)
        self.assertEqual(p["after_only_photos"], 2)

    def test_duplicates_and_admission(self):
        a = [(0, 0, "failed"), (1, 1, "wrong"), (0, 3, "wrong"), (1, 1, "correct")]
        b = [(0, 2, "wrong"), (1, 2, "correct"), (0, 0, "failed"), (1, 1, "wrong")]
        p = paired(a, b)
        self.assertEqual(p["common_photos"], 2)
        self.assertEqual(p["common_photos_outcomes_differ"], 0)
        self.assertEqual(p["before"]["changed_same_batch"], 1)
        self.assertEqual(p["after"]["changed_same_batch"], 0)
        self.assertEqual(p["before"]["changed_on_repeat"], 1)
        self.assertEqual(p["after"]["changed_on_repeat"], 1)
        self.assertEqual(p["delta_correct_from_judged"], 0)

    def test_outcomes(self):
        xy, xyz = [[0, 0]] * 133, [[0, 0, 0]] * 133
        task = dict(kind="http", name="example", policy={}, seconds=1, rps=4, batch=2, offset=0, stage="high")
        data = dict(planned=4, sent=4, records=[[0, 200, 10000, xy, xyz], [1, 200, 3, None, None],
            [2, 200, 10001, xy, xyz], [3, 503, 1, None, None]],
            request_batches=[1, 2, 2, 0], schedule_ok=True, max_send_lag_ms=2.)
        args = [dict(k2=xy, k3=xyz)] * 4, dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)
        self.assertEqual(outcomes(task, data, *args),
                         [(0, 1, "correct"), (1, 2, "wrong"), (2, 2, "failed"), (3, 0, "failed")])
        for invalid in ([1, 2], [1, 0, 2, 0], [99, 2, 2, 0]):
            with self.assertRaises(ValueError):
                outcomes(task, dict(data, request_batches=invalid), *args)

    def test_sequence(self):
        a = [(0, 1, "correct")]
        for other in ([], [(1, 1, "correct")]):
            with self.assertRaises(ValueError):
                paired(a, other)


if __name__ == "__main__":
    unittest.main()
