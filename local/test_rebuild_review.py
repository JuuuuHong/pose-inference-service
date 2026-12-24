"""서로 다른 실행의 오답·엔진 동일성 대조를 검사한다."""
import unittest
from unittest.mock import patch
import rebuild_review as review


LIMIT = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)


def row(name, bad, *, plan="a", adapter="p", group="x", output="a"):
    data = [(3.5, 25.0)] * 4
    for k in bad:
        data[k] = (3.50001, 0) if k % 2 else (1., 25.00001)
    return dict(tag=name, plan=(plan, "y"), group=group, adapter=adapter, cache_key=(adapter, group),
                source="sha", record="sha", coordinates=output, fps=12, correct=4-len(bad), metrics=data)


class RepeatTests(unittest.TestCase):
    def analyze(self, *items):
        with patch.object(review.bundle, "COUNT", 4):
            return review.summarize(items, LIMIT)["groups"]

    def test_multiple_plans(self):
        item, = self.analyze(row("T1", [1, 2]), row("T2", [2, 3], plan="b", output="b"),
                             row("T3", [2], plan="c", adapter="q", output="c"))
        self.assertEqual([item[k] for k in ("plans", "always_correct", "always_wrong", "unstable")], [3, 1, 1, 2])
        a, b, _ = item["pairs"]
        self.assertFalse(a["same_engine"])
        self.assertTrue(a["same_build_key"])
        self.assertFalse(a["same_coordinates"])
        self.assertFalse(b["same_adapter"])
        self.assertEqual([a[k] for k in ("common_wrong", "a_only", "b_only")], [1, 1, 1])

    def test_reused(self):
        result, = self.analyze(row("T1", []), row("T2", []), row("T3", [0], group="q"))
        self.assertEqual((result["plans"], result["always_correct"]), (1, 4))
        self.assertTrue(result["pairs"][0]["same_coordinates"])
        self.assertNotIn("metrics", result["checks"]["T1"])

    def test_bad_evidence(self):
        r = row("T1", [])
        for items in ([], [r, r], [r, dict(row("T2", []), correct=3)],
                      [r, dict(row("T3", []), metrics=[(0, 0)])]):
            with self.assertRaises(ValueError):
                self.analyze(*items)


if __name__ == "__main__":
    unittest.main()
