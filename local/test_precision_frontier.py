"""개발 표본에 한정한 선택과 실제 직접 추론 검증기의 경계를 모의 자료로 확인한다."""
import json
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import precision_frontier as pf
import test_peak_review as fixture


def sample(wrong=False, tenth=.8, first=.9, second=.2, xy=0., z=0.):
    return pf.Sample((tenth, first, second, xy, z, xy, z, xy, z), wrong)


class FrontierTests(unittest.TestCase):
    def test_fixed_candidates_match_direct_predicates(self):
        rows = [sample(), sample(True, .3), sample(xy=3.5), sample(z=12.5),
                sample(True, .25, .3, .29999, .4375, 25.), sample(first=.2, second=.2)]
        count = 0
        for rule, mask in pf.candidates(rows):
            count += 1
            direct = sum(2 ** i for i, row in enumerate(rows) if rule.decide(row.values))
            self.assertEqual(mask, direct)
        self.assertEqual(count, 11779)
        # 검출 경계 아래에서 동률이라는 이유만으로 검출 후보 경쟁으로 판단하지 않는다.
        gap = pf.Rule("single", (("gap", .001),))
        self.assertFalse(gap.decide(rows[-1].values))
        self.assertTrue(gap.decide(rows[-2].values))

    def test_unseen_partitions_cannot_change_selection(self):
        train = (sample(True, .2), sample(True, xy=3.5)) + (sample(),) * 38
        clean, wrong = (sample(),) * 10, (sample(True),) * 10
        a = pf.evaluate(dict(development=train, validation=clean, final=clean))
        b = pf.evaluate(dict(development=train, validation=wrong, final=wrong))
        c = pf.evaluate(dict(development=train[::-1]), development_only=True)
        for key in ("rules", "development_frontier", "candidate_count"):
            self.assertEqual(a[key], b[key])
            self.assertEqual(a[key], c[key])
        self.assertEqual(a["rules"]["primary"]["op"], "or")
        self.assertEqual(set(c["scores"]["primary"]), {"development"})
        self.assertEqual(b["scores"]["primary"]["development"]["missed"], 0)
        self.assertEqual(b["scores"]["primary"]["validation"]["missed"], 10)
        self.assertEqual(b["scores"]["primary"]["final"]["missed"], 10)
        self.assertEqual(b["scores"]["primary"]["all"]["correct_upper"], 40)
        self.assertEqual(a["scores"]["primary"]["final"]["accuracy_upper_pct"], 100.)

    def test_budget_selection_and_false_positives(self):
        # 저신뢰 영역에 오답 2개와 정답 1개를 두고 위치 위험을 더할 때 드는 비용도 확인한다.
        rows = [sample(True, .2)] * 2 + [sample(False, .2), sample(True, xy=2.)] + [sample()] * 16
        chosen, _, frontier = pf.fit(rows)
        result = pf.score(rows, chosen["primary"].decide)
        self.assertEqual((result["retry"], result["detected"], result["unnecessary"]), (4, 3, 1))
        self.assertEqual(result["unnecessary_rate"], 1 / 17)
        self.assertEqual(pf.score(rows, chosen["budget_5"].decide)["retry"], 1)
        for budget in pf.BUDGETS:
            self.assertLessEqual(pf.score(rows, chosen[f"budget_{budget}"].decide)["retry_rate"], budget / 100)
        for left, right in zip(frontier, frontier[1:]):
            self.assertLess(left["missed"], right["missed"])
            self.assertGreater(left["retry"], right["retry"])

    def test_intersection_and_no_error_controls(self):
        wrong = sample(True, tenth=.3, xy=1.)
        rows = [wrong, sample(tenth=.3), sample(xy=1.), sample()]
        selected = pf.fit(rows)[0]["primary"]
        self.assertEqual(selected.op, "and")
        self.assertEqual(pf.score(rows, selected.decide)["retry"], 1)
        selected = pf.fit(rows[1:])[0]["primary"]
        self.assertEqual(selected.op, "off")
        self.assertIsNone(pf.score(rows[1:], selected.decide)["recall"])
        self.assertIsNone(pf.score([wrong], selected.decide)["unnecessary_rate"])

    def test_invalid_input_and_unregistered_threshold(self):
        for args in (("single", (("tenth", .1987),)), ("single", (("file", .3),)),
                     ("and", (("first", .3), ("first", .4))), ("other", ())):
            with self.assertRaises(ValueError):
                pf.Rule(*args)
        for kwargs in ({"wrong": 1}, {"xy": -1}, {"z": float("nan")}, {"first": .1, "second": .2}):
            with self.assertRaises(ValueError):
                sample(**kwargs)
        with self.assertRaises(ValueError):
            pf.fit([])
        with self.assertRaises(ValueError):
            pf.score([], bool)


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(__file__).resolve().parent
        paths = [self.folder / f"unpublished-{i:04d}.jpg" for i in range(1000)]
        random.Random(233).shuffle(paths)
        self.items = [(p, fixture.ANSWER) for p in paths]
        ordered = sorted(paths)
        random.Random(4191).shuffle(ordered)
        positions = {path: idx for idx, path in enumerate(paths)}
        wrong = {positions[ordered[i]] for i in (1, 2, 650, 801)}
        features = [fixture.DEFAULT.copy() for _ in paths]
        for i in wrong:
            features[i][0] = .2
        self.raw = fixture._record("off", features, wrong)
        for context in (patch.object(pf.review.bundle, "verify", return_value=fixture.MANIFEST),
                        patch.object(pf.review.bundle, "_items", return_value=(self.items, fixture.TOL))):
            context.start()
            self.addCleanup(context.stop)

    def test_only_the_control_file_is_needed(self):
        expected = self.folder / "final-peak-off-b4.json.gz"
        with patch.object(pf.review, "_read", return_value=self.raw) as read:
            result = pf.collect(self.folder, self.folder)
        read.assert_called_once_with(expected)
        sections = result["scores"]["primary"]
        self.assertEqual([(m["n"], m["wrong"], m["retry"]) for m in sections.values()],
                         [(600, 2, 2), (200, 1, 1), (200, 1, 1), (1000, 4, 4)])
        self.assertEqual(set(result["baselines"]), set(pf.peak_policy.RULES))
        text = json.dumps(result, ensure_ascii=False, allow_nan=False)
        for token in ("unpublished", "predictions", "keypoints", "wrong_first"):
            self.assertNotIn(token, text)
        self.assertIn("정확도 상한", text)

    def test_wrong_plan_or_unreliable_control_cannot_enter_fit(self):
        for obj, key, corrupt in (
                (self.raw["state"], "plan", "wrong-plan"),
                (self.raw, "key", "final-peak-low-b4"),
                (self.raw["observed"]["execution"], "selected", 1),
                (self.raw["data"], "features", self.raw["data"]["features"][:999]),
                (self.raw["data"], "model_ms", [11000.] * 250)):
            with patch.dict(obj, {key: corrupt}), patch.object(pf.review, "_read", return_value=self.raw), \
                    patch.object(pf, "fit", side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    pf.collect(self.folder, self.folder)


if __name__ == "__main__":
    unittest.main()
