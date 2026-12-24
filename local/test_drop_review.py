"""보조 경보의 실제 YAML 수식과 독립적인 시각·비용 계산을 로컬에서 대조한다."""
import ast
import operator
import unittest
from itertools import product

import drop_review as dr


def math_predicate(alarm):
    """생성된 수식에 사용한 연산만 해석한다. DIFF는 직전 게시 표본과의 차이다."""
    queries = alarm["Properties"]["Metrics"]
    expressions = {m["Id"]: ast.parse(m["Expression"].replace(" AND ", " and ").replace(" OR ", " or "),
                                      mode="eval").body for m in queries if "Expression" in m}
    result, = [m["Id"] for m in queries if m["ReturnData"]]
    comparisons = {ast.Gt: operator.gt, ast.Lt: operator.lt, ast.GtE: operator.ge, ast.Eq: operator.eq}

    def evaluate(rows, *, elb5xx=None, healthy=8):
        def value(node, i):
            if i < 0:
                raise ValueError("과거 표본이 부족합니다.")
            if isinstance(node, ast.Name):
                if node.id == "requests":
                    return rows[i][1] or 0
                if node.id == "elb5xx":
                    # 미보고한 시계열의 덧셈 피연산자는 0이다.
                    return elb5xx or 0
                if node.id == "healthy":
                    return healthy or 0
                return value(expressions[node.id], i)
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.BoolOp):
                test = all if isinstance(node.op, ast.And) else any
                return test(value(v, i) for v in node.values)
            if isinstance(node, ast.Compare):
                return comparisons[type(node.ops[0])](value(node.left, i), value(node.comparators[0], i))
            if isinstance(node, ast.BinOp):
                op = {ast.Mult: operator.mul, ast.Sub: operator.sub, ast.Add: operator.add}[type(node.op)]
                return op(value(node.left, i), value(node.right, i))
            if isinstance(node, ast.Call):
                first = node.args[0]
                if node.func.id == "DIFF_TIME" and first.id == "requests" and i > 0:
                    return rows[i][0] - rows[i - 1][0]
                if node.func.id == "DIFF":
                    return value(first, i) - value(first, i - 1)
                if node.func.id == "IF":
                    return value(node.args[1 if value(first, i) else 2], i)
            raise ValueError(f"검사하지 않은 수식 연산 {ast.dump(node)}")
        return bool(value(expressions[result], len(rows) - 1))
    return evaluate


class AlarmTests(unittest.TestCase):
    def test_selected_alarm_requires_real_requests_and_healthy_capacity(self):
        doc = dr.kit.load_template((dr.ROOT / "exam/template.yaml").read_text(encoding="utf-8"))
        predicate = math_predicate(doc["Resources"]["DemandDropAlarm"])
        # 고부하와 유휴가 섞인 분 다음의 표본을 실제 템플릿 수식으로 판정한다.
        for count, errors, healthy, expected in (
                (100, None, 2, True), (100, 0, 8, True), (100, 99, 7, True),
                (100, 100, 7, False), (100, 9900, 8, False), (199, 1, 2, False),
                (100, None, None, False), (100, None, 1, False),
                (None, 1, 8, False), (0, 0, 8, False), (200, None, 8, False)):
            with self.subTest(count=count, errors=errors, healthy=healthy):
                rows = [(-60, 100), (0, 10000), (60, 700), (120, count)]
                self.assertIs(predicate(rows, elb5xx=errors, healthy=healthy), expected)

    def test_new_alarm_is_the_only_resource_change(self):
        original = dr.kit.load_template((dr.ROOT / "exam/template.yaml").read_text(encoding="utf-8"))
        original["Resources"].pop("DemandGapAlarm", None)
        for name in (dr.IMMEDIATE, dr.CONFIRM):
            text, checked = dr.template(name)
            self.assertEqual((checked["security"], checked["operations"], checked["gpu_max"]), (10, 5, 8))
            result = dr.kit.load_template(text)
            props = result["Resources"].pop("DemandGapAlarm")["Properties"]
            self.assertEqual(result, original)
            self.assertEqual(props["AlarmActions"], [{"Ref": "ScaleIn"}])
            self.assertEqual(props["TreatMissingData"], "notBreaching")
            self.assertEqual(props["EvaluationPeriods"], 1)
            self.assertNotIn("FILL(", str(props["Metrics"]))

    def test_rendered_formulas_match_independent_histories(self):
        a, b = (dr.kit.load_template(dr.template(name)[0])["Resources"] for name in (dr.IMMEDIATE, dr.CONFIRM))
        predicates = [math_predicate(r) for r in (a["DemandDropAlarm"], a["DemandGapAlarm"], b["DemandGapAlarm"])]
        values = (0, 1, 100, 199, 200, 1000, 4999, 5000, 9999, 10_000, 360_000)
        for h, x, y, gap1, gap2 in product(values, values, values, (60, 120, 180), (60, 120, 180)):
            rows = [(-120, 100), (-60, 100), (0, h), (gap1, x), (gap1 + gap2, y)]
            self.assertEqual(tuple(fn(rows) for fn in predicates), dr.signals(rows), rows)

    def test_it_takes_exactly_one_gap_and_two_low_values(self):
        rows = [(0, 10_000), (120, 199), (180, 100)]
        self.assertEqual(dr.signals(rows[:2]), (False, True, False))
        self.assertEqual(dr.signals(rows), (False, False, True))
        self.assertEqual(dr.signals([*rows[:2], (180, 1)]), (False, False, True))
        for x, y in ((0, 1), (1, 0), (200, 1), (1, 200)):
            self.assertFalse(dr.signals([(0, 10_000), (120, x), (180, y)])[2])
        self.assertFalse(dr.signals([(0, 9999), *rows[1:]])[2])
        self.assertFalse(dr.signals([(0, 360_000), (180, 100), (240, 100)])[2])
        self.assertEqual(dr.signals([(0, 360_000), (60, 0)]), (False, False, False))

    def test_missing_data_is_not_a_reported_zero_or_an_overload_dip(self):
        rows = [(0, 360_000), (60, 360_000), (120, 100), (180, 360_000)]
        triggers = dr.alarms(rows, (60,), lag=0)
        self.assertEqual(triggers, {dr.ORIGINAL: None, dr.IMMEDIATE: 120, dr.CONFIRM: None})
        self.assertEqual(dr.alarms(rows, (60,), lag=0, publish_after=50)[dr.ORIGINAL], 120)
        self.assertEqual(dr.alarms(rows, (60,), lag=0, publish_after=70)[dr.ORIGINAL], None)

    def test_rendered_expression_needs_four_time_slots(self):
        rows = [(0, 10_000), (60, 10_000), (120, 100), (180, 100)]
        self.assertIsNone(dr.alarms(rows, (60,), slots=2)[dr.IMMEDIATE])
        self.assertIsNone(dr.alarms(rows, (60,), slots=3)[dr.CONFIRM])
        self.assertEqual(dr.alarms(rows, (60,), slots=4), {dr.ORIGINAL: None, dr.IMMEDIATE: 180, dr.CONFIRM: 240})

    def test_missing_conditions_are_rechecked_on_late_arrival(self):
        rows = dr.sr.minutes(0, 0)
        t = dr.first_low(rows)
        self.assertEqual(dr.alarms(rows, (t,), publish_after=90)[dr.ORIGINAL], t + 120)
        self.assertIsNone(dr.alarms(rows, (t,), publish_after=130)[dr.CONFIRM])
        self.assertEqual(dr.alarms(rows, (t,), publish_after=190)[dr.CONFIRM], t + 180)


class SweepTests(unittest.TestCase):
    def test_timing_is_unchanged_without_gap(self):
        for phase, gap in product(range(60), (None, -2, -1, 0, 1)):
            rows = dr.sr.minutes(phase, 0)
            missing = () if gap is None else (dr.first_low(rows) + gap * 60,)
            base = dr.sr.schedule(dr.sr.GUARD_RULE, dr.sr.Clock(phase=phase), missing_ends=missing)
            result = dr.alarms(rows, missing)
            self.assertEqual(result[dr.ORIGINAL], base.actions[0][0] if base.actions else None)
            if gap not in (-1, 0):
                self.assertEqual(len(set(result.values())), 1)

    def test_idle_cost_offsets_and_uncovered_phase(self):
        before = dr.sweep((-1,))["policies"]
        after = dr.sweep((0,))["policies"]
        self.assertEqual(before[dr.ORIGINAL]["no_shrink"], 60)
        self.assertEqual(before[dr.CONFIRM]["release_after_idle_s"], [210, 269])
        self.assertAlmostEqual(before[dr.ORIGINAL]["mean_usd_per_min"], (8 * dr.sr.GPU_HOURLY + dr.sr.ALB_HOURLY) / 60)
        self.assertEqual(after[dr.IMMEDIATE]["no_shrink"], 1)
        self.assertEqual(after[dr.CONFIRM]["no_shrink"], 1)
        rows = dr.sr.minutes(1, 0)
        self.assertEqual(dict(rows)[dr.first_low(rows) - 60], 6099)
        both = dr.sweep((-1, 0))["policies"]
        self.assertEqual([v["no_shrink"] for v in both.values()], [60, 60, 60])

    def test_loss_straddling_two_load_stages(self):
        start = dr.sr.BEGIN["5"] - 6
        for phase in range(60):
            rows = dr.sr.minutes(phase, 0)
            lost = dr.blackout(rows, start)
            self.assertEqual(sum(n for _, n in rows) - sum(n for _, n in lost), 10_000 + 36_000)
            self.assertTrue(all(n >= 0 for _, n in lost))

    def test_no_early_trigger_in_planned_load_and_short_loss(self):
        results = dr.false_alarms()
        self.assertEqual(results["planned"]["trials"], 12_600)
        self.assertEqual(results["loss_12s"]["trials"], 41_760)
        for row in results.values():
            self.assertEqual(sum(row[n] for n in dr.POLICIES), 0)

    def test_rejects_invalid_inputs(self):
        for kwargs in (dict(high=200), dict(slots=0), dict(lag=-1), dict(publish_after=-1)):
            with self.assertRaises(ValueError):
                dr.alarms([], **kwargs)
        with self.assertRaises(ValueError):
            dr.template("unknown")


if __name__ == "__main__":
    unittest.main()
