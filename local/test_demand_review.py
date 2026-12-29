"""기존 수식 해석기, 대수 추정기, 독립 계량 계산으로 수요 급감 검토 결과를 대조한다."""
from itertools import product
import unittest
from unittest.mock import patch

import demand_review as d
from test_drop_review import math_predicate


class AlarmTests(unittest.TestCase):
    def test_real_template_and_independent_math(self):
        props = d.validate_template()
        self.assertEqual((props["high"], props["low_exclusive"], props["healthy_minimum"]), (5000, 200, 2))
        self.assertEqual((props["long_periods"], props["expand"], props["gpu_max"]), (20, 6000, 8))
        document = d.kit.load_template((d.dr.ROOT / "exam/template.yaml").read_text(encoding="utf-8"))
        predicate = math_predicate(document["Resources"]["DemandDropAlarm"])
        for high, prev, count, errors, healthy in product(
                (None, 0, 4999, 5000, 360000), (None, 0, 700, 5000), (None, 0, 1, 100, 199, 200),
                (None, 0, 1, 99, 100), (None, 1, 2, 8)):
            # YAML 수식의 DIFF_TIME은 실제로 게시된 요청 수 시각들 사이의 간격을 본다.
            rows = [(-240, 100), (-180, 100)]
            rows.extend((t, n) for t, n in ((-120, high), (-60, prev)) if n is not None)
            rows.append((0, count))
            recent = [(count, errors, healthy), (prev, None, 8), (high, None, 8)]
            self.assertEqual(d.signals(recent)[0], predicate(rows, elb5xx=errors, healthy=healthy), recent)

    def test_template_changes_are_detected_before_regeneration(self):
        for name, field, value in (("HostGroup", "DesiredCapacity", "2"), ("ScaleInAlarm", "EvaluationPeriods", 10),
                                   ("DemandDropAlarm", "ActionsEnabled", False), ("ScaleOutAlarm", "Threshold", 500),
                                   ("ScaleOutAlarm", "EvaluationPeriods", 5), ("QuietAlarm", "Threshold", 4),
                                   ("QuietAlarm", "AlarmActions", [{"Ref": "ScaleOut"}]),
                                   ("SurgeAlarm", "Threshold", 6000), ("SurgeAlarm", "AlarmActions", [{"Ref": "ScaleIn"}]),
                                   ("HealthyFloorAlarm", "AlarmActions", [{"Ref": "ScaleIn"}])):
            doc = d.kit.load_template((d.dr.ROOT / "exam/template.yaml").read_text(encoding="utf-8"))
            doc["Resources"][name]["Properties"][field] = value
            with patch.object(d.kit, "load_template", return_value=doc):
                with self.assertRaises(ValueError):
                    d.validate_template()

    def test_missing_and_measured_zero_are_distinct(self):
        rows = [(0, 5000), (60, 0), (120, 100), (180, 100)]
        self.assertEqual(d.first_actions(rows)[d.CURRENT], 180)
        gap = d.first_actions(rows, {60: d.Reading(None)})
        self.assertEqual(gap, {d.CURRENT: None, d.EXTRA: 240, d.CONFIRM: 240})
        self.assertIsNone(d.first_actions(rows, {60: d.Reading(None)}, slots=3)[d.EXTRA])

    def test_late_metrics_do_not_retract_an_issued_command(self):
        rows = [(0, 5000), (60, 100), (120, 100)]
        for delay, expected in ((60, None), (61, 120), (120, 120)):
            updates = {60: d.Reading(100, 100, error_delay=delay), 120: d.Reading(100, healthy=None)}
            self.assertEqual(d.first_actions(rows, updates)[d.CURRENT], expected)
        for delay, expected in ((60, 120), (61, 180), (120, 180), (121, None)):
            changes = {60: d.Reading(100, request_delay=delay)}
            self.assertEqual(d.first_actions(rows, changes)[d.CURRENT], expected)
        # 이전 분의 오류가 뒤늦게 보이면 두 번 확인하는 후보는 보류한다.
        updates = {60: d.Reading(100, 100, error_delay=90)}
        alarms = d.first_actions(rows, updates)
        self.assertEqual(alarms[d.CURRENT], 120)
        self.assertIsNone(alarms[d.CONFIRM])

    def test_independent_long_alarm_and_incomplete_history(self):
        rows = [(60 * i, 100) for i in range(1, 21)]
        unhealthy = {t: d.Reading(100, errors=900, healthy=0) for t, _ in rows}
        self.assertEqual(set(d.first_actions(rows, unhealthy).values()), {1260})
        self.assertEqual(set(d.first_actions(rows, {600: d.Reading(None)}).values()), {None})
        self.assertEqual(set(d.first_actions(rows[:-1]).values()), {None})

    def test_false_positive_counterexamples(self):
        cases = d.fault_cases()
        for name in ("unrouted_errors", "zero", "one_healthy", "missing_health"):
            self.assertEqual(set(cases[name].values()), {None})
        self.assertEqual(cases["delayed_errors"][d.CURRENT], 120)
        self.assertIsNone(cases["single_underreport"][d.CONFIRM])
        self.assertIsNone(cases["missing_then_two_underreports"][d.CURRENT])
        self.assertEqual(cases["missing_then_two_underreports"][d.EXTRA], 240)

    def test_invalid_assumptions(self):
        for kwargs in (dict(requests=1, error_delay=-1), dict(requests=-1), dict(requests=100, healthy=True)):
            with self.assertRaises(ValueError):
                d.Reading(**kwargs)
        for kwargs in (dict(slots=1), dict(lag=-1), dict(changes={60: d.Reading(1)})):
            with self.assertRaises(ValueError):
                d.first_actions([(0, 1)], **kwargs)
        with self.assertRaises(ValueError):
            d.first_actions([(0, 1), (120, 100)])
        with self.assertRaises(ValueError):
            d.idle(drain=-1)


class CostTests(unittest.TestCase):
    def test_matches_independent_scale_in_and_cost_estimates(self):
        for gaps in ((), (-1,), (0,), (-2, -1), (-1, 0), (0, 1), (-2, 2)):
            costs = []
            for phase in range(60):
                rows = d.sr.minutes(phase, 0)
                missing = [d.dr.first_low(rows) + offset * 60 for offset in gaps]
                schedule = d.sr.schedule(d.sr.GUARD_RULE, d.sr.Clock(phase=phase), missing_ends=missing)
                result = d.first_actions(rows, {t: d.Reading(None) for t in missing})
                self.assertEqual(result[d.CURRENT], schedule.actions[0][0] if schedule.actions else None)
                costs.extend(schedule.prices(meter)[1] for meter in range(d.sr.METER))
            case = d.idle(gaps)[d.CURRENT]
            self.assertEqual(case["mean_usd_per_min"], round(sum(costs) / len(costs), 7))
            self.assertEqual(case["last_180s_usd_per_min"], [round(min(costs), 7), round(max(costs), 7)])

    def test_transition_and_measurement_delays(self):
        normal, missed = d.idle(), d.idle((-1, 0))
        self.assertEqual(normal[d.CURRENT]["release_after_idle_s"], [150, 209])
        self.assertEqual(normal[d.CURRENT], normal[d.EXTRA])
        self.assertGreater(normal[d.CURRENT]["mean_sustainability"], normal[d.CONFIRM]["mean_sustainability"])
        self.assertEqual(missed[d.CURRENT]["no_shrink"], 60)
        self.assertEqual(missed[d.EXTRA]["no_shrink"], 0)
        self.assertEqual(d.idle((0,), request_delay=90)[d.CURRENT]["release_after_idle_s"], [210, 269])
        self.assertEqual(d.idle((0,), request_delay=130)[d.CURRENT]["no_shrink"], 60)
        self.assertEqual(d.idle((0, 1), healthy=None)[d.CURRENT]["no_shrink"], 60)
        self.assertEqual(d.idle((0, 1), errors=100)[d.CURRENT]["no_shrink"], 60)
        self.assertEqual(d.idle((0, 1), errors=100, error_delay=90)[d.CURRENT], normal[d.CURRENT])

    def test_short_failures_do_not_reduce_capacity_before_idle(self):
        result = d.early()
        self.assertEqual(result["planned"]["trials"], 180)
        self.assertEqual(result["loss_12s"]["trials"], 41_760)
        for scenario in result.values():
            self.assertFalse(any(scenario[name] for name in d.POLICIES))


if __name__ == "__main__":
    unittest.main()
