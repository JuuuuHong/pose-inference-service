"""독립 계량, 실제 제출 수식, 장애 시각 경계와 지연된 명령으로 축소 모형을 검증한다."""
from collections import Counter
from itertools import combinations
import json
import unittest
from unittest.mock import patch

import demand_review as d
import idle_safety as s
import scaling_review as sr


def at(trace, when):
    return next(row for row in trace["decisions"] if row["at"] == when)


class TimingTests(unittest.TestCase):
    def test_original_actions_and_all_meter_samples(self):
        # 목표 대수를 추가하지 않은 기존 schedule 및 first_actions와 시간·비용을 개별 대조한다.
        for delay, drain in ((0, 15), (60, 30), (120, 60)):
            for phase in range(60):
                clock = sr.Clock(phase=phase, delay=delay, drain=drain)
                original = sr.schedule(sr.GUARD_RULE, clock)
                sample = s.trace(s.CURRENT, clock=clock)
                first = d.first_actions(sr.minutes(phase, 0), lag=delay)[d.CURRENT]
                self.assertEqual(sample["actions"], [(first - sr.IDLE, 2)])
                self.assertEqual(sample["actions"], [(t - sr.IDLE, n) for t, n, _ in original.actions])
                self.assertEqual(sample["costs"], tuple(original.prices(i)[1] for i in range(15)))
        expected = d.idle()[d.CURRENT]
        actual = s.sweep(s.CURRENT)
        self.assertEqual({k: actual[k] for k in expected}, expected)

    def test_exact_price_and_rounding(self):
        # 8→3→2 두 번 바뀌며 경계에 정확히 도달했을 때 이미 종료된 대수는 과금하지 않는다.
        t = s.trace(s.TIERS, clock=sr.Clock(drain=0), fault=s.Fault(-30, 0, 60))
        self.assertEqual(t["actions"], [(120, 3), (180, 2)])
        stages = {k: [sr.Window(1, Counter({1000: 1}))] for k in sr.LOAD}
        for index, actual in enumerate(t["costs"]):
            total = sum(3 if sec < 180 else 2 for sec in range(180 + index, 360, 15))
            self.assertAlmostEqual(actual, (total * 15 * .989 + 180 * .0225) / 3600 / 3)
        for count in range(24, 97):
            cost = (count * 15 * .989 + 180 * .0225) / 3600 / 3
            self.assertEqual(s.score(cost), sr.grade(stages, "5", 0, 1, cost)["points"]["sustainability"])

    def test_repeat_invocation_and_overlap(self):
        result = s.trace(s.TIERS, pending=((120, 3),))
        self.assertEqual(sorted(at(result, 120)["orders"]), [2, 3])
        self.assertEqual(result["actions"], [(120, 3)])
        self.assertEqual(at(result, 180)["outcome"], "cooldown")
        # 첫 두 저부하 창 중 첫 번째에 8대 정책이 같이 호출되면 두 번째에 2대가 된다.
        self.assertEqual(s.trace(s.TIERS, pending=((120, 8),))["actions"], [(180, 2)])
        early = s.trace(s.TIERS, pending=((209, 3),))
        late = s.trace(s.TIERS, pending=((210, 3),))
        self.assertEqual(early["terminal"], 2)
        self.assertEqual(late["actions"], [(120, 2), (210, 3)])
        self.assertEqual(at(late, 210)["ready_after"], 2)
        for i, cost in enumerate(late["costs"]):
            slots = sum(2 + (t >= 210) for t in range(180 + i, 360, 15))
            self.assertAlmostEqual(cost, (.989 * slots / 12 + .0225) / 60)

    def test_healthy_cutoffs_and_observation_failures(self):
        for h in (None, *range(9)):
            recent = [(100, None, h), (5000, None, 8)]
            result = [s.target(policy, recent) for policy in s.POLICIES]
            expected = [None, None, None, None] if h is None or h < 2 else (
                [2, None, None, None] if h < 7 else [2, 2, None, 3] if h == 7 else [2] * 4)
            self.assertEqual(result, expected)
        for reading in (d.Reading(None), d.Reading(0), d.Reading(100, errors=100),
                        d.Reading(100, healthy=None), d.Reading(100, health_delay=61)):
            for policy in s.POLICIES:
                self.assertFalse(s.trace(policy, changes={0: reading, 1: reading})["actions"])
        late = d.Reading(100, errors=100, error_delay=61)
        self.assertEqual(s.trace(s.EIGHT, changes={0: late})["actions"], [(120, 2)])
        self.assertEqual(s.trace(s.EIGHT, changes={0: d.Reading(100, healthy=None)})["actions"], [(180, 2)])

    def test_idle_cannot_use_long_alarm_as_fallback(self):
        for policy in s.POLICIES:
            self.assertEqual(s.sweep(policy, changes={0: d.Reading(None)})["no_shrink"], 60)
        # 별도 장기 경보에는 정상 대수 조건이 없다. 강제로 20분 저부하를 넣으면 모든 대안이 우회된다.
        relative = {i: d.Reading(100, errors=100, healthy=0) for i in range(-19, 1)}
        for policy in s.POLICIES:
            self.assertEqual(s.trace(policy, changes=relative)["actions"], [(120, 2)])


class FailureTests(unittest.TestCase):
    def test_all_possible_surviving_slots(self):
        for h in range(9):
            for n in range(2, 9):
                survivors = [sum(slot < h for slot in keep) for keep in combinations(range(8), n)]
                self.assertEqual(s.bounds(h, n), [min(survivors), max(survivors)])

    def test_replacement_order_and_delayed_recovery(self):
        fault = s.Fault(-60, 60, 240)
        current = s.trace(s.CURRENT, fault=fault)
        self.assertEqual(current["below_two_s"], 120)
        self.assertEqual(at(current, 120)["fault_state"], "registered")
        self.assertEqual(at(current, 120)["ready_after"], 1)
        removed = s.trace(s.CURRENT, fault=fault, retain=False)
        self.assertEqual(removed["below_two_s"], 0)
        self.assertEqual(removed["costs"], current["costs"])
        self.assertEqual(s.trace(s.SEVEN, fault=fault), current)
        self.assertEqual(s.trace(s.TIERS, fault=fault)["min_healthy"], 2)
        self.assertEqual(s.trace(s.EIGHT, fault=fault)["min_healthy"], 7)
        self.assertEqual(s.trace(s.TIERS, fault=fault)["terminal"], 3)

    def test_registration_and_deregistration_are_distinct(self):
        pending = s.trace(s.TIERS, fault=s.Fault(-30, 300, 420))
        warming = s.trace(s.TIERS, fault=s.Fault(-30, 0, 420))
        self.assertEqual(pending["actions"], warming["actions"])
        self.assertEqual(at(pending, 120)["fault_state"], "replacing")
        self.assertEqual(at(warming, 120)["fault_state"], "registered")
        early = s.trace(s.TIERS, clock=sr.Clock(delay=0))
        later = s.trace(s.TIERS, clock=sr.Clock(delay=0), deregister=60)
        self.assertEqual(at(early, 120)["observed"], 2)
        self.assertEqual(at(later, 120)["observed"], 8)
        self.assertEqual(at(later, 120)["ready_after"], 2)
        self.assertEqual(early["costs"], later["costs"])

    def test_recovery_on_bucket_boundary_and_cooldown(self):
        r = s.trace(s.TIERS, fault=s.Fault(-30, 0, 60))
        self.assertEqual(at(r, 120)["observed"], 7)
        self.assertEqual(at(r, 120)["ready_after"], 3)
        self.assertEqual(at(r, 180)["observed"], 8)
        self.assertEqual(at(r, 180)["outcome"], "cooldown")
        self.assertEqual(r["terminal"], 3)
        later = s.trace(s.TIERS, fault=s.Fault(-30, 0, 61))
        self.assertEqual(at(later, 180)["observed"], 7)

    def test_stale_minimum_and_post_action_single_failure(self):
        for policy in s.POLICIES:
            stale = s.trace(policy, fault=s.Fault(90, 150, 390))
            self.assertEqual(at(stale, 120)["observed"], 8)
            self.assertEqual(at(stale, 120)["ready_after"], 1)
            self.assertEqual(stale["below_two_s"], 240)
            for retain in (False, True):
                post = s.trace(policy, fault=s.Fault(210, 270, 510), retain=retain)
                self.assertEqual(post["below_two_s"], 150)
        self.assertEqual(s.sweep(s.EIGHT, fault=s.Fault(90, 150, 390))["retained"]["phases_below_two"], 43)

    def test_document_and_cross_policy_report(self):
        result = json.loads(json.dumps(s.report(), allow_nan=False))
        self.assertEqual(result["checked"]["gpu_max"], 8)
        self.assertEqual(result["long_low_alarm_s"], 1260)
        cases = result["cases"]
        normal = cases["normal"]["policies"]
        self.assertEqual({p["mean_sustainability"] for p in normal.values()}, {1.7943})
        affected = cases["ready_after_240"]["policies"]
        self.assertEqual(affected[s.TIERS]["mean_sustainability"], 1.5973)
        self.assertEqual(affected[s.EIGHT]["no_shrink"], 60)
        self.assertEqual(affected[s.CURRENT]["removed_first"]["phases_below_two"], 0)
        self.assertEqual(affected[s.CURRENT]["retained"]["phases_below_two"], 60)
        self.assertEqual(cases["ready_after_60"]["policies"][s.TIERS]["cooldown_conflicts"], 60)
        for recovery, group in result["peak_failure_grid"].items():
            self.assertEqual((group["phase_combinations"], group["meter_combinations"]), (1800, 27000))
            outcomes = group["policies"]
            # 최고 부하에서 발생한 단일 장애가 아직 남아 있는 축소 시각을 독립적으로 센다.
            expected = sum(t + int(recovery) > fire for t in range(-300, 0, 10) for fire in range(120, 180))
            self.assertEqual(outcomes[s.CURRENT]["retained"]["phases_below_two"], expected)
            self.assertEqual(outcomes[s.CURRENT], outcomes[s.SEVEN])
            for name in (s.TIERS, s.EIGHT):
                self.assertEqual(outcomes[name]["retained"]["phases_below_two"], 0)
                self.assertEqual(outcomes[name]["removed_first"]["phases_below_two"], 0)
                self.assertLessEqual(outcomes[name]["mean_sustainability"], outcomes[s.CURRENT]["mean_sustainability"])
        cutoff = result["peak_failure_grid"]["300"]["policies"]
        self.assertEqual(cutoff[s.EIGHT]["terminal"], {"2": 570, "8": 1230})
        self.assertEqual(cutoff[s.TIERS]["terminal"], {"2": 210, "3": 1590})
        with patch.object(sr, "GPU_HOURLY", 2.0), self.assertRaises(ValueError):
            s.validate()

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            s.peak_faults(10)
        for values in ((-60, 5, 1), (1, 0, 60), (360, 360, 400), (True, 2, 20), (1, 2, 3)):
            with self.assertRaises(ValueError):
                s.Fault(*values)
        for kwargs in (dict(deregister=-1), dict(changes={6: d.Reading(0)}), dict(pending=((361, 2),)),
                       dict(retain=0), dict(fault=True), dict(clock=sr.Clock(skew=20))):
            with self.assertRaises(ValueError):
                s.trace(s.CURRENT, **kwargs)
        for pair in ((False, 2), (9, 3), (7, 1), (0, 9)):
            with self.assertRaises(ValueError):
                s.bounds(*pair)


if __name__ == "__main__":
    unittest.main()
