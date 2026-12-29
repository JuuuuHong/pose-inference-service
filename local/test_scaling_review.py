"""실제 분 경계가 아닌 시각에 시작해도 확장 신호·복구·계량이 일관적인지 확인한다."""
import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import elastic
import scaling_review as sr
from score_frontier import ALB_HOURLY, GPU_HOURLY, Policy, REQUESTS, simulate


class SignalTests(unittest.TestCase):
    def test_complete_aligned_minutes_and_partial_phase(self):
        aligned = sr.minutes(0, 0)
        self.assertEqual(len(aligned), 37)
        self.assertEqual(sum(n for _, n in aligned), REQUESTS + 800)
        self.assertEqual([n for _, n in aligned[:8]], [100] * 7 + [1000])
        early = dict(sr.minutes(50, 0))
        late = dict(sr.minutes(51, 0))
        self.assertEqual(early[430], 250)
        self.assertEqual(late[429], 235)

    def test_alarm_lag_and_worst_start_offset(self):
        rule = sr.RULES["early3"]
        fast = sr.schedule(rule, sr.Clock(phase=50, boot=420))
        slow = sr.schedule(rule, sr.Clock(phase=51, boot=420))
        self.assertEqual(fast.actions[0], (490, 8, "expand"))
        self.assertEqual(slow.actions[0], (549, 8, "expand"))
        self.assertEqual(fast.available(sr.BEGIN["3"]), 8)
        self.assertEqual(slow.available(sr.BEGIN["3"]), 3)
        self.assertEqual(slow.available(969), 8)

    def test_monitoring_during_startup_and_cooldown(self):
        clock = sr.Clock(probes=180, boot=420)
        current = sr.schedule(sr.OLD_RULE, clock)
        self.assertEqual(current.actions[:2], ((480, 2, "low"), (600, 8, "expand")))
        self.assertEqual(current.available(960), 2)
        self.assertEqual(current.available(1020), 8)
        safe = sr.schedule(sr.RULES["guard8"], clock)
        self.assertEqual(safe.actions, ((1980, 2, "drop"),))
        self.assertEqual(safe.available(960), 8)

    def test_guard_does_not_drop_before_idle_across_phases(self):
        for phase in range(60):
            for probes in (0, 120, 180, 600):
                plan = sr.schedule(sr.RULES["guard8"], sr.Clock(phase=phase, probes=probes))
                if not probes:
                    self.assertEqual(plan, sr.schedule(sr.OLD_RULE, sr.Clock(phase=phase)))
                self.assertEqual(len(plan.actions), 1)
                change = plan.actions[0]
                self.assertGreaterEqual(change[0], sr.IDLE + 120)
                self.assertLessEqual(change[0], sr.IDLE + 179)
                self.assertEqual(change[1:], (2, "drop"))

    def test_startup_lag_is_not_new_capacity_boot_time(self):
        plan = sr.schedule(sr.RULES["early3"], sr.Clock(skew=180, boot=300))
        self.assertEqual([plan.available(t) for t in (0, 179, 180, 540, 839, 840)], [1, 1, 3, 3, 3, 8])
        self.assertEqual(plan.ready[-1], (1980, 2))

    def test_envelope_counts_all_minute_and_meter_offsets(self):
        data = sr.envelope()
        slow, fast = sorted((r for r in data["expansion"] if r["delay"] == 60),
                            key=lambda r: -r["threshold"])
        self.assertEqual(slow["boot_allowance_s"], [394, 453])
        self.assertEqual(fast["boot_allowance_s"], [411, 470])
        self.assertEqual(slow["ready_by_stage3_out_of_60"][420], 34)
        self.assertEqual(fast["ready_by_stage3_out_of_60"][420], 51)
        idle = next(r for r in data["idle"] if (r["delay"], r["drain"]) == (60, 30))
        self.assertEqual(idle["release_after_idle_s"], [150, 209])
        self.assertEqual(idle["full_savings_out_of_900"], 570)
        startup = {(r["name"], r["probes"]): r for r in data["startup"]}
        self.assertEqual(startup["old8", 120]["early_scale_in_out_of_60"], 6)
        self.assertEqual(startup["old8", 180]["early_scale_in_out_of_60"], 60)
        self.assertEqual(startup["guard8", 600]["late_at_stage3_out_of_60_by_boot"][600], 0)
        self.assertEqual([r["no_shrink_out_of_60"] for r in data["idle_gaps"]], [0, 60, 60, 0])

    def test_missed_drop_cannot_be_saved_by_twenty_minute_idle_alarm(self):
        plan = sr.schedule(sr.GUARD_RULE, sr.Clock(), missing_ends=(sr.IDLE + 60,))
        self.assertEqual(plan.actions, ())
        self.assertAlmostEqual(plan.prices()[1], (GPU_HOURLY * 8 + ALB_HOURLY) / 60)

    def test_routing_outage_does_not_shrink_at_the_peak(self):
        for observation in ((100, 9900, 8), (100, 100, 7), (100, None, 1), (100, None, None), (None, 2, 8)):
            with self.subTest(observation=observation):
                plan = sr.schedule(sr.GUARD_RULE, sr.Clock(), alb_reports={sr.BEGIN["4"]: observation})
                self.assertEqual(plan.actions, ((sr.IDLE + 120, 2, "drop"),))
                self.assertEqual(plan.available(sr.BEGIN["5"]), 8)

    def test_missing_routing_metric_breaks_history_but_a_measured_zero_does_not(self):
        first = sr.IDLE + 60
        missing = sr.schedule(sr.GUARD_RULE, sr.Clock(), alb_reports={first: (None, 100, 8)})
        zero = sr.schedule(sr.GUARD_RULE, sr.Clock(), alb_reports={first: (0, 100, 8)})
        self.assertEqual(missing.actions, ())
        self.assertEqual(zero.actions, ((sr.IDLE + 180, 2, "drop"),))

    def test_bad_scheduling_values_and_incoherent_fault(self):
        for kwargs in (dict(phase=60), dict(delay=-1), dict(boot=1.5), dict(meter=15),
                       dict(probes=601), dict(skew=False)):
            with self.assertRaises(ValueError):
                sr.Clock(**kwargs)
        for kwargs in (dict(initial=1), dict(expand=200), dict(low_periods=0), dict(drop=1)):
            with self.assertRaises(ValueError):
                sr.Rule(**kwargs)
        plan = sr.schedule(sr.Rule(), sr.Clock())
        with self.assertRaises(ValueError):
            sr.replay(plan, "fixed4", "1", exclusion=13, replacement=12)


class MeteringTests(unittest.TestCase):
    def test_absent_error_metric_costs_no_more_than_explicit_zero(self):
        for phase in range(60):
            clock = sr.Clock(phase=phase)
            first = next(t for t, n in sr.minutes(phase, 0) if t > sr.IDLE and 0 < n < 200)
            absent = sr.schedule(sr.GUARD_RULE, clock, alb_reports={first: (100, None, 2)})
            zero = sr.schedule(sr.GUARD_RULE, clock, alb_reports={first: (100, 0, 2)})
            self.assertEqual(absent, zero)
            self.assertEqual(absent.actions, ((first + clock.delay, 2, "drop"),))

    def test_cost_of_waiting_for_healthy_evidence(self):
        first = sr.IDLE + 60
        reports = {first: (100, None, None)}
        delayed = sr.schedule(sr.GUARD_RULE, sr.Clock(), alb_reports=reports)
        self.assertEqual(delayed.actions, ((sr.IDLE + 180, 2, "drop"),))
        self.assertAlmostEqual(delayed.prices()[1], (GPU_HOURLY * 3 + ALB_HOURLY) / 60)
        reports[first + 60] = (100, 100, 2)
        blocked = sr.schedule(sr.GUARD_RULE, sr.Clock(), alb_reports=reports)
        self.assertEqual(blocked.actions, ())
        self.assertEqual(delayed.prices()[0], blocked.prices()[0])
        self.assertAlmostEqual(blocked.prices()[1], (GPU_HOURLY * 8 + ALB_HOURLY) / 60)

    def test_full_occupancy_and_idle_cost(self):
        plan = sr.schedule(sr.Rule(), sr.Clock())
        active, idle = plan.prices()
        self.assertAlmostEqual(active, (8 * GPU_HOURLY + ALB_HOURLY) * 1740 / 3600)
        self.assertAlmostEqual(idle, (2 * GPU_HOURLY + ALB_HOURLY) / 60)
        early = sr.schedule(sr.RULES["early3"], sr.Clock())
        self.assertAlmostEqual(active - early.prices()[0], 5 * GPU_HOURLY * 420 / 3600)
        self.assertEqual(early.prices()[1], idle)

    def test_crossing_release_uses_only_last_180_seconds(self):
        plan = sr.schedule(sr.Rule(), sr.Clock(phase=1))
        self.assertEqual(plan.actions[-1], (2039, 2, "drop"))
        self.assertAlmostEqual(plan.prices(0)[1], (3 * GPU_HOURLY + ALB_HOURLY) / 60)
        self.assertAlmostEqual(plan.prices(14)[1], (2.5 * GPU_HOURLY + ALB_HOURLY) / 60)

    def test_meter_integration_equals_explicit_sampling(self):
        for name in ("old8", "early2", "early7", "demand2"):
            for phase in (0, 1, 34, 51, 59):
                plan = sr.schedule(sr.RULES[name], sr.Clock(phase=phase, probes=240, drain=46))
                for offset in range(15):
                    for a, b in ((120, 1860), (2040, 2220)):
                        samples = sum(launch <= at < release for launch, release in plan.charges
                                      for at in range(a + offset, b, 15))
                        price = (GPU_HOURLY * samples * 15 + ALB_HOURLY * (b - a)) / 3600
                        self.assertAlmostEqual(plan.cost(a, b, offset), price)


class ReplayTests(unittest.TestCase):
    def test_partial_startup_can_lose_every_request_to_first_host(self):
        plan = sr.schedule(sr.Rule(), sr.Clock(skew=180))
        result = sr.replay(plan, "reference", "1", exclusion=12)
        self.assertEqual(result["stage_success"]["1"], .8)
        self.assertEqual(result["last_bad_s"], 60)
        self.assertEqual(result["correct"] + result["wrong"] + result["failed"], REQUESTS)

    def test_original_calendar_matches_fixed_capacity_replay(self):
        plan = sr.schedule(sr.Rule(), sr.Clock(delay=0, drain=0))
        result = sr.replay(plan, "reference", "3")
        reference = simulate(Policy(batch=1), {1: 500}, {1: 0}, 1, "3")
        self.assertEqual(result["score"], reference["conservative_total"])
        self.assertEqual(result["failed"], reference["failed"])
        self.assertEqual(result["last_bad_s"], reference["last_bad_window_end_s"])

    def test_first_failing_fault_cannot_hide_behind_mean(self):
        a = dict(fault="1", fault_at_s=0, score=60, stability=15, last_bad_s=30,
                 stage_success={"1": 1}, censored=False)
        b = dict(a, score=61, stage_success={"1": .99})
        baseline = dict(by_fault=[a], scored_usd=1)
        score = sr.comparison(baseline, dict(by_fault=[b], scored_usd=.9))
        self.assertFalse(score["no_regression"])
        self.assertEqual(score["fault_success_delta_pp"], [-1])
        self.assertTrue(sr.comparison(baseline, baseline)["no_regression"])

    def test_template_policy_and_runtime_topology(self):
        for key in ("old8", "guard8", "demand2", "early3"):
            text, result = sr.verify_template(sr.RULES[key])
            self.assertEqual((result["security"], result["operations"], result["gpu_max"]), (10, 5, 8))
            self.assertTrue(result["fleet"]["healthy_floor_alarm"])
            self.assertAlmostEqual(result["precheck_62min_usd"], 8.19898)
            resources = sr.kit.load_template(text)["Resources"]
            self.assertEqual(int(resources["HostGroup"]["Properties"]["DesiredCapacity"]), sr.RULES[key].initial)
            self.assertEqual("DemandDropAlarm" in resources, sr.RULES[key].drop)
            # 호스트 신호로 먼저 늘리고 줄이는 경보 둘은 급감 경보와 한 묶음이다.
            self.assertEqual({name in resources for name in ("QuietAlarm", "SurgeAlarm")}, {sr.RULES[key].drop})
            self.assertEqual(resources["ScaleOutAlarm"]["Properties"]["Threshold"], sr.RULES[key].expand)
            self.assertEqual(resources["ScaleInAlarm"]["Properties"]["EvaluationPeriods"], sr.RULES[key].low_periods)

    def test_candidates_that_start_with_five_to_seven_hosts_watch_requests_only(self):
        """확대 경보는 다섯 대분의 신호가 오면 이미 늘린 뒤로 보고 쉰다. 그 수로 시작하는 후보는 그 경보로 늘지 못한다."""
        self.assertEqual(sr.GROWN, elastic.GROWN_HOSTS)
        for n in range(2, 9):
            rule = replace(sr.GUARD_RULE, initial=n)
            resources = sr.kit.load_template(sr.verify_template(rule)[0])["Resources"]
            out = resources["ScaleOutAlarm"]["Properties"]
            # 처음 대수가 1분에 보내는 신호(대당 12개)로 본 확대 경보의 값. 0이면 요청이 늘어도 울리지 않는다.
            rested = elastic.surge(1000, 12 * n) == 0
            with self.subTest(initial=n):
                self.assertEqual(rested, n >= 5)
                if rested and n < 8:
                    self.assertFalse({"QuietAlarm", "SurgeAlarm"} & set(resources))
                    self.assertEqual(out, dict(
                        AlarmName=out["AlarmName"], **sr.ALB_METRIC, Statistic="Sum", Period=60, EvaluationPeriods=1,
                        ComparisonOperator="GreaterThanOrEqualToThreshold", Threshold=rule.expand,
                        TreatMissingData="notBreaching", AlarmActions=[{"Ref": "ScaleOut"}]))
                else:
                    # 8대로 시작하면 늘릴 일이 없고, 2대로 줄인 뒤에는 신호가 두 대분이라 다시 울린다.
                    sr._check_out(out)
                    sr._check_quiet(resources["QuietAlarm"]["Properties"])
                    sr._check_surge(resources["SurgeAlarm"]["Properties"], elastic.SCALE_OUT)
                self.assertEqual(int(resources["HostGroup"]["Properties"]["DesiredCapacity"]), n)

    def test_historical_and_guard_settings_are_explicit(self):
        self.assertEqual(sr.OLD_RULE, sr.Rule(initial=8, expand=500, low_periods=10))
        self.assertEqual(sr.GUARD_RULE, sr.Rule(initial=8, expand=250, low_periods=20))

    def test_changed_alarm_would_invalidate_experiment(self):
        text, _ = sr.verify_template(sr.GUARD_RULE)
        alarm = sr.kit.load_template(text)["Resources"]["DemandDropAlarm"]["Properties"]
        with self.assertRaises(ValueError):
            sr._check_drop(dict(alarm, AlarmActions=[{"Ref": "ScaleOut"}]))
        for identifier in ("healthy", "elb5xx"):
            with self.assertRaises(ValueError):
                sr._check_drop(dict(alarm, Metrics=[m for m in alarm["Metrics"] if m["Id"] != identifier]))
        for identifier, path, change in (
                ("healthy", ["Stat"], "Maximum"),
                ("healthy", ["Metric", "Dimensions"], sr.ALB_METRIC["Dimensions"]),
                ("elb5xx", ["Metric", "MetricName"], "HTTPCode_Target_5XX_Count"),
                ("elb5xx", ["Period"], 300)):
            changed = deepcopy(alarm)
            metric = next(m["MetricStat"] for m in changed["Metrics"] if m["Id"] == identifier)
            for k in path[:-1]:
                metric = metric[k]
            metric[path[-1]] = change
            with self.assertRaises(ValueError):
                sr._check_drop(changed)
        alarm["Metrics"][-1]["Expression"] = "IF(requests < 200, 1, 0)"
        with self.assertRaises(ValueError):
            sr._check_drop(alarm)

    def test_changed_signal_alarms_would_invalidate_experiment(self):
        text = (sr.ROOT / "exam/template.yaml").read_text(encoding="utf-8")
        resources = sr.kit.load_template(text)["Resources"]
        out, quiet, surge = (resources[name]["Properties"] for name in ("ScaleOutAlarm", "QuietAlarm", "SurgeAlarm"))
        sr._check_out(out)
        sr._check_quiet(quiet)
        sr._check_surge(surge, out["Threshold"])
        # 여러 분을 보면 혼잡이 끝난 뒤에도 앞의 분 때문에 울려 있어, 신호가 없을 때 줄인 대수를 되돌린다.
        for key, value in (("AlarmActions", [{"Ref": "ScaleIn"}]), ("EvaluationPeriods", 5), ("EvaluationPeriods", 2),
                           ("DatapointsToAlarm", 2),
                           ("TreatMissingData", "breaching"), ("ActionsEnabled", False), ("Period", 60),
                           ("ComparisonOperator", "GreaterThanThreshold")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                sr._check_out(dict(out, **{key: value}))
        # 조건에 신호가 섞이면, 신호만 먼저 도착한 분에 값 0이 생겨 요청 수가 나온 분을 가린다.
        # Quiet이 하나라도 있는 분까지 쉬게 하면, 2대로 줄인 뒤 매분 잠깐씩 몰리는 부하에 다시 늘리지 못한다.
        for identifier, change in (("rested", "IF(beats >= 48, 1, 0)"), ("rested", "IF(beats >= 60, 1, 0)"),
                                   ("rested", "IF(((requests * 0) + beats) >= 48, 1, 0)"),
                                   ("rested", "IF((((requests * 0) + beats) >= 60) OR (((requests * 0) + calm) > 0), 1, 0)"),
                                   ("surge", "requests - (requests * rested)"), ("surge", "requests"),
                                   ("surge", "IF((requests > 0) AND (rested == 0), requests, 0)"),
                                   ("surge", "IF(rested, 0, requests)")):
            changed = deepcopy(out)
            next(m for m in changed["Metrics"] if m["Id"] == identifier)["Expression"] = change
            with self.subTest(identifier=identifier, change=change), self.assertRaises(ValueError):
                sr._check_out(changed)
        for identifier, path, change in (
                ("beats", ["Stat"], "Sum"), ("beats", ["Stat"], "Maximum"), ("beats", ["Metric", "MetricName"], "Arrivals"),
                ("beats", ["Metric", "Namespace"], "exam-inference"), ("beats", ["Period"], 10),
                ("beats", ["Metric", "Dimensions"], []), ("requests", ["Period"], 300),
                ("requests", ["Metric", "MetricName"], "ActiveConnectionCount")):
            changed = deepcopy(out)
            metric = next(m["MetricStat"] for m in changed["Metrics"] if m["Id"] == identifier)
            for k in path[:-1]:
                metric = metric[k]
            metric[path[-1]] = change
            with self.subTest(identifier=identifier, path=path), self.assertRaises(ValueError):
                sr._check_out(changed)
        # 쓰지 않는 지표가 끼어 있어도 안 된다.
        spare = dict(next(m for m in out["Metrics"] if m["Id"] == "beats"), Id="calm")
        with self.assertRaises(ValueError):
            sr._check_out(dict(out, Metrics=out["Metrics"] + [spare]))
        for identifier in ("beats", "rested"):
            with self.subTest(dropped=identifier), self.assertRaises(ValueError):
                sr._check_out(dict(out, Metrics=[m for m in out["Metrics"] if m["Id"] != identifier]))
        with self.assertRaises(ValueError):
            sr._check_out(dict(out, Metrics=[dict(m, ReturnData=True) for m in out["Metrics"]]))
        # 두 대의 합(4)으로도 울리면 줄인 뒤에도 풀리지 않고, 요청 수 지표처럼 1분 단위로 보면 빨리 줄일 수 없다.
        # 세 대(6)나 다섯 대(10)로 울리면 확대 경보가 쉬는 기준(다섯 대분의 신호)과 여유가 없다.
        for key, value in (("Threshold", 4), ("Threshold", 6), ("Threshold", 10), ("Period", 60), ("EvaluationPeriods", 1),
                           ("DatapointsToAlarm", 6),
                           ("Statistic", "Average"), ("AlarmActions", [{"Ref": "ScaleOut"}]),
                           ("Namespace", "exam-inference"), ("MetricName", "Arrivals"), ("Dimensions", []),
                           ("TreatMissingData", "breaching"), ("ActionsEnabled", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                sr._check_quiet(dict(quiet, **{key: value}))
        # 기준은 확대 경보와 같은 속도여야 한다. 네 구간 넘게 보면 줄인 뒤에도 울려 있어 대수를 되돌린다.
        for key, value in (("Threshold", 250), ("Threshold", 6000), ("Period", 60), ("EvaluationPeriods", 1),
                           ("EvaluationPeriods", 6), ("DatapointsToAlarm", 3), ("Statistic", "Average"),
                           ("Statistic", "SampleCount"), ("AlarmActions", [{"Ref": "ScaleIn"}]), ("MetricName", "Quiet"),
                           ("Namespace", "exam-inference"), ("Dimensions", []), ("TreatMissingData", "breaching"),
                           ("ActionsEnabled", False)):
            with self.subTest(surge=key), self.assertRaises(ValueError):
                sr._check_surge(dict(surge, **{key: value}), out["Threshold"])
        with self.assertRaises(ValueError):
            sr._check_surge(surge, 250)
        # 세 경보는 같은 호스트가 보낸 신호를 본다.
        self.assertEqual([surge[key] for key in ("Namespace", "Dimensions")], [quiet[key] for key in ("Namespace", "Dimensions")])
        signal = {key: quiet[key] for key in ("Namespace", "MetricName", "Dimensions")}
        self.assertEqual([m["MetricStat"]["Metric"] for m in out["Metrics"] if m["Id"] == "beats"], [signal])

    def test_summary_rejects_mixed_baselines_and_wrong_request_counts(self):
        def sample(plan, profile, fault, *options):
            return dict(fault=fault, fault_at_s=0, score=60, stability=15, last_bad_s=10, censored=False,
                        correct=REQUESTS, wrong=0, failed=0, stage_success={fault: 1})

        with patch.object(sr, "replay", side_effect=sample):
            result = sr.run_suite("nominal", "fixed4", sr.RULES)
        sr.audit_report(result, "fixed4", "nominal")
        with self.assertRaises(ValueError):
            sr.audit_report(dict(result, baseline_rule={}), "fixed4", "nominal")
        result["cases"]["guard8"]["by_fault"][-1]["correct"] -= 1
        with self.assertRaises(ValueError):
            sr.audit_report(result, "fixed4", "nominal")


if __name__ == "__main__":
    unittest.main()
