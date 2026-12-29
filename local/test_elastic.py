"""과금·준비 시점 분리, 템플릿 연동, 점수 상한을 확인한다."""
import unittest

from elastic import CapacityPlan, scale_out
from simulate import score_limits


class ScalingTest(unittest.TestCase):
    def test_drop_rejects_unrouted_errors_and_missing_health(self):
        for count, errors, healthy, expected in (
                (100, None, 2, 2), (100, 99, 7, 2), (100, 100, 8, 8), (100, 9900, 8, 8),
                (100, None, 1, 8), (100, None, None, 8), (None, 1, 8, 8)):
            with self.subTest(count=count, errors=errors, healthy=healthy):
                plan = CapacityPlan(2, 8, 300, reserve=True)
                plan.minute(60, 10000)
                plan.minute(120, count, elb5xx=errors, healthy=healthy)
                self.assertEqual(plan.billed, expected)
                plan.minute(180, 100, elb5xx=None, healthy=2)
                # 요청 지표가 아예 없을 때만 고부하의 연속 기록이 끊긴다.
                self.assertEqual(plan.billed, 8 if count is None else 2)

    def test_candidate_floor_matches_its_scale_in_policy(self):
        from candidate import candidate
        from policy_kit.template_check import load_template
        for minimum in (2, 4, 7):
            source, _, _ = candidate(reserve=True, minimum=minimum)
            resources = load_template(source)["Resources"]
            metrics = resources["DemandDropAlarm"]["Properties"]["Metrics"]
            self.assertEqual([m["Id"] for m in metrics], ["requests", "elb5xx", "healthy", "previous", "drop"])
            self.assertEqual(resources["ScaleIn"]["Properties"]["ScalingAdjustment"], minimum)
            self.assertIn(f"(healthy >= {minimum})", metrics[-1]["Expression"])
            plan = CapacityPlan(minimum, 8, 300, reserve=True)
            plan.minute(60, 5000)
            plan.minute(120, 199, healthy=minimum - 1)
            self.assertEqual(plan.billed, 8)
            plan.minute(180, 199, healthy=minimum)
            self.assertEqual(plan.billed, minimum)

    def test_mixed_minute_at_demand_drop(self):
        # 고부하에서 저부하로 바뀐 시점이 1분 구간 중 어디에 있어도 축소해야 한다.
        for mixed in (100, 199, 200, 700, 1000, 1001, 180050, 360000):
            with self.subTest(mixed=mixed):
                plan = CapacityPlan(2, 8, 300, reserve=True)
                plan.minute(60, 360000)
                plan.minute(120, mixed)
                self.assertEqual(plan.available(120), 2 if mixed < 200 else 8)
                plan.minute(180, 100)
                self.assertEqual(plan.available(180), 2)

    def test_expired_peak_cannot_trigger_scale_in(self):
        for readings in ([(60, 360000), (180, 700), (240, 100)],
                         [(60, 360000), (120, 700), (240, 100)],
                         [(60, 360000), (120, 700), (180, 700), (240, 100)],
                         [(60, 1000), (120, 200), (180, 100)]):
            with self.subTest(readings=readings):
                plan = CapacityPlan(2, 8, 300, reserve=True)
                for now, count in readings:
                    plan.minute(now, count)
                self.assertEqual(plan.billed, 8)

    def test_short_scale_in_is_not_triggered_by_startup_or_idle_noise(self):
        for previous, current, expected in ((60, 5, 8), (1000, 90, 8), (4999, 1, 8), (5000, 1, 2),
                                            (5000, 199, 2), (5000, 200, 8), (360000, 0, 8)):
            with self.subTest(previous=previous, current=current):
                plan = CapacityPlan(2, 8, 300, reserve=True)
                plan.minute(60, previous)
                plan.minute(120, current)
                self.assertEqual(plan.available(120), expected)

    def test_each_millisecond_of_a_mixed_minute(self):
        # 첫 구간에서 정상적으로 확장한 뒤 분당 36만 건에서 100건으로 떨어지는 경우다.
        missed = 0
        for high_ms in range(60000):
            mixed = round(100 + (360000 - 100) * high_ms / 60000)
            plan = CapacityPlan(2, 8, 300, reserve=True)
            for t, requests in ((60, 360000), (120, mixed), (180, 100)):
                plan.minute(t, requests)
            self.assertEqual(plan.billed, 2)
            # 이전의 한 분만 보는 규칙은 혼합 분에서 축소하거나, 바로 다음 분에 축소해야 한다.
            if not (mixed < 200 or mixed > 10 * 100):
                missed += 1
        self.assertEqual(missed, 134)

    def test_warmup_and_two_low_periods(self):
        plan = CapacityPlan(2, 8, 180)
        plan.minute(60, 249)
        self.assertEqual(plan.billed, 2)
        plan.minute(120, 250)
        self.assertEqual(plan.billed, 8)
        plan.minute(180, 500)
        self.assertEqual(plan.available(299), 2)
        self.assertEqual(plan.available(300), 8)
        plan.minute(360, 199)
        self.assertEqual(plan.available(360), 8)
        plan.minute(420, 199)
        self.assertEqual((plan.available(420), plan.billed), (2, 2))

    def test_initial_probes_and_low_traffic_do_not_exhaust_reserve(self):
        plan = CapacityPlan(2, 8, 300, reserve=True)
        for minute in range(1, 20):
            plan.minute(minute * 60, 6 if minute <= 10 else 100)
            self.assertEqual(plan.billed, 8)
        plan.minute(1200, 100)
        self.assertEqual(plan.billed, 2)
        plan.minute(1260, 250)
        self.assertEqual(plan.billed, 8)
        self.assertEqual(plan.available(1559), 2)
        self.assertEqual(plan.available(1560), 8)

    def test_optimistic_bound(self):
        limits = score_limits(7.9345 * 29 / 60, 7.9345 / 60, 2359500)
        self.assertEqual(limits["total_if_latency_full_marks"], 94.69)
        self.assertLess(limits["uncapped_latency_geomean_ms_for_100"], .04)

    def test_scale_out_has_a_step_for_any_average(self):
        """단계는 최근 값들의 평균으로 고른다. 세 구간 중 하나만 기준을 넘어 울려 평균이 기준에 못 미쳐도 늘려야 한다."""
        for gap in (-1000, -84.7, 0, 1, 90_000):
            sizes = {step["ScalingAdjustment"] for step in scale_out(8)["StepAdjustments"]
                     if step.get("MetricIntervalLowerBound", gap) <= gap <= step.get("MetricIntervalUpperBound", gap)}
            self.assertEqual(sizes, {8}, gap)

    def test_custom_template_keeps_images_out_of_reference(self):
        from candidate import candidate
        from policy_kit.template_check import load_template
        source, images, report = candidate("ghcr.io/example/pose:fixture", "fp16")
        self.assertEqual(list(images), ["Pose"])
        self.assertEqual((report.gpu_max, report.security_points, report.ops_points), (8, 10, 5))
        resources = load_template(source)["Resources"]
        service = resources["Service"]["Properties"]
        self.assertNotIn("DesiredCount", service)
        self.assertEqual(service["SchedulingStrategy"], "DAEMON")
        self.assertEqual(resources["ScaleOut"]["Properties"]["StepAdjustments"],
                         [{"MetricIntervalUpperBound": 0, "ScalingAdjustment": 8},
                          {"MetricIntervalLowerBound": 0, "ScalingAdjustment": 8}])
        self.assertEqual(resources["ScaleIn"]["Properties"]["ScalingAdjustment"], 2)
        self.assertEqual(candidate()[1], {})
