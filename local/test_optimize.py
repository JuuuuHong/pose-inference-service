"""최적화 과정에서 채점과 대기열, 자동 확장 설정이 일치하는지 검사한다."""
import unittest
from unittest.mock import patch

from candidate import ROOT, _reference_form, candidate
from elastic import CapacityPlan, RESERVE_LOW_PERIODS, START
from optimize import safe, upper_bound
from policy_kit.template_check import load_template
from simulate import simulate


class OptimizationTests(unittest.TestCase):
    def test_drop_or_sustained_idle(self):
        plan = CapacityPlan(2, 8, 300, reserve=True)
        for i in range(1, RESERVE_LOW_PERIODS):
            plan.minute(i * 60, 100)
            self.assertEqual(plan.available(i * 60), 8)
        idle = 60 * RESERVE_LOW_PERIODS
        plan.minute(idle, 100)
        self.assertEqual(plan.available(idle), 2)
        plan.minute(idle + 60, 1000)
        self.assertEqual(plan.available(idle + 359), 2)
        self.assertEqual(plan.available(idle + 360), 8)
        plan.minute(idle + 420, 100)
        self.assertEqual(plan.available(idle + 420), 8)
        plan.minute(idle + 480, 9000)
        plan.minute(idle + 540, 150)
        self.assertEqual(plan.available(idle + 540), 2)

    def test_template_matches_runtime(self):
        text, _, _ = candidate("ghcr.io/example/pose:fixture", batch=1, reserve=True, queue=0, profile="both")
        resources = load_template(text)["Resources"]
        self.assertEqual(resources["HostGroup"]["Properties"]["DesiredCapacity"], "8")
        env = resources["Task"]["Properties"]["ContainerDefinitions"][0]["Environment"]
        settings = {v["Name"]: v["Value"] for v in env}
        self.assertEqual(settings["MAX_PENDING_BATCHES"], "0")
        self.assertEqual(settings["MODEL_PROFILE"], "both")
        self.assertIn("DemandDropAlarm", resources)
        with self.assertRaises(ValueError):
            candidate(queue=0)

    def test_profiles_are_only_for_custom_images(self):
        for profile in ("filtered", "compact"):
            text, _, _ = candidate("ghcr.io/example/pose:fixture", profile=profile)
            task = load_template(text)["Resources"]["Task"]["Properties"]["ContainerDefinitions"][0]
            self.assertIn({"Name": "MODEL_PROFILE", "Value": profile}, task["Environment"])
            with self.assertRaises(ValueError):
                candidate(profile=profile)

    def test_skip_rejections_is_equivalent_to_request_replay(self):
        schedule = [("warmup", 100, 60), ("1", 900, 60), ("2", 1100, 60),
                    ("3", 19001, 60), ("4", 100000, 60), ("5", 360000, 10), ("idle", 100, 180)]
        with patch("simulate.STAGES", schedule):
            for args in [(8, 30, 0, "4", 20, 10, 25, 1, 2, 125),
                         (8, 2, 1, "3", 10, 6.5, 40, .992, 2, 90),
                         (1, 1.5, 1, "3", 10, 1, 28, .99, 1, 300)]:
                self.assertEqual(simulate(*args, fast=True), simulate(*args, fast=False))

    def test_censored_recovery_is_not_verified_recovery(self):
        row = dict(boot=300, stage="5", resilience=10, recovery=10, censored=False)
        benchmark = dict(onset=0, scenarios=[row])
        trial = dict(onset=0, scenarios=[dict(row, censored=True)])
        self.assertFalse(safe(trial, benchmark))

    def test_selected_template(self):
        selected = load_template((ROOT / "exam/template.yaml").read_text())
        # 맞춤 이미지를 연결했어도 확장 설정은 같은 기준 이미지 형태에서 비교한다.
        _reference_form(selected)
        # 처음 띄우는 대수만 후보 생성기의 기본값(8대)과 다르다.
        expected = load_template(candidate(reserve=True)[0])
        expected["Resources"]["HostGroup"]["Properties"]["DesiredCapacity"] = str(START)
        self.assertEqual(selected, expected)
        self.assertNotIn("DemandDropAlarm", load_template(candidate()[0])["Resources"])
        self.assertEqual(selected["Resources"]["HostGroup"]["Properties"]["MinSize"], "2")

    def test_bounds_are_optimistic(self):
        self.assertLess(upper_bound(30)["raw_formula"], 100)
        self.assertLess(upper_bound(2)["capped"], upper_bound(30)["capped"])
