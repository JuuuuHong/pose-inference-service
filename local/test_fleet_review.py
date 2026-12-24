import unittest
from copy import deepcopy

from fleet_review import ROOT, exclusion_window, review
from policy_kit.template_check import load_template


class FleetReviewTest(unittest.TestCase):
    def setUp(self):
        self.doc = load_template((ROOT / "exam/template.yaml").read_text())
        self.resources = self.doc["Resources"]
        self.service = self.resources["Service"]["Properties"]
        self.target = self.resources["Targets"]["Properties"]
        self.app = self.resources["Task"]["Properties"]["ContainerDefinitions"][0]

    def test_selected_template(self):
        summary = review(self.doc)
        self.assertEqual(summary["no_reply_s"], [7, 12])
        self.assertTrue(summary["healthy_floor_alarm"])
        self.assertGreater(summary["planned_startup_limit_s"], 0)
        config = self.resources["HostTemplate"]["Properties"]["LaunchTemplateData"]["UserData"]
        self.assertIn("ECS_IMAGE_PULL_BEHAVIOR=once", config["Fn::Base64"]["Fn::Sub"].splitlines())
        self.assertEqual(self.app["LogConfiguration"]["Options"]["mode"], "non-blocking")
        self.assertEqual(self.resources["HostGroup"]["Properties"]["TerminationPolicies"], ["NewestInstance"])

    def test_zone_rebalancing_must_be_disabled_for_daemon_and_full_cap(self):
        for option in (None, "ENABLED"):
            if option is None:
                self.service.pop("AvailabilityZoneRebalancing")
            else:
                self.service["AvailabilityZoneRebalancing"] = option
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "DAEMON"):
                review(self.doc)

    def test_only_no_reply_uses_timeout(self):
        self.target.update(HealthCheckIntervalSeconds=5, UnhealthyThresholdCount=2, HealthCheckTimeoutSeconds=3)
        self.assertEqual(exclusion_window(self.target), dict(fast_failure_s=[5, 10], no_reply_s=[8, 13]))
        self.target["HealthCheckTimeoutSeconds"] = 2
        self.assertEqual(exclusion_window(self.target), dict(fast_failure_s=[5, 10], no_reply_s=[7, 12]))
        for key, val in [("HealthCheckTimeoutSeconds", 1), ("HealthCheckIntervalSeconds", 4),
                         ("UnhealthyThresholdCount", 1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                exclusion_window({**self.target, key: val})

    def test_grace_accounts_for_both_health_checks(self):
        self.app["HealthCheck"].update(Interval=10, Timeout=5, StartPeriod=300)
        self.service.update(HealthCheckGracePeriodSeconds=300)
        self.target.update(HealthCheckIntervalSeconds=5, HealthyThresholdCount=2, HealthCheckTimeoutSeconds=2)
        self.assertEqual(review(self.doc, startup_seconds=285)["planned_startup_limit_s"], 285)
        for duration in (285.1, -1, float("nan"), float("inf")):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                review(self.doc, startup_seconds=duration)
        self.target["HealthyThresholdCount"] = 5
        self.assertEqual(review(self.doc)["planned_startup_limit_s"], 273)

    def test_reject_broken_inference_path(self):
        for item, key, val in [
            (self.service, "DesiredCount", 8),
            (self.service["DeploymentConfiguration"], "MaximumPercent", 200),
            (self.service["DeploymentConfiguration"], "MinimumHealthyPercent", 100),
            (self.service, "Cluster", {"Ref": "OtherCluster"}),
            (self.resources["Service"], "DependsOn", ["HostGroup"]),
            (self.target, "TargetType", "instance"),
            (self.target, "HealthCheckPath", "/infer"),
            (self.target, "TargetGroupAttributes", [{"Key": "deregistration_delay.timeout_seconds", "Value": "5"}]),
            (self.app, "ResourceRequirements", []),
            (self.app, "PortMappings", [{"ContainerPort": 8081}]),
            (self.app["LinuxParameters"], "Tmpfs", []),
        ]:
            with self.subTest(key=key):
                original = item.copy()
                item[key] = val
                with self.assertRaises(ValueError):
                    review(self.doc)
                item.clear()
                item.update(original)

    def test_deregistered_target_is_not_an_unhealthy_host(self):
        self.resources.pop("HealthyFloorAlarm", None)
        self.assertFalse(review(self.doc)["healthy_floor_alarm"])
        alarm = deepcopy(self.resources["UnhealthyAlarm"])
        alarm["Properties"].update(MetricName="HealthyHostCount", Statistic="Minimum", Threshold=2,
                                    ComparisonOperator="LessThanThreshold", TreatMissingData="breaching")
        self.resources["HealthyFloorAlarm"] = alarm
        self.assertTrue(review(self.doc)["healthy_floor_alarm"])
        alarm["Properties"]["Dimensions"][0]["Value"] = {"Ref": "Alb"}
        self.assertFalse(review(self.doc)["healthy_floor_alarm"])
