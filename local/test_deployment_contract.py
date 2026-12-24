"""배포 전 계약의 정상 사례와 공식 정책·기존 검사기가 놓치는 반례를 메모리에서 대조한다."""
from copy import deepcopy
import json
import unittest

import yaml

import candidate
import deployment_contract as deploy
import dual_candidate
import fleet_review

kit = deploy.kit
RAW = (deploy.ROOT / "exam/template.yaml").read_text(encoding="utf-8")
SUBMITTED = json.loads((deploy.ROOT / "exam/images.json").read_text(encoding="utf-8"))
# 맞춤 이미지를 연결한 뒤에도 아래 반례들은 기준 이미지 형태에서 만든다. 제출 파일 그대로는 test_submitted_files가 본다.
BASE = kit.load_template(RAW)
candidate._reference_form(BASE)
TEXT = yaml.safe_dump(BASE, allow_unicode=True, sort_keys=False)
IMAGES = {}
TASK = "Task.Properties."
APP = TASK + "ContainerDefinitions.0."
TARGET = "Targets.Properties."
LAUNCH = "HostTemplate.Properties.LaunchTemplateData."
ASG = "HostGroup.Properties."
SERVICE = "Service.Properties."
LISTENER = "Listener.Properties."
URI = "registry.invalid/motiphysio/test:offline"


def altered(path, value, original=BASE):
    doc = deepcopy(original)
    fields = path.split(".")
    current = doc if fields[0] in ("Parameters", "Outputs") else doc["Resources"]
    for key in fields[:-1]:
        current = current[int(key)] if isinstance(current, list) else current[key]
    current[fields[-1]] = value
    return doc


class DeploymentContract(unittest.TestCase):
    def reject(self, pairs, *, original=BASE):
        for key, value in pairs:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                deploy.review(altered(key, value, original))

    def test_base(self):
        result = deploy.check(TEXT, IMAGES, expected_env={}, startup_seconds=885)
        self.assertFalse(result["custom_image"])
        self.assertEqual((result["security_points"], result["ops_points"], result["max_hourly_usd"]), (10, 5, 7.9345))
        self.assertEqual((result["gpu_min"], result["gpu_desired"], result["gpu_max"]), (2, 8, 8))
        self.assertEqual((result["task_vcpu"], result["task_memory_mib"]), (3, 12288))
        self.assertEqual(result["planned_startup_limit_s"], 885)
        self.assertEqual(result["no_reply_s"], [7, 12])
        self.assertEqual(BASE, kit.load_template(TEXT))
        for value in (True, -1, float("nan"), 885.001):
            with self.subTest(value=value), self.assertRaises(ValueError):
                deploy.review(BASE, startup_seconds=value)

    def test_submitted_files(self):
        # 제출 파일 그대로 검사한다. 이미지를 연결했으면 선택한 실행 구성의 환경 변수까지 맞아야 한다.
        env = dual_candidate.environment("surge-reg", "trim") if SUBMITTED else {}
        result = deploy.check(RAW, SUBMITTED, expected_env=env, startup_seconds=885)
        self.assertEqual(result["custom_image"], bool(SUBMITTED))
        self.assertEqual((result["security_points"], result["ops_points"], result["max_hourly_usd"]), (10, 5, 7.9345))
        self.assertEqual((result["gpu_min"], result["gpu_desired"], result["gpu_max"]), (2, 8, 8))
        if SUBMITTED:
            self.assertEqual(list(SUBMITTED), ["Pose"])
            self.assertEqual((result["image_parameter"], result["environment_matched"]), ("ImagePose", True))
            # 연결한 템플릿은 같은 구성으로 만든 후보와 설명 문구만 다르다.
            rendered = kit.load_template(dual_candidate.render("surge-reg", "trim")[0])
            self.assertEqual(kit.load_template(RAW), dict(rendered, Description=kit.load_template(RAW)["Description"]))

    def test_uid_and_gid(self):
        self.reject([(APP + "User", value) for value in ("10001", "10001:0", "0:10001", "root", 10001)])

    def test_previously_accepted_bad_connections_and_limits(self):
        service_rule = dict(BASE["Resources"]["ServiceFromAlb"]["Properties"], FromPort=8079, ToPort=8079)
        cases = [
            (TASK + "Cpu", "5120"), (TASK + "Memory", "20480"),
            (ASG + "LaunchTemplate.Version", "999"), (LISTENER + "Port", 8081),
            (TARGET + "HealthCheckPort", "8081"), (TARGET + "Matcher", {"HttpCode": "204"}),
            (APP + "HealthCheck.Retries", 0), ("ServiceFromAlb.Properties", service_rule),
            ("Outputs.EndpointUrl.Value", {"Fn::Sub": deploy.ENDPOINT + ":8081"}),
        ]
        for key, value in cases:
            with self.subTest(key=key):
                doc = altered(key, value)
                text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
                prior = kit.check(text, [])
                self.assertEqual((prior.ok, prior.security_points, prior.ops_points), (True, 10, 5))
                self.assertEqual(fleet_review.review(doc)["planned_startup_limit_s"], 885)
                with self.assertRaises(ValueError):
                    deploy.check(text, IMAGES)

    def test_capacity(self):
        large = altered(LAUNCH + "InstanceType", "g6.2xlarge")
        large["Resources"]["Task"]["Properties"].update(Cpu="8192", Memory="20480")
        self.assertEqual(deploy.review(large)["task_vcpu"], 8)
        self.assertEqual(deploy.review(altered(TASK + "Cpu", "4096"))["task_vcpu"], 4)
        self.reject([(TASK + "Cpu", x) for x in (True, "3584.0", "4097", 4096.0, "-512", "0")])
        self.reject([(TASK + "Memory", "16384"), (APP + "Memory", 12289), (APP + "Cpu", 3073),
                     (APP + "MemoryReservation", 12288), (ASG + "MinSize", "3"), (ASG + "DesiredCapacity", "1"),
                     (ASG + "MaxSize", 9), ("ScaleOut.Properties.ScalingAdjustment", 7),
                     (LAUNCH + "ImageId", {"Ref": "EcsCpuAmiId"}), (LAUNCH + "InstanceType", "m6i.xlarge"),
                     (LAUNCH + "MetadataOptions.HttpPutResponseHopLimit", True)])

    def test_health_boundaries(self):
        for key, low, high in (("Interval", 5, 300), ("Retries", 1, 10),
                               ("Timeout", 2, 60), ("StartPeriod", 0, 300)):
            field = APP + "HealthCheck." + key
            for good in (low, high):
                doc = altered(field, good)
                doc["Resources"]["Service"]["Properties"]["HealthCheckGracePeriodSeconds"] = 600
                deploy.review(doc)
            self.reject([(field, bad) for bad in (low - 1, high + 1, True, str(low))])
        self.reject([(TARGET + "HealthyThresholdCount", 11), (TARGET + "HealthCheckEnabled", False),
                     (TARGET + "HealthCheckProtocol", "HTTPS"), (TARGET + "HealthCheckPath", "/infer"),
                     (TARGET + "TargetGroupAttributes.0.Value", "3601"),
                     (APP + "HealthCheck.Command", ["CMD-SHELL", "echo 127.0.0.1:8080/health"]),
                     (SERVICE + "HealthCheckGracePeriodSeconds", -1)])

    def test_network(self):
        self.reject([(LISTENER + "LoadBalancerArn", {"Ref": "Targets"}), (LISTENER + "Protocol", "HTTPS"),
                     ("Alb.Properties.SecurityGroups", [{"Ref": "HostSg"}]),
                     ("AlbSg.Properties.SecurityGroupIngress.0.ToPort", 81),
                     ("AlbSg.Properties.SecurityGroupEgress.0.DestinationSecurityGroupId", {"Ref": "HostSg"}),
                     ("ServiceFromAlb.Properties.SourceSecurityGroupId", {"Ref": "HostSg"}),
                     ("HostSg.Properties.SecurityGroupEgress.0.ToPort", 444),
                     ("HostSg.Properties.SecurityGroupEgress.1.DestinationPrefixListId", {"Ref": "VpcId"}),
                     (ASG + "VPCZoneIdentifier", []), (SERVICE + "NetworkConfiguration.AwsvpcConfiguration.Subnets", []),
                     (SERVICE + "NetworkConfiguration.AwsvpcConfiguration.AssignPublicIp", "ENABLED"),
                     ("Service.DependsOn", ["Listener"]), (TARGET + "VpcId", {"Ref": "SubnetIds"})])

    def test_launch_and_alarm_bindings(self):
        self.reject([("Parameters.SubnetIds.Type", "String"), ("Parameters.EcsGpuAmiId.Type", "Number"),
                     ("Parameters.TaskExecutionRoleArn.Type", "Number"), (ASG + "HealthCheckType", "ELB"),
                     (ASG + "TerminationPolicies", ["invalid"]), ("ScaleIn.Properties.PolicyType", "TargetTrackingScaling"),
                     ("ScaleInAlarm.Properties.AlarmActions", [{"Ref": "ScaleOut"}]),
                     ("ScaleOutAlarm.Properties.ActionsEnabled", False), ("DemandDropAlarm.Properties.AlarmActions", []),
                     (SERVICE + "DeploymentConfiguration.MinimumHealthyPercent", -1),
                     (SERVICE + "DeploymentConfiguration.MinimumHealthyPercent", 99),
                     (SERVICE + "DeploymentConfiguration.MaximumPercent", 100.0),
                     ("ServiceSg.Properties.SecurityGroupEgress", [{"IpProtocol": "-1", "CidrIp": "0.0.0.0/0"}]),
                     (APP + "Memory", 12288), (APP + "PortMappings.0.ContainerPort", 8080.0),
                     (TARGET + "TargetGroupAttributes.1.Value", "invalid"), (TARGET + "ProtocolVersion", "GRPC")])
        # 증설형 후보는 급감 전용 경보가 없고 희망 대수도 다르다.
        text, images, _ = candidate.candidate(image=URI, reserve=False, minimum=3)
        result = deploy.check(text, images)
        self.assertEqual((result["gpu_min"], result["gpu_desired"], result["gpu_max"]), (3, 3, 8))

    def test_rendered_custom_and_common_requirements(self):
        # 실제 후보 생성기와 같은 변수를 사용하고, 이미지 주소나 환경 값은 결과에 남기지 않는다.
        options = dual_candidate.environment("surge-fast", "fill")
        text, images, _ = dual_candidate.render("surge-fast", "fill")
        result = deploy.check(text, images, expected_env=options)
        self.assertTrue(result["environment_matched"] and result["custom_image"])
        self.assertEqual(result["environment_count"], len(options))
        self.assertNotIn("surge-fast", json.dumps(result))
        self.assertNotIn(images["Pose"], json.dumps(result))
        custom = kit.load_template(text)
        for doc in (BASE, custom):
            self.reject([(TASK + "ExecutionRoleArn", {"Ref": "AppRoleArn"}),
                         (APP + "LinuxParameters.Capabilities.Add", ["SYS_ADMIN"]),
                         (APP + "LinuxParameters.Tmpfs.0.Size", 0), (APP + "Essential", False),
                         (APP + "User", "10002"), (APP + "Privileged", True), (APP + "ReadonlyRootFilesystem", False),
                         (APP + "ResourceRequirements", []), (APP + "Command", ["other"]),
                         (APP + "PortMappings.0.Protocol", "udp"), (APP + "PortMappings.0.HostPort", 8090),
                         (APP + "LogConfiguration.Options.awslogs-group", {"Ref": "Cluster"})], original=doc)
        for expected in ({}, dict(options, DUAL_POLICY="trim"), dict(options, EXTRA="1")):
            with self.assertRaises(ValueError):
                deploy.review(custom, expected_env=expected)
        for bad in ({}, {"Pose": "localhost:5000/no"}, {"Other": URI}, {**images, "Other": URI}):
            with self.assertRaises(ValueError):
                deploy.check(text, bad)

    def test_environment_and_parameter_bindings(self):
        text, images, _ = candidate._render(URI, 2, True, {"BATCH_SIZE": 4})
        self.assertTrue(deploy.check(text, images, expected_env={"BATCH_SIZE": 4})["environment_matched"])
        custom = kit.load_template(text)
        var = {"Name": "BATCH_SIZE", "Value": "4"}
        invalid = [[var, var], [{"Name": "BATCH_SIZE", "Value": 4}], {}]
        for name, value in (("HOST", "127.0.0.1"), ("PORT", "8090"), ("NVIDIA_DRIVER_CAPABILITIES", "utility"),
                            ("NVIDIA_VISIBLE_DEVICES", "none"), ("DEVICE", "cpu")):
            invalid.append([{"Name": name, "Value": value}])
        self.reject([(APP + "Environment", x) for x in invalid], original=custom)
        self.reject([("Parameters.ImagePose.Type", "Number"), (APP + "Image", {"Ref": "ImageOther"})],
                    original=custom)
        self.reject([(APP + "Environment", [var])])
        with self.assertRaises(ValueError):
            deploy.check(TEXT, {"Pose": URI})

    def test_invalid_shape(self):
        for doc in (None, [], {}, {"Resources": {"HostSg": None}}):
            with self.assertRaises(ValueError):
                deploy.review(doc)
        for text in ("not_a_template", "Resources: {HostSg: null}"):
            with self.assertRaises(ValueError):
                deploy.check(text, {})


if __name__ == "__main__":
    unittest.main()
