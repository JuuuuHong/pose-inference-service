"""배포 전 계약의 정상 사례와 공식 정책·기존 검사기가 놓치는 반례를 메모리에서 대조한다."""
from copy import deepcopy
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest

import yaml

import candidate
import connect_image
import deployment_contract as deploy
import dual_candidate
import elastic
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
        self.assertEqual((result["instance_type"], result["host_vcpu"]), ("g6.xlarge", 4))
        self.assertEqual((result["security_points"], result["ops_points"], result["max_hourly_usd"]), (10, 5, 7.9345))
        self.assertEqual((result["gpu_min"], result["gpu_desired"], result["gpu_max"]), (2, elastic.START, 8))
        self.assertEqual((result["task_vcpu"], result["task_memory_mib"]), (3, 12288))
        self.assertEqual(result["planned_startup_limit_s"], 885)
        self.assertEqual(result["no_reply_s"], [7, 12])
        self.assertEqual(BASE, kit.load_template(TEXT))
        for value in (True, -1, float("nan"), 885.001):
            with self.subTest(value=value), self.assertRaises(ValueError):
                deploy.review(BASE, startup_seconds=value)

    def test_submitted_files(self):
        # 제출 파일 그대로 검사한다. 이미지는 환경 변수 없이 실행한다.
        result = deploy.check(RAW, SUBMITTED, expected_env={}, startup_seconds=885)
        self.assertEqual(result["custom_image"], bool(SUBMITTED))
        self.assertEqual((result["instance_type"], result["host_vcpu"]), ("g6.xlarge", 4))
        self.assertEqual((result["security_points"], result["ops_points"], result["max_hourly_usd"]), (10, 5, 7.9345))
        self.assertEqual((result["gpu_min"], result["gpu_desired"], result["gpu_max"]), (2, elastic.START, 8))
        if SUBMITTED:
            self.assertEqual(list(SUBMITTED), ["Pose"])
            self.assertEqual((result["image_parameter"], result["environment_matched"]), ("ImagePose", True))
            # 고르는 환경 변수는 없고, 템플릿이 주는 호스트 신호의 지표 이름 공간 하나만 있다.
            self.assertEqual((result["environment_count"], result["host_signal"]), (0, True))
            # 연결한 템플릿은 같은 구성으로 만든 후보와 설명 문구만 다르다.
            actual = kit.load_template(RAW)
            self.assertEqual(actual, dict(connect_image.rendered(SUBMITTED["Pose"]), Description=actual["Description"]))

    def test_host_signal_variable_needs_the_alarm_that_reads_it(self):
        self.assertEqual(deploy.SIGNAL, {"Name": elastic.SIGNAL_VARIABLE, "Value": {"Fn::Sub": elastic.SIGNAL_NAMESPACE}})
        text, images, _ = candidate._render(URI, 2, True, {"BATCH_SIZE": 4}, signal=True)
        custom = kit.load_template(text)
        result = deploy.check(text, images, expected_env={"BATCH_SIZE": 4})
        self.assertEqual((result["host_signal"], result["environment_count"]), (True, 1))
        for name in ("QuietAlarm", "SurgeAlarm"):
            self.assertEqual(custom["Resources"][name]["Properties"]["Namespace"], deploy.SIGNAL["Value"])
        # 변수만 있고 경보가 없거나 서로 다른 이름을 보면 신호는 아무 일도 하지 않는다.
        self.reject([("QuietAlarm.Properties.Namespace", "exam-inference"),
                     ("QuietAlarm.Properties.Namespace", {"Fn::Sub": "exam-r${RunId}-pose"}),
                     ("QuietAlarm.Properties.AlarmActions", [{"Ref": "ScaleOut"}]),
                     ("QuietAlarm.Properties.ActionsEnabled", False),
                     ("SurgeAlarm.Properties.Namespace", {"Fn::Sub": "exam-r${RunId}-pose"}),
                     ("SurgeAlarm.Properties.AlarmActions", [{"Ref": "ScaleIn"}]),
                     ("SurgeAlarm.Properties.ActionsEnabled", False),
                     (APP + "Environment", [deploy.SIGNAL, deploy.SIGNAL]),
                     (APP + "Environment", [dict(deploy.SIGNAL, Value="exam-r1-inference")]),
                     (APP + "Environment", [dict(deploy.SIGNAL, Value={"Fn::Sub": "exam-r${RunId}-pose"})])],
                    original=custom)
        for name in ("QuietAlarm", "SurgeAlarm"):
            without = deepcopy(custom)
            del without["Resources"][name]
            with self.subTest(without=name), self.assertRaises(ValueError):
                deploy.review(without)
        # 이미지를 연결하기 전의 제출 템플릿에는 변수가 남아 있다. 기준 이미지는 읽지 않을 뿐이라 막지 않는다.
        left = altered(APP + "Environment", [deploy.SIGNAL])
        result = deploy.check(yaml.safe_dump(left, allow_unicode=True, sort_keys=False), IMAGES, expected_env={})
        self.assertEqual((result["custom_image"], result["host_signal"], result["environment_count"]), (False, True, 0))
        # 그때도 변수를 읽는 경보는 있어야 한다.
        del left["Resources"]["QuietAlarm"]
        with self.assertRaises(ValueError):
            deploy.review(left)
        # 신호를 내지 않는 맞춤 이미지는 변수 없이 쓴다. 그때 경보는 요청 수만 본다.
        plain, images, _ = candidate._render(URI, 2, True, {"BATCH_SIZE": 4})
        self.assertFalse(deploy.check(plain, images, expected_env={"BATCH_SIZE": 4})["host_signal"])
        with self.assertRaises(ValueError):
            candidate._render(URI, 2, False, {}, signal=True)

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

    def test_host_shutdown_hook(self):
        # 호스트가 종료될 때 서비스 컨테이너부터 멈추는 설정은 정한 모양 그대로여야 한다.
        text = BASE["Resources"]["HostTemplate"]["Properties"]["LaunchTemplateData"]["UserData"]["Fn::Base64"]["Fn::Sub"]
        changed = (
            text.replace("container-name=inference", "container-name=other"),   # 다른 컨테이너를 가리킴
            text.replace("docker stop -t 30", "docker stop -t 10"),             # Docker 기본 강제 종료 시간과 같음
            text.replace("\nsystemctl daemon-reload", ""),                      # 적용 누락
            text.replace("$ids", "${ids}"),                                     # 템플릿 치환으로 읽히는 표기
            text.replace("ExecStop=-/usr", "ExecStop=/usr"),                    # 실패를 무시하지 않음
            text.split("cat > /usr/local/bin")[0],                              # 설정 전체 누락
            text.replace("EOF\ncat > /usr/local/bin", "cat > /usr/local/bin"),  # ECS 설정의 끝 표시 누락
            text + "EOF\n",                                                     # 끝 표시 중복
            text.replace("#!/bin/bash\n", "#!/bin/bash\nset -e\n"),            # 첫 줄 뒤에 다른 명령
        )
        self.assertEqual(len(set(changed) | {text}), len(changed) + 1)
        self.reject([(LAUNCH + "UserData", {"Fn::Base64": {"Fn::Sub": script}}) for script in changed])
        # 컨테이너 이름이 바뀌면 설정도 같이 바뀌어야 한다.
        renamed = altered(APP + "Name", "pose")
        with self.assertRaises(ValueError):
            deploy.review(renamed)
        # 서비스가 종료 신호 뒤 요청을 받는 시간보다 길게 기다리고, 명령 전체의 제한은 그보다 길어야 한다.
        # ECS가 컨테이너를 멈출 때의 기본 제한(30초) 안에도 서비스가 스스로 끝나야 한다.
        from inference.server import DRAIN_S
        self.assertGreaterEqual(deploy.DRAIN_STOP_S, DRAIN_S + 5)
        self.assertGreater(deploy.DRAIN_LIMIT_S, deploy.DRAIN_STOP_S)
        self.assertLessEqual(DRAIN_S + 5, 30)

    def test_host_script_runs_and_stops_only_the_service_container(self):
        # 제출할 호스트 초기화 스크립트를 임시 폴더에서 실제로 실행한다. 경로만 임시 폴더로 바꾸고 명령은 기록만 하는
        # 가짜로 둔다. 파일 내용과 권한, 종료 때 실행될 명령을 확인한다.
        launch = kit.load_template(RAW)["Resources"]["HostTemplate"]["Properties"]["LaunchTemplateData"]
        script = launch["UserData"]["Fn::Base64"]["Fn::Sub"]
        self.assertEqual(script.count("${"), 1)
        script = script.replace("${RunId}", "7")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("etc/ecs", "usr/local/bin", "etc/systemd/system", "bin"):
                (root / name).mkdir(parents=True)
            fakes = dict(
                systemctl='echo "systemctl $*" >> "$LOG"\nexit "${SYSTEMCTL_CODE:-0}"\n',
                docker='if [ "$1" = ps ]; then echo "docker $*" >> "$LOG"; cat "$IDS"; else echo "docker $*" >> "$LOG"; fi\n',
                timeout='echo "timeout $1" >> "$LOG"\nshift\nexec "$@"\n')
            for name, body in fakes.items():
                path = root / "bin" / name
                path.write_text("#!/bin/sh\n" + body)
                path.chmod(0o755)
            log, ids = root / "log", root / "ids"
            ids.write_text("")
            env = dict(PATH=f"{root}/bin:/usr/bin:/bin", LOG=str(log), IDS=str(ids))
            moved = script.replace("/etc/", f"{root}/etc/").replace("/usr/local/bin/", f"{root}/usr/local/bin/")
            # 적용 명령이 실패해도 ECS 설정은 이미 기록돼 있어야 한다.
            for code in ("1", "0"):
                for name in ("etc/ecs/ecs.config", "log"):
                    (root / name).unlink(missing_ok=True)
                subprocess.run(["/bin/bash", "-c", moved], env=dict(env, SYSTEMCTL_CODE=code), timeout=20)
                config = (root / "etc/ecs/ecs.config").read_text().splitlines()
                self.assertEqual(config[0], "ECS_CLUSTER=exam-r7-cluster")
                self.assertIn("ECS_ENABLE_GPU_SUPPORT=true", config)
                self.assertEqual(len(config), 7)
                self.assertEqual(log.read_text().splitlines(), ["systemctl daemon-reload"])
            hook = root / "usr/local/bin/drain-inference"
            self.assertEqual(stat.S_IMODE(hook.stat().st_mode), 0o755)
            self.assertEqual(hook.read_text().splitlines(), [
                "#!/bin/sh", "ids=$(docker ps -q --filter label=com.amazonaws.ecs.container-name=inference)",
                '[ -z "$ids" ] || timeout 40 docker stop -t 30 $ids'])
            unit = (root / "etc/systemd/system/docker.service.d/drain.conf").read_text().splitlines()
            self.assertEqual(unit, ["[Service]", f"ExecStop=-{root}/usr/local/bin/drain-inference"])
            # 서비스 컨테이너가 없으면 아무것도 멈추지 않고, 있으면 그 컨테이너만 넉넉한 시간으로 멈춘다.
            listing = "docker ps -q --filter label=com.amazonaws.ecs.container-name=inference"
            for found, expected in (("", [listing]),
                                    ("0123abcd\n", [listing, "timeout 40", "docker stop -t 30 0123abcd"])):
                log.unlink()
                ids.write_text(found)
                done = subprocess.run([str(hook)], env=env, timeout=20)
                self.assertEqual(done.returncode, 0)
                self.assertEqual(log.read_text().splitlines(), expected)

    def test_capacity(self):
        large = altered(LAUNCH + "InstanceType", "g6.2xlarge")
        large["Resources"]["Task"]["Properties"].update(Cpu="8192", Memory="20480")
        self.assertEqual(deploy.review(large)["task_vcpu"], 8)
        self.assertEqual(deploy.review(altered(TASK + "Cpu", "4096"))["task_vcpu"], 4)
        self.reject([(TASK + "Cpu", x) for x in (True, "3584.0", "4097", 4096.0, "-512", "0")])
        self.reject([(TASK + "Memory", "16384"), (APP + "Memory", 12289), (APP + "Cpu", 3073),
                     (APP + "MemoryReservation", 12288), (ASG + "MinSize", "3"), (ASG + "DesiredCapacity", "1"),
                     (ASG + "MaxSize", 9), ("ScaleOut.Properties.StepAdjustments.0.ScalingAdjustment", 7),
                     ("ScaleIn.Properties.ScalingAdjustment", 3),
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

    def test_group_does_not_make_the_shrink_policy_wait(self):
        # 줄이는 정책은 단순 조정이다. 그룹의 기본 대기 시간이 남아 있으면 호스트를 띄운 뒤 그동안 경보에 응하지 못한다.
        host = BASE["Resources"]["HostGroup"]["Properties"]
        self.assertEqual((host["Cooldown"], elastic.GROUP_COOLDOWN), ("0", 0))
        self.reject([(ASG + "Cooldown", "300"), (ASG + "Cooldown", "60"), (ASG + "Cooldown", None)])
        absent = deepcopy(BASE)
        del absent["Resources"]["HostGroup"]["Properties"]["Cooldown"]
        with self.assertRaises(ValueError):
            deploy.review(absent)
        # 단순 조정은 줄이는 정책 하나뿐이다. 단계 조정인 확대 정책은 이 대기 시간을 기다리지 않는다. 그 정책의 준비
        # 시간 기본값은 이 값을 따라 0이 되지만, 정한 대수로 맞추는 정책이라 결과는 같다.
        simple = [name for name, item in BASE["Resources"].items() if item["Type"] == "AWS::AutoScaling::ScalingPolicy"
                  and item["Properties"].get("PolicyType", "SimpleScaling") == "SimpleScaling"]
        self.assertEqual(simple, ["ScaleIn"])

    def test_launch_and_alarm_bindings(self):
        self.reject([("Parameters.SubnetIds.Type", "String"), ("Parameters.EcsGpuAmiId.Type", "Number"),
                     ("Parameters.TaskExecutionRoleArn.Type", "Number"), (ASG + "HealthCheckType", "ELB"),
                     (ASG + "TerminationPolicies", ["invalid"]), ("ScaleIn.Properties.PolicyType", "TargetTrackingScaling"),
                     ("ScaleOut.Properties.PolicyType", "SimpleScaling"),
                     ("ScaleOut.Properties.StepAdjustments", []),
                     ("ScaleOut.Properties.StepAdjustments.0.MetricIntervalUpperBound", 1),
                     ("ScaleOut.Properties.StepAdjustments.1.MetricIntervalLowerBound", 1),
                     # 기준 위의 단계만 있으면 평균이 기준에 못 미친 경보가 늘리지 못한다.
                     ("ScaleOut.Properties.StepAdjustments", [{"MetricIntervalLowerBound": 0, "ScalingAdjustment": 8}]),
                     ("ScaleOut.Properties.StepAdjustments", [{"MetricIntervalUpperBound": 0, "ScalingAdjustment": 8}]),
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
