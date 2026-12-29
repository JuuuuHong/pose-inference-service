"""단일 내부 ALB·GPU 데몬 템플릿을 배포 전에 로컬에서 점검한다.

review는 해석한 문서의 연결, 한도 및 이미지 공통 조건을 확인한다.
check는 원문과 이미지 목록으로 공식 정책 및 보안·운영 항목도 대조한다.
실제 이미지 내용, 호스트의 가용 자원, 기동 성공과 복구 시간은 별도 실측 대상이다.
"""
import argparse
import json
import math
from pathlib import Path
import re

if __package__:
    from . import fleet_review
else:
    import fleet_review

kit = fleet_review.kit
ROOT = fleet_review.ROOT

# 시험에서 허용한 단일 GPU 호스트의 vCPU 수와 물리 메모리(GiB).
# https://docs.aws.amazon.com/AmazonECS/latest/developerguide/ecs-gpu.html
HOSTS = {"g6.xlarge": (4, 16), "g6.2xlarge": (8, 32),
         "g4dn.xlarge": (4, 16), "g4dn.2xlarge": (8, 32)}
ENDPOINT = "http://${Alb.DNSName}"
PROBE = 'python -c "import urllib.request as u; u.urlopen(\'http://127.0.0.1:8080/health\', timeout=3)"'
# 호스트가 종료될 때 Docker가 멈추기 전에 서비스 컨테이너부터 멈추는 설정이다. Docker는 자신이 멈출 때
# 컨테이너를 기본 10초 뒤 강제로 끝내므로, 그 전에 서비스가 스스로 끝날 때까지 기다리게 한다.
# 기다리는 시간은 서비스가 종료 신호 뒤 요청을 받는 시간보다 길어야 하고, 명령 전체의 제한은 그보다 길어야 한다.
DRAIN_STOP_S, DRAIN_LIMIT_S = 30, 40
DRAIN_HOOK = """cat > /usr/local/bin/drain-inference <<'DRAIN'
#!/bin/sh
ids=$(docker ps -q --filter label=com.amazonaws.ecs.container-name={name})
[ -z "$ids" ] || timeout {limit} docker stop -t {stop} $ids
DRAIN
chmod 755 /usr/local/bin/drain-inference
mkdir -p /etc/systemd/system/docker.service.d
cat > /etc/systemd/system/docker.service.d/drain.conf <<'UNIT'
[Service]
ExecStop=-/usr/local/bin/drain-inference
UNIT
systemctl daemon-reload"""


# 컨테이너가 도착 수 신호를 보낼 지표 이름 공간(local/fused_service.py의 Pulse.VARIABLE).
SIGNAL = {"Name": "METRIC_NAMESPACE", "Value": {"Fn::Sub": "exam-r${RunId}-inference"}}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _int(value, label, lower, upper, *, string=False):
    if string and isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]*", value):
        value = int(value)
    _require(type(value) is int and lower <= value <= upper, f"{label} 값은 {lower}~{upper}의 정수여야 합니다.")
    return value


def _ref(name):
    return {"Ref": name}


def _properties(document):
    resources = document["Resources"]
    group_type = "AWS::EC2::SecurityGroup::Id"
    parameters = dict(VpcId="AWS::EC2::VPC::Id", SubnetIds="List<AWS::EC2::Subnet::Id>",
                      ClientSecurityGroupId=group_type, EndpointSecurityGroupId=group_type,
                      EcsGpuAmiId="AWS::EC2::Image::Id", RunId="String", InstanceProfileArn="String",
                      TaskExecutionRoleArn="String", S3PrefixListId="String")
    for key, kind in parameters.items():
        _require(document["Parameters"][key]["Type"] == kind, f"{key} 파라미터 유형을 확인하세요.")
    # 이 검사기가 추적하는 리소스가 다른 종류로 교체되거나 조건부로 빠지면 연결을 증명할 수 없다.
    types = {
        "EC2": {"HostSg": "SecurityGroup", "AlbSg": "SecurityGroup", "ServiceSg": "SecurityGroup",
                "ServiceFromAlb": "SecurityGroupIngress", "HostTemplate": "LaunchTemplate"},
        "AutoScaling": {"HostGroup": "AutoScalingGroup", "ScaleIn": "ScalingPolicy", "ScaleOut": "ScalingPolicy"},
        "ECS": {"Task": "TaskDefinition", "Service": "Service", "Cluster": "Cluster"},
        "ElasticLoadBalancingV2": {"Alb": "LoadBalancer", "Targets": "TargetGroup", "Listener": "Listener"},
        "Logs": {"Logs": "LogGroup"},
    }
    props = {}
    for family, names in types.items():
        for name, kind in names.items():
            resource = resources[name]
            _require(resource["Type"] == f"AWS::{family}::{kind}" and "Condition" not in resource,
                     f"{name}의 리소스 유형 또는 조건을 확인하세요.")
            props[name] = resource["Properties"]
    return props


def _hosts(resources, props):
    host = props["HostGroup"]
    launch = props["HostTemplate"]["LaunchTemplateData"]
    kind = launch["InstanceType"]
    _require(kind in HOSTS and kind in kit.PRICES["gpu_instance_types"], "허용된 GPU 호스트가 필요합니다.")
    cpu, memory = HOSTS[kind]
    task = props["Task"]
    # CPU는 태스크 전체 상한이다. OS가 차지하는 메모리 때문에 명목 용량 전부를 배치할 수 없다.
    # EC2 문서의 최저 CPU가 0.125와 0.25로 달라, 두 문서에서 공통으로 허용한 0.25부터 쓴다.
    units = _int(task["Cpu"], "Task.Cpu", 256, cpu * 1024, string=True)
    mib = _int(task["Memory"], "Task.Memory", 6, memory * 1024 - 1, string=True)
    low, desired, high = (_int(host[key], key, 2, 8, string=True)
                          for key in ("MinSize", "DesiredCapacity", "MaxSize"))
    _require(low <= desired <= high, "ASG의 최소·희망·최대 대수가 일치하지 않습니다.")
    _require(host.get("HealthCheckType", "EC2") == "EC2" and host["TerminationPolicies"] == ["NewestInstance"],
             "시뮬레이션에 가정한 EC2 상태 검사와 최신 호스트 우선 종료 정책을 확인하세요.")
    # 줄이는 정책은 단순 조정이라 그룹이 호스트를 띄우거나 끈 뒤 기본 대기 시간(없으면 300초)이 지나야 경보에 응한다.
    # 그동안 급감 경보가 끝나면 줄이지 못하므로 0이어야 한다. local/elastic.py의 GROUP_COOLDOWN과 같은 값이다.
    _int(host.get("Cooldown"), "ASG의 기본 대기 시간", 0, 0, string=True)
    for key, size in (("ScaleIn", low), ("ScaleOut", high)):
        policy = props[key]
        if key == "ScaleIn":
            style, change = "SimpleScaling", policy["ScalingAdjustment"]
        else:
            # 단순 조정은 죽은 호스트를 교체하는 동안과 그 뒤 쿨다운 동안 새 확대를 미룬다. 확대는 단계 조정이어야 한다.
            # 단계는 최근 값들의 평균으로 고르므로 기준 위와 아래에 모두 단계가 있고 대수가 같아야 한다.
            steps = policy["StepAdjustments"]
            _require([set(step) for step in steps] == [{"MetricIntervalUpperBound", "ScalingAdjustment"},
                                                       {"MetricIntervalLowerBound", "ScalingAdjustment"}]
                     and _int(steps[0]["MetricIntervalUpperBound"], "확대 단계의 상한", 0, 0) == 0
                     and _int(steps[1]["MetricIntervalLowerBound"], "확대 단계의 하한", 0, 0) == 0
                     and steps[0]["ScalingAdjustment"] == steps[1]["ScalingAdjustment"],
                     "확대는 집계 값이 경보 기준의 어느 쪽이든 같은 대수로 받아야 합니다.")
            style, change = "StepScaling", steps[1]["ScalingAdjustment"]
        _require(policy["AutoScalingGroupName"] == _ref("HostGroup")
                 and policy.get("PolicyType", "SimpleScaling") == style and policy["AdjustmentType"] == "ExactCapacity"
                 and _int(change, key, 2, 8) == size, f"{key}의 정책 종류, ASG 연결과 대수를 확인하세요.")
    for name in ("ScaleInAlarm", "ScaleOutAlarm", "DemandDropAlarm", "QuietAlarm", "SurgeAlarm"):
        if name in ("DemandDropAlarm", "QuietAlarm", "SurgeAlarm") and name not in resources:
            continue
        alarm = resources[name]
        action = "ScaleOut" if name in ("ScaleOutAlarm", "SurgeAlarm") else "ScaleIn"
        _require(alarm["Type"] == "AWS::CloudWatch::Alarm" and "Condition" not in alarm
                 and alarm["Properties"].get("ActionsEnabled", True) is True
                 and alarm["Properties"]["AlarmActions"] == [_ref(action)],
                 f"{name}의 증감 동작 연결을 확인하세요.")
    _require(resources["HostGroup"].get("DependsOn") in ("Cluster", ["Cluster"])
             and host["VPCZoneIdentifier"] == _ref("SubnetIds")
             and host["LaunchTemplate"]["Version"] == {"Fn::GetAtt": ["HostTemplate", "LatestVersionNumber"]},
             "ASG 클러스터 의존성, 서브넷 및 실행 템플릿 최신 버전 연결이 필요합니다.")
    metadata = launch["MetadataOptions"]
    _int(metadata["HttpPutResponseHopLimit"], "IMDS 홉 수", 1, 1)
    _require(launch["ImageId"] == _ref("EcsGpuAmiId")
             and launch["IamInstanceProfile"] == {"Arn": _ref("InstanceProfileArn")}
             and launch["SecurityGroupIds"] == [_ref("HostSg")]
             and metadata["HttpTokens"] == "required" and metadata.get("HttpEndpoint", "enabled") == "enabled",
             "GPU AMI, 인스턴스 프로필, 호스트 보안그룹 및 메타데이터 설정을 확인하세요.")
    disk, = launch["BlockDeviceMappings"]
    _require(disk["DeviceName"] == "/dev/xvda" and disk["Ebs"]["VolumeType"] == "gp2"
             and disk["Ebs"]["Encrypted"] is True and disk["Ebs"]["DeleteOnTermination"] is True,
             "루트 볼륨 형식, 암호화 및 종료 시 삭제를 확인하세요.")
    # gp2의 처리량 버스트 상한은 170GiB를 넘어야 초당 250MiB가 된다. 그보다 작으면 gp3보다 느리다.
    _int(disk["Ebs"]["VolumeSize"], "루트 볼륨", 171, kit.EBS_MAX_GB)
    lines = launch["UserData"]["Fn::Base64"]["Fn::Sub"].splitlines()
    _require(lines[:2] == ["#!/bin/bash", "cat >> /etc/ecs/ecs.config <<EOF"] and lines.count("EOF") == 1,
             "호스트의 ECS 설정 기록 방식을 확인하세요.")
    # ECS 설정을 먼저 기록한다. 그 뒤의 종료 설정이 실패해도 호스트는 클러스터에 등록된다.
    end = lines.index("EOF")
    config, hook = lines[2:end], lines[end + 1:]
    for key in ("ECS_CLUSTER", "ECS_ENABLE_GPU_SUPPORT", "ECS_ENABLE_AWSLOGS_EXECUTIONROLE_OVERRIDE",
                "ECS_AWSVPC_BLOCK_IMDS", "ECS_DISABLE_PRIVILEGED"):
        expected = props["Cluster"]["ClusterName"]["Fn::Sub"] if key == "ECS_CLUSTER" else "true"
        _require([s for s in config if s.startswith(key + "=")] == [f"{key}={expected}"],
                 f"호스트의 {key} 설정이 중복되거나 다릅니다.")
    names = [c.get("Name") for c in task["ContainerDefinitions"]]
    _require(len(names) == 1 and isinstance(names[0], str) and re.fullmatch(r"[a-z][a-z0-9-]*", names[0]),
             "호스트 종료 설정이 가리킬 서비스 컨테이너 이름을 확인하세요.")
    _require(hook == DRAIN_HOOK.format(name=names[0], stop=DRAIN_STOP_S, limit=DRAIN_LIMIT_S).splitlines(),
             "호스트가 종료될 때 서비스 컨테이너부터 멈추는 설정을 확인하세요.")
    # Fn::Sub는 ${이름}을 템플릿 값으로 바꾼다. 셸 변수를 그 모양으로 쓰면 스택 생성이 실패한다.
    _require(all("${" not in line for line in hook), "호스트 종료 설정에 템플릿 치환 표기가 있습니다.")
    return dict(instance_type=kind, host_vcpu=cpu, host_memory_mib=memory * 1024,
                task_cpu_units=units, task_vcpu=units / 1024, task_memory_mib=mib,
                gpu_min=low, gpu_desired=desired, gpu_max=high)


def _network(document, props):
    def tcp(port, **peer):
        return dict(IpProtocol="tcp", FromPort=port, ToPort=port, **peer)

    inbound = tcp(80, SourceSecurityGroupId=_ref("ClientSecurityGroupId"))
    outbound = tcp(8080, DestinationSecurityGroupId=_ref("ServiceSg"))
    service = tcp(8080, GroupId=_ref("ServiceSg"), SourceSecurityGroupId=_ref("AlbSg"))
    endpoints = [tcp(443, DestinationSecurityGroupId=_ref("EndpointSecurityGroupId")),
                 tcp(443, DestinationPrefixListId=_ref("S3PrefixListId"))]
    host_rules = props["HostSg"]["SecurityGroupEgress"]
    _require(all(props[s]["VpcId"] == _ref("VpcId") for s in ("AlbSg", "HostSg", "ServiceSg", "Targets"))
             and props["AlbSg"]["SecurityGroupIngress"] == [inbound]
             and props["AlbSg"]["SecurityGroupEgress"] == [outbound]
             and props["ServiceSg"]["SecurityGroupEgress"] == [dict(IpProtocol="-1", CidrIp="127.0.0.1/32")]
             and not any(props[group].get("SecurityGroupIngress") for group in ("ServiceSg", "HostSg"))
             and props["ServiceFromAlb"] == service and len(host_rules) == 2
             and all(rule in host_rules for rule in endpoints),
             "클라이언트→ALB→서비스의 80·8080 포트와 호스트→엔드포인트·S3의 443 포트를 확인하세요.")
    alb, listener = props["Alb"], props["Listener"]
    output = document["Outputs"]["EndpointUrl"]
    _int(listener["Port"], "리스너 포트", 80, 80)
    _require(alb["Type"] == "application" and alb["Scheme"] == "internal"
             and alb["Subnets"] == _ref("SubnetIds") and alb["SecurityGroups"] == [_ref("AlbSg")]
             and listener["LoadBalancerArn"] == _ref("Alb") and listener["Protocol"] == "HTTP"
             and listener["DefaultActions"] == [
                 {"Type": "forward", "TargetGroupArn": _ref("Targets")}]
             and "Condition" not in output and output["Value"] in ({"Fn::Sub": ENDPOINT}, {"Fn::Sub": ENDPOINT + ":80"}),
             "EndpointUrl, 내부 ALB와 HTTP 80 리스너의 전달 경로를 확인하세요.")
    service = props["Service"]
    net = service["NetworkConfiguration"]["AwsvpcConfiguration"]
    _int(service["LoadBalancers"][0]["ContainerPort"], "대상 컨테이너 포트", 8080, 8080)
    _require(net["Subnets"] == _ref("SubnetIds") and net["SecurityGroups"] == [_ref("ServiceSg")]
             and net.get("AssignPublicIp", "DISABLED") == "DISABLED"
             and service.get("EnableExecuteCommand", False) is False
             and len(service["LoadBalancers"]) == 1
             and {"Listener", "HostGroup", "ServiceFromAlb"}.issubset(document["Resources"]["Service"]["DependsOn"]),
             "ECS 태스크의 사설망, 보안그룹, 대상 연결 및 시작 순서를 확인하세요.")


def _health(props, app):
    target = props["Targets"]
    _int(target["Port"], "대상 포트", 8080, 8080)
    _require(target.get("HealthCheckEnabled", True) is True
             and target.get("ProtocolVersion", "HTTP1") == "HTTP1"
             and target.get("HealthCheckProtocol", "HTTP") == "HTTP"
             and target.get("HealthCheckPort", "traffic-port") in ("traffic-port", "8080")
             and target.get("Matcher", {"HttpCode": "200"}) == {"HttpCode": "200"},
             "ALB가 태스크의 HTTP 8080 준비 응답 200을 확인해야 합니다.")
    _int(target.get("HealthyThresholdCount", 5), "ALB 연속 성공 횟수", 2, 10)
    _int(props["Service"]["HealthCheckGracePeriodSeconds"], "서비스 유예 시간", 0, 2**31 - 1)
    deployment = props["Service"]["DeploymentConfiguration"]
    # 한 호스트만 남았을 때도 태스크를 먼저 내린 뒤 교체할 수 있게 한다.
    _int(deployment.get("MinimumHealthyPercent", 0), "DAEMON 최소 정상 비율", 0, 0)
    _int(deployment.get("MaximumPercent", 100), "DAEMON 최대 비율", 100, 100)
    health = app["HealthCheck"]
    _require(health["Command"] == ["CMD-SHELL", PROBE], "서비스 이미지에서 검증한 ECS 준비 명령이 다릅니다.")
    for key, low, high in (("Interval", 5, 300), ("Timeout", 2, 60), ("Retries", 1, 10), ("StartPeriod", 0, 300)):
        _int(health[key], "컨테이너 " + key, low, high)
    attributes = target.get("TargetGroupAttributes", [])
    values = {row["Key"]: row["Value"] for row in attributes}
    _require(len(values) == len(attributes), "대상 그룹 속성이 중복되었습니다.")
    _require(values.get("load_balancing.algorithm.type", "round_robin")
             in {"round_robin", "least_outstanding_requests", "weighted_random"},
             "지원되지 않는 ALB 대상 선택 방식입니다.")
    _int(values.get("deregistration_delay.timeout_seconds", "300"), "등록 해제 대기", 10, 3600, string=True)


def _image(document, app, expected_env):
    parameter = app["Image"]["Ref"]
    prefix = kit.ALLOW["image_param_prefix"]
    custom = parameter != "ReferenceImageUri"
    if custom:
        _require(parameter.startswith(prefix) and kit.IMAGE_NAME_RE.fullmatch(parameter[len(prefix):]),
                 "맞춤 이미지 파라미터 이름을 확인하세요.")
    _require(app["Image"] == _ref(parameter) and document["Parameters"][parameter]["Type"] == "String",
             "이미지 파라미터의 참조와 형식을 확인하세요.")
    _require(not {"EntryPoint", "Command", "Secrets", "EnvironmentFiles"}.intersection(app),
             "시험한 이미지의 명령과 직접 지정한 환경을 그대로 사용하세요.")
    env = {}
    entries = app.get("Environment", [])
    _require(isinstance(entries, list), "환경 변수는 목록이어야 합니다.")
    # 호스트 신호의 지표 이름 공간은 실험에서 고르는 설정이 아니라 템플릿이 정한다. 경보가 보는 이름과 같아야 한다.
    watched = [document["Resources"].get(name, {}).get("Properties", {}).get("Namespace")
               for name in ("QuietAlarm", "SurgeAlarm")]
    named = [entry for entry in entries if entry["Name"] == SIGNAL["Name"]]
    signal = bool(named)
    # 신호를 내지 않는 이미지는 변수 없이 쓴다. 그때 경보는 요청 수만 본다. 이미지를 연결하기 전의 제출 템플릿처럼
    # 기준 이미지에 변수가 남아 있는 것은 막지 않는다. 기준 이미지는 변수를 읽지 않아 신호가 없을 때와 같다.
    _require(named in ([], [SIGNAL])
             and (not signal or all(space == SIGNAL["Value"] for space in watched)),
             "지표 이름 공간 변수는 같은 이름을 보는 Quiet·Surge 경보가 있을 때만, 정해진 값으로 한 번 씁니다.")
    entries = [entry for entry in entries if entry["Name"] != SIGNAL["Name"]]
    for entry in entries:
        key, value = entry["Name"], entry["Value"]
        _require(set(entry) == {"Name", "Value"} and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                 and key not in env and isinstance(value, str) and "\x00" not in value,
                 "환경 변수 이름, 문자열 형식과 중복을 확인하세요.")
        env[key] = value
    _require(custom or not env, "기준 이미지에는 맞춤 환경을 지정할 수 없습니다.")
    _require(env.get("HOST", "0.0.0.0") == "0.0.0.0" and env.get("PORT", "8080") == "8080"
             and {"all", "compute"}.intersection(env.get("NVIDIA_DRIVER_CAPABILITIES", "compute").split(","))
             and "NVIDIA_VISIBLE_DEVICES" not in env and env.get("DEVICE", "cuda:0") in ("cuda", "cuda:0"),
             "서비스 포트와 ECS 할당 GPU의 실행 환경을 확인하세요.")
    if expected_env is not None:
        _require(isinstance(expected_env, dict) and all(
            type(v) in (str, int, float) and (type(v) is not float or math.isfinite(v))
            for v in expected_env.values()) and env == {k: str(v) for k, v in expected_env.items()},
            "태스크 환경이 선택한 실험 설정과 다릅니다.")
    return dict(image_parameter=parameter, custom_image=custom, environment_count=len(env),
                environment_matched=expected_env is not None, host_signal=signal)


def _task(document, props, limits, expected_env):
    task = props["Task"]
    app, = task["ContainerDefinitions"]
    port, = app["PortMappings"]
    linux = app["LinuxParameters"]
    _require(task["RequiresCompatibilities"] == ["EC2"] and task["ExecutionRoleArn"] == _ref("TaskExecutionRoleArn")
             and app["Essential"] is True and app["User"] == "10001:10001"
             and app["Privileged"] is False and app["ReadonlyRootFilesystem"] is True
             and linux["InitProcessEnabled"] is True and linux["Capabilities"] == {"Drop": ["ALL"]},
             "EC2 태스크 실행 역할과 컨테이너 사용자, 권한 제거 및 읽기 전용 설정을 확인하세요.")
    _int(port["ContainerPort"], "컨테이너 포트", 8080, 8080)
    _int(port.get("HostPort", 8080), "호스트 포트", 8080, 8080)
    _require(port.get("Protocol", "tcp") == "tcp", "서비스는 TCP 8080 포트 하나를 사용해야 합니다.")
    _int(app.get("Cpu", 0), "컨테이너 CPU", 0, limits["task_cpu_units"])
    memory = limits["task_memory_mib"]
    if "Memory" in app:
        # 별도 예약량이 없을 때는 컨테이너 메모리 값 전체가 예약된다.
        _int(app["Memory"], "컨테이너 메모리", 6, memory if "MemoryReservation" in app else memory - 1)
    if "MemoryReservation" in app:
        _int(app["MemoryReservation"], "컨테이너 메모리 예약량", 6, app.get("Memory", memory) - 1)
    mount, = linux["Tmpfs"]
    _require({"nosuid", "nodev"}.issubset(mount["MountOptions"]), "임시 파일의 마운트 옵션을 확인하세요.")
    _int(mount["Size"], "임시 파일 크기", 1, memory)
    _int(linux["SharedMemorySize"], "공유 메모리 크기", 1, memory)
    log = app["LogConfiguration"]
    options = log["Options"]
    _require(log["LogDriver"] == "awslogs" and options["awslogs-group"] == _ref("Logs")
             and options["awslogs-region"] == _ref("AWS::Region") and options["awslogs-stream-prefix"] == "inference",
             "태스크의 로그 그룹, 리전과 스트림 접두어를 확인하세요.")
    _health(props, app)
    return _image(document, app, expected_env)


def review(document, *, expected_env=None, startup_seconds=None):
    """현재 설계의 고정 경로를 확인한다. 측정한 환경을 주면 값까지 대조하되 결과에 노출하지 않는다."""
    try:
        _require(startup_seconds is None or type(startup_seconds) in (float, int), "기동 시간은 숫자여야 합니다.")
        props = _properties(document)
        limits = _hosts(document["Resources"], props)
        _network(document, props)
        image = _task(document, props, limits, expected_env)
        fleet = fleet_review.review(document, startup_seconds=startup_seconds)
        _require(fleet["planned_startup_limit_s"] >= 0, "유예 시간이 준비 검사 여유보다 짧습니다.")
        return dict(mode="offline", **limits, **image, **fleet)
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("배포 문서에 필수 항목이 없거나 형식이 다릅니다.") from exc


def check(text, images, *, expected_env=None, startup_seconds=None):
    """외부 연결 없이 공식 검사와 현행 배포 계약을 함께 확인한다."""
    try:
        _require(not kit.check_images(images), "공식 이미지 목록 검사를 통과하지 못했습니다.")
        policy = kit.check(text, list(images))
        _require(policy.ok and policy.security_points == kit.SECURITY_MAX and policy.ops_points == kit.OPS_MAX,
                 "공식 정책, 보안 또는 운영 검사를 통과하지 못했습니다.")
        result = review(kit.load_template(text), expected_env=expected_env, startup_seconds=startup_seconds)
        names = {kit.ALLOW["image_param_prefix"] + name for name in images}
        expected = {result["image_parameter"]} if result["custom_image"] else set()
        _require(names == expected and policy.gpu_max == result["gpu_max"],
                 "이미지 목록 또는 GPU 수가 단일 서비스 설정과 다릅니다.")
        return dict(**result, security_points=policy.security_points, ops_points=policy.ops_points,
                    max_hourly_usd=policy.max_hourly_usd)
    except (kit.TemplateError, AttributeError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("공식 검사에서 해석할 수 없는 템플릿 또는 이미지 목록입니다.") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path, nargs="?", default=ROOT / "exam/template.yaml")
    parser.add_argument("images", type=Path, nargs="?", default=ROOT / "exam/images.json")
    parser.add_argument("--expected-env", type=Path, help="실험에서 선택한 환경 변수 JSON 객체")
    parser.add_argument("--startup-seconds", type=float, help="태스크 시작부터 서비스 준비까지 걸린 초")
    args = parser.parse_args()
    try:
        expected = None
        if args.expected_env:
            expected = json.loads(args.expected_env.read_text(encoding="utf-8"))
            _require(isinstance(expected, dict), "환경 설정은 JSON 객체여야 합니다.")
        result = check(args.template.read_text(encoding="utf-8"), json.loads(args.images.read_text(encoding="utf-8")),
                       expected_env=expected, startup_seconds=args.startup_seconds)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
