"""현행 단일 ALB·ECS 데몬 구성의 기동 조건과 장애 판정 시간을 오프라인에서 검사한다."""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .policy_kit import template_check as kit
else:
    from policy_kit import template_check as kit


ROOT = Path(__file__).resolve().parent.parent


def exclusion_window(target):
    """같은 간격으로 검사하는 단일 ALB 노드 가정. 실제 라우팅 전파 시간은 제외한다."""
    interval = target.get("HealthCheckIntervalSeconds", 30)
    timeout = target.get("HealthCheckTimeoutSeconds", 5)
    failures = target.get("UnhealthyThresholdCount", 2)
    if (any(type(x) is not int for x in (interval, timeout, failures))
            or not 5 <= interval <= 300 or not 2 <= timeout <= 120
            or timeout >= interval or not 2 <= failures <= 10):
        raise ValueError("ALB 검사 간격, 응답 제한과 연속 실패 횟수를 확인하세요.")
    first, last = (failures - 1) * interval, failures * interval
    return {"fast_failure_s": [first, last], "no_reply_s": [first + timeout, last + timeout]}


def review(document, *, startup_seconds=None):
    """공식 검사기의 정책 통과 뒤에도 생길 수 있는 이 설계의 배치·연결 오류를 확인한다."""
    if startup_seconds is not None and (not math.isfinite(startup_seconds) or startup_seconds < 0):
        raise ValueError("기동 시간은 0 이상인 초 단위 값이어야 합니다.")
    resources = document["Resources"]
    service = resources["Service"]["Properties"]
    task = resources["Task"]["Properties"]
    launch = resources["HostTemplate"]["Properties"]["LaunchTemplateData"]
    host = resources["HostGroup"]["Properties"]
    target = resources["Targets"]["Properties"]
    listener = resources["Listener"]["Properties"]
    app = next((c for c in task["ContainerDefinitions"] if c["Name"] == "inference"), None)
    if not app:
        raise ValueError("inference 컨테이너를 찾을 수 없습니다.")
    deployment = service.get("DeploymentConfiguration", {})
    user_data = launch["UserData"]["Fn::Base64"]["Fn::Sub"]
    cluster = resources["Cluster"]["Properties"]["ClusterName"]["Fn::Sub"]
    attributes = {a["Key"]: a["Value"] for a in target.get("TargetGroupAttributes", [])}
    health = app.get("HealthCheck", {})
    grace = service.get("HealthCheckGracePeriodSeconds", 0)
    listener_ready = any(x.get("TargetGroupArn") == {"Ref": "Targets"}
                         and x.get("Type") == "forward" for x in listener.get("DefaultActions", []))
    linked = any(x.get("ContainerName") == app["Name"] and x.get("ContainerPort") == 8080
                 and x.get("TargetGroupArn") == {"Ref": "Targets"} for x in service.get("LoadBalancers", []))
    if (service.get("LaunchType") != "EC2" or service.get("SchedulingStrategy") != "DAEMON"
            or service.get("AvailabilityZoneRebalancing") != "DISABLED"
            or "DesiredCount" in service or deployment.get("MaximumPercent", 100) != 100
            or deployment.get("MinimumHealthyPercent", 0) >= 100):
        raise ValueError("한 호스트에 한 태스크를 교체할 수 있는 EC2 DAEMON 배포 설정이 필요합니다.")
    if (service.get("TaskDefinition") != {"Ref": "Task"} or service.get("Cluster") != {"Ref": "Cluster"}
            or host["LaunchTemplate"].get("LaunchTemplateId") != {"Ref": "HostTemplate"}
            or f"ECS_CLUSTER={cluster}" not in user_data.splitlines()
            or "ECS_ENABLE_GPU_SUPPORT=true" not in user_data.splitlines()
            or app.get("ResourceRequirements") != [{"Type": "GPU", "Value": "1"}]):
        raise ValueError("클러스터 지정과 호스트·태스크의 GPU 연결을 확인하세요.")
    if (task.get("NetworkMode") != "awsvpc" or target.get("TargetType") != "ip"
            or target.get("Port") != 8080 or target.get("Protocol") != "HTTP"
            or not any(port["ContainerPort"] == 8080 for port in app.get("PortMappings", []))
            or not listener_ready or not linked or "Listener" not in resources["Service"].get("DependsOn", [])):
        raise ValueError("ALB 리스너에서 awsvpc 태스크 IP의 8080 포트까지 연결을 확인하세요.")
    if (target.get("HealthCheckPath") != "/health"
            or "127.0.0.1:8080/health" not in " ".join(health.get("Command", []))
            or not 0 <= health.get("StartPeriod", 0) <= min(300, grace)):
        raise ValueError("ALB와 ECS의 준비 확인 주소와 유예 시간을 확인하세요.")
    if int(attributes.get("deregistration_delay.timeout_seconds", "300")) < 10:
        raise ValueError("정상 등록 해제 대기가 클라이언트 제한 시간 10초보다 짧습니다.")
    if not app.get("ReadonlyRootFilesystem") or not any(
            m.get("ContainerPath") == "/tmp" and "rw" in m.get("MountOptions", [])
            and "ro" not in m["MountOptions"] for m in app.get("LinuxParameters", {}).get("Tmpfs", [])):
        raise ValueError("읽기 전용 이미지에 쓰기 가능한 /tmp가 필요합니다.")
    window = exclusion_window(target)
    # 처음부터 정상인 대상은 1회면 충분하지만, 기동 중 이미 비정상이 된 대상도 고려한다.
    probe_wait = max(health.get("Interval", 30) + health.get("Timeout", 5),
                     target.get("HealthCheckIntervalSeconds", 30) * target.get("HealthyThresholdCount", 5)
                     + target.get("HealthCheckTimeoutSeconds", 5))
    margin = grace - probe_wait
    if startup_seconds is not None and startup_seconds > margin:
        raise ValueError(f"기동 {startup_seconds}초가 준비 확인 여유를 뺀 {margin}초를 초과합니다.")
    dimensions = {"LoadBalancer": {"Fn::GetAtt": ["Alb", "LoadBalancerFullName"]},
                  "TargetGroup": {"Fn::GetAtt": ["Targets", "TargetGroupFullName"]}}
    alarms = [res["Properties"] for res in resources.values() if res["Type"] == "AWS::CloudWatch::Alarm"]
    observed = any(p.get("MetricName") == "HealthyHostCount" and p.get("Namespace") == "AWS/ApplicationELB"
                   and p.get("Statistic") == "Minimum" and p.get("ComparisonOperator") == "LessThanThreshold"
                   and p.get("Threshold") == 2 and p.get("TreatMissingData") == "breaching"
                   and {d["Name"]: d["Value"] for d in p.get("Dimensions", [])} == dimensions
                   for p in alarms)
    return dict(**window, planned_startup_limit_s=margin, measured_startup_s=startup_seconds,
                healthy_floor_alarm=observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path, nargs="?", default=ROOT / "exam/template.yaml")
    parser.add_argument("--startup-seconds", type=float, help="태스크 시작부터 모델 준비까지 관측한 초")
    args = parser.parse_args()
    try:
        result = review(kit.load_template(args.template.read_text()), startup_seconds=args.startup_seconds)
    except (KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
