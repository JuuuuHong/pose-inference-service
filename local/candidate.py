"""공식 검사기로 탄력적 GPU 구성 후보를 검증한다. 파일은 local/results/ 아래에만 쓴다."""
import argparse
import json
from pathlib import Path

import yaml

import finish_runtime
import flow_runtime
import kernel_runtime
import l4_plan
import mixed_runtime
import trt_pipeline
from elastic import (LOW_PERIODS, RESERVE_LOW_PERIODS, SCALE_IN, SCALE_OUT, SIGNAL_NAMESPACE, SIGNAL_VARIABLE,
                     demand_drop_metrics, quiet_alarm, scale_out, scale_out_alarm, surge_alarm)
from policy_kit import template_check as kit

ROOT = Path(__file__).resolve().parent.parent
PROFILES = ("base", "layout", "fold", "both", "fused", "filtered", "compact", "postprocess", "direct")
# 선별 실험의 이름과 실제 ORT 서비스 이미지가 받는 실행 방식은 다르다.
FOCUS_NAMES = {"direct-trt-fp16": "trt", "direct-trt-fp16-graph": "trt-graph",
               "cuda-levels": "levels", "trt-fp16-levels": "levels-trt"}
REFINE_NAMES = {"direct-trt-" + name: name for name in trt_pipeline.profiles()}
FINISH_NAMES = finish_runtime.SERVICES
# mixed의 PyTorch 네 설정은 별도 실행 이미지가 필요하다. ORT 서비스가 직접 받는 이름만 연결한다.
MIXED_NAMES = mixed_runtime.SERVICES
KERNEL_NAMES = kernel_runtime.SERVICES
FLOW_NAMES = flow_runtime.SERVICES
EXPERIMENTS = {"focus": FOCUS_NAMES, "refine": REFINE_NAMES, "finish": FINISH_NAMES,
               "mixed": MIXED_NAMES, "kernels": KERNEL_NAMES, "flow": FLOW_NAMES}
EXPERIMENT_NAMES = {service: name for profiles in EXPERIMENTS.values() for service, name in profiles.items()}


def graph_sizes(values, batch):
    """활성화만 지정하면 작은 동적 배치와 최대 배치를 우선해 그래프 수를 제한한다."""
    if type(values) is bool:
        if not values:
            return ()
        values = tuple(range(1, batch + 1)) if batch <= 6 else (1, 2, 3, 4, max(5, batch // 2), batch)
    if (not isinstance(values, (list, tuple)) or len(values) > 6
            or any(type(n) is not int or not 1 <= n <= min(batch, 16) for n in values)
            or len(set(values)) != len(values)):
        raise ValueError("그래프 크기는 최대 배치 이하이며 1~16의 서로 다른 정수 최대 6개여야 합니다.")
    return tuple(sorted(values))


def experiment(backend):
    """실제 서비스 이름에 대응하는 측정 계획만 불러온다."""
    if backend in FLOW_NAMES:
        import l4_flow as suite
    elif backend in KERNEL_NAMES:
        import l4_kernels as suite
    elif backend in MIXED_NAMES:
        import l4_mixed as suite
    elif backend in FINISH_NAMES:
        import l4_finish as suite
    elif backend in REFINE_NAMES:
        import l4_refine as suite
    else:
        import l4_focus as suite
    return suite


def ort_policies(backend):
    """실험에 정의된 설정만 열거한다. 실제 측정 완료 여부는 보고서에서 따로 확인한다."""
    if isinstance(backend, str) and backend in EXPERIMENT_NAMES:
        suite = experiment(backend)
        for _, task in suite.tests(EXPERIMENT_NAMES[backend]):
            if task["kind"] == "transition":
                yield dict(task["policy"], backend=backend)
    elif backend in l4_plan.ALL_ORT:
        yield from l4_plan.policies(backend, l4_plan.ORT_BATCH)


def same_policy(actual, expected):
    # 파이썬에서 참과 정수 1이 같게 비교되는 경우도 구분한다.
    return actual == expected and all(type(actual[k]) is type(v) for k, v in expected.items())


def _ort_environment(result):
    """실험 설정을 서버 변수로 옮긴다. 선별 실험도 정해진 최대 배치와 대기열만 허용한다."""
    backend = result.get("backend")
    if isinstance(backend, str) and backend in EXPERIMENT_NAMES:
        result = {"two_stage": False, "admission_ms": 0, **result}
    if not any(same_policy(result, policy) for policy in ort_policies(backend)):
        raise ValueError("ONNX Runtime에서 검증할 수 없는 실행 장치, 배치 또는 대기 설정입니다.")
    extra = {}
    if result.get("two_stage"):
        extra["ORT_PIPELINE"] = 1
    if result.get("admission_ms"):
        extra["ADMISSION_MS"] = result["admission_ms"]
    return dict(ORT_BACKEND=result["backend"], BATCH_SIZE=result["batch"], MAX_PENDING_BATCHES=result["queue"],
                WAIT_MS=2, ADAPTIVE_WAIT=1, OVERLOAD_WAIT_MS=result["overload_wait_ms"], OVERLOAD_WINDOW_MS=100,
                **extra)


def candidate_from_result(image, result, *, reserve=True, minimum=2, runtime=None):
    """측정에서 선정한 단일 설정을 8대 선기동 후보에 적용한다. 제출 템플릿의 시작 대수는 elastic.START다."""
    required = {"profile", "precision", "batch", "batch_pixels", "preconvert_half", "detector_graph",
                "pose_graph", "prefetch", "queue", "overload_wait_ms", "compile_features"}
    optional = {"wait_ms", "adaptive_wait", "overload_window_ms"}
    if not image or not isinstance(result, dict):
        raise ValueError("측정 설정 JSON 객체와 공개 이미지 주소가 필요합니다.")
    if "backend" in result:
        rendered = _render(image, minimum, reserve, _ort_environment(result))
        if runtime is not None:
            if runtime not in ("ort-cuda", "ort-runtime"):
                raise ValueError("ONNX 정책용 런타임을 확인하세요.")
            from startup_review import assess
            result = assess(kit.load_template(rendered[0]), runtime)
            if result["issues"]:
                raise ValueError(f"실행 단계와 템플릿이 호환되지 않습니다. {result['issues']}")
        return rendered
    if runtime not in (None, "torch"):
        raise ValueError("PyTorch 측정 설정에는 PyTorch 이미지가 필요합니다.")
    if "rate_switch" in result:
        expected, = l4_plan.policies(l4_plan.ADAPTIVE, 8)
        if not same_policy(result, expected):
            raise ValueError("접수 빈도에 따른 정밀도 전환 정책이 측정 조건과 다릅니다.")
        return _render(image, minimum, reserve, dict(DEVICE="cuda:0", PRECISION="fp16", MODEL_PROFILE="direct",
                       RATE_SWITCH=1, BATCH_SIZE=8, MAX_PENDING_BATCHES=0, WAIT_MS=2, ADAPTIVE_WAIT=1,
                       OVERLOAD_WAIT_MS=35, OVERLOAD_WINDOW_MS=100))
    missing, unknown = required - result.keys(), result.keys() - required - optional
    if missing or unknown:
        raise ValueError(f"측정 설정에 누락된 항목 {sorted(missing)}, 알 수 없는 항목 {sorted(unknown)}")
    options = dict(result)
    if options.pop("compile_features") is not False:
        raise ValueError("compile_features는 측정 전용입니다. false인 설정을 선택하세요.")
    for key in ("detector_graph", "pose_graph"):
        if type(options[key]) is not bool:
            raise ValueError(f"{key}는 true 또는 false여야 합니다.")
        options[key + "_batches"] = options.pop(key)
    return candidate(image, minimum=minimum, reserve=reserve, **options)


def candidate(image=None, precision="fp32", batch=4, minimum=2, *, reserve=False, queue=1, profile="base",
              batch_pixels=False, preconvert_half=False, detector_graph_batches=(), pose_graph_batches=(),
              prefetch=False, wait_ms=2, adaptive_wait=True, overload_wait_ms=0, overload_window_ms=100):
    if type(batch) is not int or not 1 <= batch <= 32 or precision not in ("fp32", "fp16"):
        raise ValueError("배치 크기 또는 정밀도가 잘못되었습니다.")
    if profile not in PROFILES or type(queue) is not int or queue not in (0, 1):
        raise ValueError("모델 설정과 추가 대기 배치를 확인하세요.")
    if any(type(flag) is not bool for flag in (batch_pixels, preconvert_half, prefetch, adaptive_wait)):
        raise ValueError("기능 선택 값은 true 또는 false여야 합니다.")
    if (any(type(t) not in (int, float) for t in (wait_ms, overload_wait_ms, overload_window_ms))
            or not 0 <= wait_ms <= 50 or not 0 <= overload_wait_ms <= 50 or not 0 < overload_window_ms <= 1000):
        raise ValueError("대기는 0~50ms, 과부하 적용 구간은 0 초과 1000ms 이하여야 합니다.")
    if overload_wait_ms and (queue or not adaptive_wait):
        raise ValueError("과부하 대기는 추가 대기 배치 없이 적응형 모드에서만 지원합니다.")
    det_sizes = graph_sizes(detector_graph_batches, batch)
    pose_sizes = graph_sizes(pose_graph_batches, batch)
    if (det_sizes or pose_sizes or batch_pixels or preconvert_half) and profile != "direct":
        raise ValueError("그래프, 일괄 전처리와 가중치 사전 변환은 direct에서만 지원합니다.")
    if pose_sizes and not batch_pixels:
        raise ValueError("관절 그래프에는 일괄 전처리가 필요합니다.")
    if preconvert_half and precision != "fp16":
        raise ValueError("가중치 사전 변환에는 fp16이 필요합니다.")
    if not image and (profile != "base" or queue != 1 or batch != 4 or precision != "fp32"
                      or prefetch or wait_ms != 2 or not adaptive_wait or overload_wait_ms or overload_window_ms != 100):
        raise ValueError("기준 이미지에는 커스텀 서버 설정을 적용할 수 없습니다.")
    env = dict(DEVICE="cuda:0", PRECISION=precision, BATCH_SIZE=batch, MODEL_PROFILE=profile,
               MAX_PENDING_BATCHES=queue, WAIT_MS=wait_ms, ADAPTIVE_WAIT=int(adaptive_wait),
               OVERLOAD_WAIT_MS=overload_wait_ms, OVERLOAD_WINDOW_MS=overload_window_ms,
               DETECTION_PREFETCH=int(prefetch), BATCH_PIXELS=int(batch_pixels),
               PRECONVERT_HALF=int(preconvert_half))
    for name, sizes in (("DETECTOR_GRAPH_BATCHES", det_sizes), ("POSE_GRAPH_BATCHES", pose_sizes)):
        if sizes:
            env[name] = ",".join(map(str, sizes))
    return _render(image, minimum, reserve, env)


def _reference_form(base):
    """제출 템플릿에 맞춤 이미지를 연결한 뒤에도 후보는 기준 이미지 형태에서 만들기 시작한다.

    연결하면 파라미터 ReferenceImageUri가 ImagePose로 바뀌고, 환경 변수를 쓰는 이미지면 추론 컨테이너에
    Environment가 생긴다. 이 세 곳만 되돌리므로 연결 전후에 만드는 후보 템플릿은 같다.
    """
    params = base["Parameters"]
    container = base["Resources"]["Task"]["Properties"]["ContainerDefinitions"][0]
    # 이미지 연결만 되돌린 템플릿에도 환경 변수가 남아 있을 수 있다. 어느 형태든 후보는 환경 변수 없이 시작한다.
    if "ReferenceImageUri" in params:
        container.pop("Environment", None)
        return
    if [k for k in params if k.startswith("Image")] != ["ImagePose"] or container["Image"] != {"Ref": "ImagePose"}:
        raise ValueError("제출 템플릿의 이미지 연결 형태를 알 수 없습니다.")
    base["Parameters"] = {("ReferenceImageUri" if k == "ImagePose" else k): v for k, v in params.items()}
    container["Image"] = {"Ref": "ReferenceImageUri"}
    container.pop("Environment", None)


def _render(image, minimum, reserve, env, start=None, signal=False):
    """이미지마다 다른 환경변수를 공통 GPU 서비스에 연결하고 공식 검사기로 확인한다.

    start는 처음 띄울 대수다. 정하지 않으면 reserve일 때 8대, 아니면 최소 대수다.
    """
    if type(minimum) is not int or not 2 <= minimum <= 8 or type(reserve) is not bool:
        raise ValueError("최소 대수와 선기동 여부를 확인하세요.")
    if start is None:
        start = 8 if reserve else minimum
    if type(start) is not int or not minimum <= start <= 8:
        raise ValueError("처음 띄울 대수를 확인하세요.")
    if image is not None and (not isinstance(image, str) or not image.strip()):
        raise ValueError("공개 이미지 주소를 확인하세요.")
    base = kit.load_template((ROOT / "exam/template.yaml").read_text())
    _reference_form(base)
    base["Description"] = "Internal ALB and request-based GPU scaling"
    resources = base["Resources"]
    for name in ("DemandDropAlarm", "QuietAlarm", "SurgeAlarm"):
        resources.pop(name, None)
    hosts = resources["HostGroup"]
    hosts["Properties"].update(MinSize=str(minimum), DesiredCapacity=str(start))
    resources["HealthyFloorAlarm"]["Properties"]["Threshold"] = minimum
    service = resources["Service"]["Properties"]
    service.pop("DesiredCount", None)
    service["SchedulingStrategy"] = "DAEMON"
    service["DeploymentConfiguration"].update(MinimumHealthyPercent=0, MaximumPercent=100)
    for name, comparison, threshold, periods, size in [
        ("ScaleOut", "GreaterThanOrEqualToThreshold", SCALE_OUT, 1, 8),
        ("ScaleIn", "LessThanThreshold", SCALE_IN, RESERVE_LOW_PERIODS if reserve else LOW_PERIODS, minimum),
    ]:
        resources[name] = {
            "Type": "AWS::AutoScaling::ScalingPolicy",
            "Properties": scale_out(size) if name == "ScaleOut" else {
                "AutoScalingGroupName": {"Ref": "HostGroup"}, "PolicyType": "SimpleScaling",
                "AdjustmentType": "ExactCapacity", "ScalingAdjustment": size, "Cooldown": "60",
            },
        }
        resources[name + "Alarm"] = {
            "Type": "AWS::CloudWatch::Alarm",
            "Properties": {
                "AlarmName": {"Fn::Sub": "exam-r${RunId}-" + name},
                "Namespace": "AWS/ApplicationELB", "MetricName": "RequestCount", "Statistic": "Sum",
                "Dimensions": [{"Name": "LoadBalancer", "Value": {"Fn::GetAtt": ["Alb", "LoadBalancerFullName"]}}],
                "Period": 60, "EvaluationPeriods": periods, "ComparisonOperator": comparison,
                "Threshold": threshold, "TreatMissingData": "notBreaching", "AlarmActions": [{"Ref": name}],
            },
        }
    if reserve:
        # 몰리기 시작한 것과 혼잡이 끝난 것을 호스트 신호로 먼저 알고 늘리고 줄인다. 그 신호를 쓰는 확대 경보와 한 묶음이다.
        resources["ScaleOutAlarm"]["Properties"] = scale_out_alarm()
        resources["SurgeAlarm"] = {"Type": "AWS::CloudWatch::Alarm", "Properties": surge_alarm()}
        resources["QuietAlarm"] = {"Type": "AWS::CloudWatch::Alarm", "Properties": quiet_alarm()}
        resources["DemandDropAlarm"] = {
            "Type": "AWS::CloudWatch::Alarm",
            "Properties": {
                "AlarmName": {"Fn::Sub": "exam-r${RunId}-demand-drop"},
                "ComparisonOperator": "GreaterThanOrEqualToThreshold", "Threshold": 1,
                "EvaluationPeriods": 1, "TreatMissingData": "notBreaching",
                "AlarmActions": [{"Ref": "ScaleIn"}],
                "Metrics": demand_drop_metrics(minimum),
            },
        }
    images = {}
    if image:
        images["Pose"] = image
        base["Parameters"]["ImagePose"] = base["Parameters"].pop("ReferenceImageUri")
        task = resources["Task"]["Properties"]["ContainerDefinitions"][0]
        task["Image"] = {"Ref": "ImagePose"}
        entries = [{"Name": name, "Value": str(value)} for name, value in env.items()]
        if signal:
            # 신호를 보낼 지표 이름 공간. 신호를 내지 않는 이미지에서는 경보가 요청 수만 본다.
            if not reserve:
                raise ValueError("호스트 신호는 Quiet 경보가 있는 구성에서만 씁니다.")
            entries.insert(0, {"Name": SIGNAL_VARIABLE, "Value": {"Fn::Sub": SIGNAL_NAMESPACE}})
        if entries:
            task["Environment"] = entries
    text = yaml.safe_dump(base, allow_unicode=True, sort_keys=False)
    errors = kit.check_images(images)
    report = kit.check(text, list(images))
    if errors or not report.ok or not all(row["passed"] for row in report.security + report.ops):
        raise ValueError((errors, report.violations, report.security, report.ops))
    return text, images, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--image", default=None, help="공개 이미지 주소가 있을 때만 입력")
    parser.add_argument("--result", type=Path, help="선정한 서버 설정 JSON 한 건. 기본 8대 선기동")
    parser.add_argument("--runtime", choices=("torch", "ort-cuda", "ort-runtime"),
                        help="측정 후보와 대조할 실제 이미지의 빌드 단계")
    parser.add_argument("--precision", choices=("fp32", "fp16"))
    parser.add_argument("--batch", type=int)
    parser.add_argument("--minimum", type=int)
    parser.add_argument("--reserve", action="store_true")
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--queue", type=int, choices=(0, 1))
    parser.add_argument("--batch-pixels", action="store_true")
    parser.add_argument("--preconvert-half", action="store_true")
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--wait-ms", type=float)
    parser.add_argument("--fixed-wait", action="store_false", dest="adaptive_wait")
    parser.add_argument("--overload-wait-ms", type=float)
    parser.add_argument("--overload-window-ms", type=float)
    for name in ("detector", "pose"):
        group = parser.add_mutually_exclusive_group()
        group.add_argument(f"--{name}-graph", action="store_true", dest=f"{name}_graph_batches")
        group.add_argument(f"--{name}-graph-batches", type=int, nargs="+")
    options = vars(parser.parse_args(argv))
    source = options.pop("result", None)
    try:
        if source is not None:
            if options.keys() - {"image", "reserve", "minimum", "runtime"}:
                parser.error("--result와 수동 추론 설정을 함께 지정할 수 없습니다.")
            options.setdefault("reserve", True)
            text, images, report = candidate_from_result(result=json.loads(source.read_text()), **options)
        else:
            if "runtime" in options:
                parser.error("--runtime은 --result의 측정 정책과 함께 사용합니다.")
            text, images, report = candidate(**options)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    path = ROOT / "local/results" / (("custom" if images else "elastic") + ("-reserve" if options.get("reserve") else ""))
    path.mkdir(parents=True, exist_ok=True)
    (path / "template.yaml").write_text(text)
    (path / "images.json").write_text(json.dumps(images) + "\n")
    print(path, report.security_points, report.ops_points, report.gpu_max, report.max_hourly_usd)
    if images:
        print("맞춤 이미지의 실제 기동은 미확인입니다. 선택한 실행 단계", options.get("runtime", "미지정"))


if __name__ == "__main__":
    main()
