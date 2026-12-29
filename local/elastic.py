"""ASG 확장 후보와 동일한 임계값으로 부하 및 과금 대수를 추정한다."""
from dataclasses import dataclass

# 제출 템플릿이 처음 띄우는 GPU 호스트 수. 한 대가 초당 120장쯤 처리하므로(L4 실측), 한 대를 잃어도 남은 두 대가 초당
# 240장을 처리한다.
START = 3
# 분당 요청 수가 이 값(초당 100건) 이상이면 8대로 늘린다. 한 대를 잃고 남은 두 대가 처리하는 양의 40%쯤이다. 새 호스트가
# 준비되기까지 4~6분이 걸리므로 그동안 부하가 두 배가 되어도 버틸 만큼 일찍 늘린다.
SCALE_OUT = 6_000
# 지난 두 측정에서 쓴 확대 기준. 그때의 구성을 비교한 분석(아래 CapacityPlan과 lead_scaling, idle_safety 등)은 이 값으로 남긴다.
PAST_SCALE_OUT = 250
SCALE_IN = 200
LOW_PERIODS = 2
RESERVE_LOW_PERIODS = 20
DROP_MINIMUM = 5_000

# 호스트가 5초마다 보내는 신호(local/fused_service.py의 Pulse). Arrivals는 그 5초에 온 요청 수이고, Quiet은 혼잡을 겪은
# 호스트가 한가해지면 1이다. 로드 밸런서의 요청 수는 1~3분 늦게 나오므로, 몰리기 시작한 것과 혼잡이 끝난 것은 이 신호가
# 먼저 알린다.
SIGNAL_NAMESPACE = "exam-r${RunId}-inference"
SIGNAL_VARIABLE = "METRIC_NAMESPACE"
SIGNAL_SECONDS = 5
# 여섯 대 이상이 Quiet이면 줄인다. 두 대만 남으면 이 수에 못 미쳐 경보가 스스로 풀린다. 확대 경보를 쉬게 하는
# GROWN_HOSTS보다 한 대 많다. 신호가 일부 호스트에서만 오더라도, 줄일 만큼 왔다면 확대 경보는 이미 쉬고 있다.
QUIET_HOSTS = 6
QUIET_PERIOD = 10
# 신호가 30~40초 늦게 도착해도 놓치지 않도록 최근 여섯 구간(60초) 중 하나로 본다.
QUIET_PERIODS = 6
# 다섯 대분 이상의 신호가 오면 이미 늘린 뒤다. 처음 띄우는 START대로는 이 수에 못 미친다.
GROWN_HOSTS = 5
# 모든 호스트의 도착 수를 10초마다 더해 SCALE_OUT과 같은 속도(10초에 1,000건)면 바로 늘린다. 신호가 호스트마다 다른
# 때에 도착해 가장 최근 구간이 덜 찼을 수 있으므로 최근 세 구간 중 하나로 본다. 더 길게 보면 혼잡이 끝난 뒤에도 울려 있어
# Quiet 경보가 줄인 대수를 되돌린다. Quiet은 30초를 한가하게 보낸 뒤에야 1이 되므로 세 구간까지는 그럴 일이 없다.
SURGE_PERIOD = 10
SURGE_PERIODS = 3
# 요청 수만 보던 때처럼 가장 최근 값 하나로 판정한다. 여러 분을 보면 혼잡이 끝난 뒤에도 앞의 분 때문에 울려 있어,
# 신호가 없거나 모자랄 때 수요 급감 경보가 줄인 대수를 되돌린다.
SCALE_OUT_PERIODS = 1
# 그룹의 기본 대기 시간(초). 줄이는 정책은 단순 조정이라 그룹이 호스트를 띄우거나 끈 뒤 이 시간이 지나야 경보에 응한다.
# AWS 기본값 300초면 혼잡이 끝날 무렵에 호스트를 교체했거나 줄인 대수를 다시 늘렸을 때 급감 경보가 먼저 끝난다.
# 단계 조정인 확대 정책은 이 시간을 기다리지 않는다. 그 정책의 준비 시간 기본값이 이 값을 따라 0이 되지만, 정한
# 대수(8대)로 맞추는 정책이라 결과는 같다.
GROUP_COOLDOWN = 0

# 고부하와 저부하가 한 분에 섞이면 바로 전 분의 요청 수만으로는 급감을 놓칠 수 있다.
# CloudWatch의 DIFF_TIME과 동일하게 60초 간격이 아니면 연속 비교를 중단한다.
PREVIOUS_REQUESTS = "IF(DIFF_TIME(requests) == 60, requests - DIFF(requests), 0)"
_ASSUME_READY = object()


def scale_out(size):
    """확대 정책의 속성. 경보가 울리면 바로 size대로 늘린다.

    단순 조정(SimpleScaling)은 장애로 죽은 호스트를 교체하는 동안과 그 뒤 쿨다운 동안 새 확대를 미룬다. 단계 조정은
    그동안에도 경보에 반응한다.

    단계 조정은 최근 값들의 평균이 경보 기준에서 얼마나 떨어졌는지로 단계를 고른다. 몰리기 시작할 때는 세 구간 중 하나만
    기준을 넘어 경보가 울리고 평균은 기준에 못 미칠 수 있다. 기준 위의 단계만 두면 그 명령은 맞는 단계가 없어 버려질 수
    있으므로, 아래쪽에도 같은 대수의 단계를 둔다.
    """
    return {"AutoScalingGroupName": {"Ref": "HostGroup"}, "PolicyType": "StepScaling", "AdjustmentType": "ExactCapacity",
            "StepAdjustments": [{"MetricIntervalUpperBound": 0, "ScalingAdjustment": size},
                                {"MetricIntervalLowerBound": 0, "ScalingAdjustment": size}]}


def signal_metric(name="Quiet"):
    return {"Namespace": {"Fn::Sub": SIGNAL_NAMESPACE}, "MetricName": name,
            "Dimensions": [{"Name": "Service", "Value": "inference"}]}


def scale_out_expression():
    """확대 경보가 보는 값. 호스트 신호가 다섯 대분 이상 온 분(이미 늘린 뒤)은 0, 아니면 그 분의 요청 수다.

    확대 경보는 울려 있는 동안 매분 8대를 다시 명령한다. 요청 수가 늦게 나오므로 혼잡이 끝난 뒤에도 1~3분은 울려
    있어, 그대로 두면 호스트 신호로 먼저 줄인 대수를 곧바로 되돌린다. 신호가 전혀 없으면 rested가 0이라 요청 수
    그대로다.

    호스트 신호는 요청 수보다 먼저 도착한다. IF는 조건 지표의 값이 없는 시각에는 값을 내지 않으므로, 요청 수가 아직
    없는 분은 요청 수만 보던 때처럼 비어 있고 경보는 값이 있는 가장 최근 분으로 판정한다.
    """
    return "IF(requests, requests - (requests * rested), 0)"


def rested_expression():
    """신호가 다섯 대분 이상인 분이면 1이다.

    Quiet이 하나라도 있는 분까지 쉬게 하면, 2대로 줄인 뒤 매분 잠깐씩 몰리는 부하에 다시 늘리지 못한다. 줄이는
    기준(QUIET_HOSTS)이 이 기준보다 높아서, Quiet 경보가 줄이는 분에는 신호가 이미 다섯 대분을 넘는다.

    게시되지 않은 지표는 덧셈에서 0으로 처리된다(수요 급감 경보의 requests + elb5xx와 같은 규칙). 신호를 내지 않는
    이미지에서도 요청 수가 있는 분마다 값이 생기도록 요청 수에 0을 곱해 더한다.
    """
    grown = GROWN_HOSTS * 60 // SIGNAL_SECONDS
    return f"IF(((requests * 0) + beats) >= {grown}, 1, 0)"


def surge(requests, beats=None):
    """scale_out_expression과 같은 계산. 그 분에 게시되지 않은 값은 None으로 준다."""
    grown = GROWN_HOSTS * 60 // SIGNAL_SECONDS
    return 0 if (beats or 0) >= grown else requests


def scale_out_metrics():
    load_balancer = [{"Name": "LoadBalancer", "Value": {"Fn::GetAtt": ["Alb", "LoadBalancerFullName"]}}]
    requests = {"Namespace": "AWS/ApplicationELB", "MetricName": "RequestCount", "Dimensions": load_balancer}
    return [
        {"Id": "requests", "ReturnData": False, "MetricStat": {"Period": 60, "Stat": "Sum", "Metric": requests}},
        {"Id": "beats", "ReturnData": False,
         "MetricStat": {"Period": 60, "Stat": "SampleCount", "Metric": signal_metric()}},
        {"Id": "rested", "ReturnData": False, "Expression": rested_expression()},
        {"Id": "surge", "ReturnData": True, "Expression": scale_out_expression()},
    ]


def scale_out_alarm():
    return {"AlarmName": {"Fn::Sub": "exam-r${RunId}-ScaleOut"},
            "ComparisonOperator": "GreaterThanOrEqualToThreshold", "Threshold": SCALE_OUT,
            "EvaluationPeriods": SCALE_OUT_PERIODS, "TreatMissingData": "notBreaching",
            "AlarmActions": [{"Ref": "ScaleOut"}], "Metrics": scale_out_metrics()}


def surge_alarm():
    """몰리기 시작한 것을 호스트가 센 도착 수로 먼저 알고 늘린다.

    로드 밸런서의 요청 수로 울리는 확대 경보보다 1~5분 빠르다. 신호가 오지 않으면 그 경보가 같은 정책을 부른다.
    """
    return {"AlarmName": {"Fn::Sub": "exam-r${RunId}-surge"}, **signal_metric("Arrivals"), "Statistic": "Sum",
            "Period": SURGE_PERIOD, "EvaluationPeriods": SURGE_PERIODS, "DatapointsToAlarm": 1,
            "ComparisonOperator": "GreaterThanOrEqualToThreshold", "Threshold": SCALE_OUT * SURGE_PERIOD // 60,
            "TreatMissingData": "notBreaching", "AlarmActions": [{"Ref": "ScaleOut"}]}


def quiet_alarm():
    """호스트 QUIET_HOSTS대 이상이 Quiet인 10초가 최근 QUIET_PERIODS구간에 하나라도 있으면 줄인다."""
    return {"AlarmName": {"Fn::Sub": "exam-r${RunId}-quiet"}, **signal_metric(), "Statistic": "Sum",
            "Period": QUIET_PERIOD, "EvaluationPeriods": QUIET_PERIODS, "DatapointsToAlarm": 1,
            "ComparisonOperator": "GreaterThanOrEqualToThreshold",
            "Threshold": QUIET_HOSTS * QUIET_PERIOD // SIGNAL_SECONDS, "TreatMissingData": "notBreaching",
            "AlarmActions": [{"Ref": "ScaleIn"}]}


def demand_drop_expression(minimum=2):
    return (f"IF((requests > 0) AND ((requests + elb5xx) < {SCALE_IN}) AND (healthy >= {minimum}) AND "
            f"(DIFF_TIME(requests) == 60) AND ((previous >= {DROP_MINIMUM}) OR "
            f"((previous - DIFF(previous)) >= {DROP_MINIMUM})), 1, 0)")


DEMAND_DROP = demand_drop_expression()


def demand_drop_metrics(minimum):
    """선기동 후보의 급감 경보에서 최소 정상 대상 수를 실제 축소 목표와 맞춘다."""
    def query(identifier, name, stat, *, targets=False):
        # 지표마다 새 차원 목록을 생성해 템플릿에 YAML 앵커가 생기지 않도록 한다.
        dimensions = [{"Name": "LoadBalancer", "Value": {"Fn::GetAtt": ["Alb", "LoadBalancerFullName"]}}]
        if targets:
            dimensions.append({"Name": "TargetGroup", "Value": {"Fn::GetAtt": ["Targets", "TargetGroupFullName"]}})
        return {"Id": identifier, "ReturnData": False, "MetricStat": {
            "Period": 60, "Stat": stat,
            "Metric": {"Namespace": "AWS/ApplicationELB", "MetricName": name, "Dimensions": dimensions}}}

    return [
        query("requests", "RequestCount", "Sum"),
        query("elb5xx", "HTTPCode_ELB_5XX_Count", "Sum"),
        query("healthy", "HealthyHostCount", "Minimum", targets=True),
        {"Id": "previous", "ReturnData": False, "Expression": PREVIOUS_REQUESTS},
        {"Id": "drop", "ReturnData": True, "Expression": demand_drop_expression(minimum)},
    ]


def demand_dropped(history, requests, elb5xx, healthy, minimum):
    """오류 미게시만 0으로 계산한다. 정상 대상 지표가 없으면 단기 축소하지 않는다."""
    return (requests is not None and requests > 0 and requests + (elb5xx or 0) < SCALE_IN
            and healthy is not None and healthy >= minimum
            and any(value >= DROP_MINIMUM for value in history))


@dataclass
class CapacityPlan:
    """시작 대수는 reserve면 최대, 아니면 최소다. 지난 측정의 확대 기준(PAST_SCALE_OUT)으로 계산한다."""
    minimum: int
    maximum: int
    boot_seconds: int
    reserve: bool = False

    def __post_init__(self):
        if not 1 <= self.minimum <= self.maximum <= 8 or self.boot_seconds < 0:
            raise ValueError("최소·최대 대수 또는 기동 시간을 확인하세요.")
        self.billed = self.ready = self.maximum if self.reserve else self.minimum
        self.last_minute = None
        self.history = []
        self.ready_at = None
        self.low_periods = 0

    def minute(self, now, requests, *, elb5xx=None, healthy=_ASSUME_READY):
        if self.last_minute is not None and now != self.last_minute + 60:
            self.history.clear()
            self.low_periods = 0
        self.last_minute = now
        if requests is None:
            self.history.clear()
            self.low_periods = 0
            return
        # 기본 실험은 준비된 장비를 모두 정상으로 가정한다. 관측 누락은 명시적으로 None을 전달한다.
        if healthy is _ASSUME_READY:
            healthy = self.available(now)
        # 직전 1분 수요로 결정한다. 확장 요청부터 과금하고 기동이 끝나야 처리한다.
        self.low_periods = self.low_periods + 1 if requests < SCALE_IN else 0
        # 초기 여유 용량은 장기간 저부하 또는 급격한 수요 감소가 확인되면 회수한다.
        drop = self.reserve and demand_dropped(self.history, requests, elb5xx, healthy, self.minimum)
        self.history = [*self.history[-1:], requests]
        if requests >= PAST_SCALE_OUT and self.billed < self.maximum:
            self.billed = self.maximum
            self.ready_at = now + self.boot_seconds
        elif drop or self.low_periods >= (RESERVE_LOW_PERIODS if self.reserve else LOW_PERIODS):
            self.ready_at = None
            self.billed = self.ready = self.minimum

    def available(self, now):
        if self.ready_at is not None and now >= self.ready_at:
            self.ready = self.billed
            self.ready_at = None
        return self.ready
