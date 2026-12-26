"""ASG 확장 후보와 동일한 임계값으로 부하 및 과금 대수를 추정한다."""
from dataclasses import dataclass

# 제출 템플릿이 처음 띄우는 GPU 호스트 수. 1대를 잃어도 나머지가 1·2단계를 처리하고, 3단계 전까지 8대로 늘릴 시간이 있다.
START = 4
SCALE_OUT = 250
SCALE_IN = 200
LOW_PERIODS = 2
RESERVE_LOW_PERIODS = 20
DROP_MINIMUM = 5_000

# 고부하와 저부하가 한 분에 섞이면 바로 전 분의 요청 수만으로는 급감을 놓칠 수 있다.
# CloudWatch의 DIFF_TIME과 동일하게 60초 간격이 아니면 연속 비교를 중단한다.
PREVIOUS_REQUESTS = "IF(DIFF_TIME(requests) == 60, requests - DIFF(requests), 0)"
_ASSUME_READY = object()


def scale_out(size):
    """확대 정책의 속성. 경보가 울리면 바로 size대로 늘린다.

    단순 조정(SimpleScaling)은 장애로 죽은 호스트를 교체하는 동안과 그 뒤 쿨다운 동안 새 확대를 미룬다. 단계 조정은
    그동안에도 경보에 반응한다.
    """
    return {"AutoScalingGroupName": {"Ref": "HostGroup"}, "PolicyType": "StepScaling", "AdjustmentType": "ExactCapacity",
            "StepAdjustments": [{"MetricIntervalLowerBound": 0, "ScalingAdjustment": size}]}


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
    """시작 대수는 reserve면 최대, 아니면 최소다. 제출 템플릿처럼 START대로 시작하는 경우는 score_frontier의 initial로 본다."""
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
        if requests >= SCALE_OUT and self.billed < self.maximum:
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
