"""L4에서 받은 좌표를 로컬 연습 정답과 비교해 검증을 마친 정책만 정렬한다."""
import math
from collections import Counter, defaultdict
from statistics import mean

if __package__:
    from . import l4_plan as plan
    from .practice_loadtool_v1.loadtool import TIMEOUT_SEC, check_answer, pct
else:
    import l4_plan as plan
    from practice_loadtool_v1.loadtool import TIMEOUT_SEC, check_answer, pct


LIMIT_MS = TIMEOUT_SEC * 1000


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _judge(pair, expected, tolerance):
    # ID 불일치와 응답 형식 오류는 HTTP 수신 단계에서 두 좌표 모두 null로 기록된다.
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        return "bad_format"
    try:
        for axis, width in zip(pair, (2, 3)):
            if not isinstance(axis, (list, tuple)) or len(axis) != 133:
                return "bad_format"
            if any(not isinstance(p, (list, tuple)) or len(p) != width
                   or not all(_finite(x) for x in p) for p in axis):
                return "bad_format"
        response = dict(keypoints_2d=pair[0], keypoints_3d=pair[1])
        outcome, _ = check_answer(response, expected, tolerance)
        return outcome
    except OverflowError:
        return "bad_format"


def _percentiles(values):
    ordered = sorted(values)
    return {f"p{p}_ms": pct(ordered, p) if ordered else None for p in (50, 95, 99)}


def _accuracy(outcomes):
    correct = outcomes["ok"]
    wrong = outcomes["wrong"] + outcomes["bad_format"]
    return dict(correct=correct, wrong=wrong, bad_format=outcomes["bad_format"], judged=correct + wrong,
                accuracy=correct / (correct + wrong) if correct + wrong else None)


def _direct(task, data, answers, tolerance):
    n, size = task["n"], task["batch"]
    predictions = data["predictions"]
    model, decode = data["model_ms"], data["decode_ms"]
    if (not 1 <= n <= len(answers) or len(predictions) != n or size <= 0
            or len(model) != math.ceil(n / size) or len(decode) != len(model)):
        raise ValueError("사진, 좌표 또는 배치별 측정 수가 일치하지 않습니다.")
    if any(not _finite(t) or t < 0 for values in (model, decode) for t in values):
        raise ValueError("음수 또는 유한하지 않은 배치 시간입니다.")
    total = sum(model) + sum(decode)
    if not math.isfinite(total) or total <= 0 or not math.isfinite(n * 1000 / total):
        raise ValueError("전체 소요 시간을 확인하세요.")
    outcomes = Counter(_judge(pred, answers[i], tolerance) for i, pred in enumerate(predictions))
    # 나머지 배치에 속하는 실제 사진 수만 시간 초과로 센다.
    timed_out = sum(min(size, n - i * size) for i, (m, d) in enumerate(zip(model, decode))
                    if m + d > LIMIT_MS)
    return dict(n=n, partial_images=n % size, timeouts=timed_out, seconds=total / 1000,
                images_per_second=n * 1000 / total, decode_ms_per_image=sum(decode) / n,
                model_ms_per_image=sum(model) / n, **_accuracy(outcomes), **_percentiles(model))


def _http(task, data, answers, tolerance):
    records = data["records"]
    planned = int(task["rps"] * task["seconds"])
    lag = data.get("max_send_lag_ms", 0)
    if planned < 1 or not _finite(lag) or lag < 0:
        raise ValueError("발송 건수와 지연을 확인하세요.")
    valid = (data["schedule_ok"] is True and not data.get("expired", False) and lag <= 1000
             and len(records) == data["sent"] == data["planned"] == planned)
    outcomes, statuses = Counter(), Counter()
    ok_ms = []
    timeouts = 0
    for i, (index, status, latency, xy, xyz) in enumerate(records):
        if type(index) is not int or index != (task["offset"] + i) % len(answers):
            raise ValueError("발송 순서와 사진 번호가 일치하지 않습니다.")
        if (type(status) is not int or not (status == 0 or 100 <= status <= 599)
                or not _finite(latency) or latency < 0):
            raise ValueError("HTTP 상태 또는 지연이 잘못됐습니다.")
        statuses[status] += 1
        if latency > LIMIT_MS or status == 504:
            timeouts += 1
        elif status == 200:
            outcome = _judge((xy, xyz), answers[index], tolerance)
            outcomes[outcome] += 1
            if outcome == "ok":
                ok_ms.append(latency)
    counts = _accuracy(outcomes)
    # 구간별 백분위의 평균은 전체 백분위와 다르므로 정답 지연만 보관한다.
    return dict(stage=task["stage"], policy=dict(task["policy"]), rps=task["rps"], seconds=task["seconds"],
                offset=task["offset"], planned=planned, sent=len(records), schedule_ok=valid,
                max_send_lag_ms=lag, status_codes=dict(statuses), http_503=statuses[503],
                http_504=statuses[504], transport_errors=statuses[0], timeouts=timeouts,
                failed=len(records) - counts["judged"], ok_ms=ok_ms,
                success_rate=len(ok_ms) / len(records) if records else None,
                **counts, **_percentiles(ok_ms))


def score(task, data, answers, tolerance):
    """개별 실험을 판정한다. 원본 좌표와 입력 사진은 판정 결과에 넣지 않는다."""
    kind = task["kind"]
    if not answers:
        raise ValueError("연습 정답이 필요합니다.")
    if kind in ("screen", "validation"):
        result = _direct(task, data, answers, tolerance)
    elif kind == "http":
        result = _http(task, data, answers, tolerance)
    else:
        raise ValueError("알 수 없는 실험 종류입니다.")
    return dict(kind=kind, name=task["name"], batch=task["batch"], **result)


def rank(scores):
    """비교 순위와 무실패 목표를 분리해, 탈락한 설정도 분석할 수 있게 한다."""
    validations = defaultdict(list)
    groups = defaultdict(list)
    screens = defaultdict(list)
    transitions = defaultdict(list)
    for result in scores.values():
        key = result["name"], result["batch"]
        if result["kind"] == "validation":
            validations[key].append(result)
        elif result["kind"] == "screen":
            screens[result["name"]].append(result)
        elif result["kind"] == "transition":
            transitions[key, tuple(sorted(result["policy"].items()))].append(result["stages"])
        elif result["kind"] == "http":
            groups[key, tuple(sorted(result["policy"].items()))].append(result)

    rows = []
    for ((name, batch), values), stages in groups.items():
        checks = validations[name, batch]
        if len(checks) != 1:
            continue
        check = checks[0]
        if check["n"] != plan.COUNT or check["accuracy"] < .95 or check["timeouts"]:
            continue
        policy = dict(values)
        if name in plan.ALL_ORT:
            if batch != plan.ORT_BATCH:
                continue
        elif name == plan.ADAPTIVE:
            if batch != 8:
                continue
        elif name not in plan.variants():
            continue
        if policy not in plan.policies(name, batch):
            continue
        by_stage = {row["stage"]: row for row in stages}
        starts = plan.offsets()
        if (len(stages) != len(plan.RATES) or any(
                stage not in by_stage or not by_stage[stage]["schedule_ok"]
                or by_stage[stage]["rps"] != rate or by_stage[stage]["seconds"] != plan.SECONDS
                or by_stage[stage]["offset"] != starts[stage] for stage, rate in plan.RATES)):
            continue
        judged = sum(row["judged"] for row in stages)
        correct = sum(row["correct"] for row in stages)
        if not judged or correct / judged < .95:
            continue
        # 한 대 이탈 부하는 합산 정확도에는 넣지만 평상시 성공률과 지연에서는 분리한다.
        normal = [row for row in stages if row["stage"] != "loss"]
        # 503 등은 정확도 분모에서 빠지므로 보낸 요청 전부를 별도로 대조한다.
        blocked = []
        if check["correct"] != plan.COUNT:
            blocked.append("validation")
        if name == plan.ADAPTIVE:
            for size in plan.ADAPTIVE_CHECKS:
                rows_for_size = validations[name, size]
                if (len(rows_for_size) != 1 or rows_for_size[0]["n"] != plan.COUNT
                        or rows_for_size[0]["correct"] != plan.COUNT or rows_for_size[0]["timeouts"]):
                    blocked.append(f"validation-b{size}")
            if sorted(s["batch"] for s in screens[name]) != list(range(1, 9)):
                blocked.append("screen-missing")
        for screen in screens[name]:
            if screen["batch"] <= batch and (screen["wrong"] or screen["timeouts"]):
                blocked.append(f"screen-b{screen['batch']}")
        for stage, row in by_stage.items():
            if row["correct"] != row["planned"]:
                blocked.append(stage)
        # 동일 모델도 배치·대기 정책이 다르면 전환 성공을 공유하지 않는다.
        runs = transitions.get(((name, batch), values), ())
        consecutive = runs[0] if len(runs) == 1 else ()
        expected = [(label, int(rate * seconds)) for label, (rate, seconds)
                    in zip(("before", "loss", "return"), plan.TRANSITION, strict=True)]
        if [(row["stage"], row["planned"]) for row in consecutive] != expected:
            blocked.append("transition-missing")
        for row in consecutive:
            if not row["schedule_ok"] or row["correct"] != row["planned"]:
                blocked.append("transition-" + row["stage"])
        fields = ("planned", "sent", "correct", "wrong", "failed", "http_503", "timeouts",
                  "success_rate", "accuracy", "p50_ms", "p95_ms", "p99_ms")
        summary = {stage: {k: result[k] for k in fields} for stage, result in by_stage.items()}
        rows.append(dict(name=name, batch=batch, policy=policy, validation_accuracy=check["accuracy"],
                         blocked_by=blocked,
                         accuracy=correct / judged, success_rate=mean(row["success_rate"] for row in normal),
                         loss_success_rate=by_stage["loss"]["success_rate"], stages=summary,
                         **_percentiles(ms for row in normal for ms in row["ok_ms"])))

    def order(row):
        latency = tuple(row[k] if row[k] is not None else math.inf for k in ("p95_ms", "p99_ms", "p50_ms"))
        return (-row["success_rate"], *latency, row["name"], row["batch"], tuple(row["policy"].items()))

    return sorted(rows, key=order)
