"""도착과 배치 선택을 순서대로 재생해 임시 가속·지속 혼잡·두 엔진을 각각 대조한다."""
from collections import Counter
import math

import dual_evidence
import l4_reserve as suite
import l4_sweep as sweep
import reserve_runtime as runtime


def _same(left, right):
    return sweep.fingerprint(left) == sweep.fingerprint(right)


def replay(task, data, execution):
    """도착 수의 누계와 준비·대기 개수를 이용해 시각 반올림 없이 경로를 재구성한다."""
    policy = task.get("policy", {})
    strategy = policy.get("strategy", "guard")
    if policy.get("spare") != runtime.STRATEGIES[strategy]:
        raise ValueError("대기열 가속 정책이 다릅니다.")
    routes = runtime.Routes(strategy)
    times, decisions = data["arrivals"], data["decisions"]
    direct = task["kind"] in ("validation", "screen")
    expected = (routes.trigger if task["kind"] == "screen" else 0) if direct else data["planned"]
    if (not isinstance(times, list) or len(times) != expected or not isinstance(decisions, list)
            or any(type(t) not in (float, int) or not math.isfinite(t) or t < 0 for t in times)
            or direct and any(t != 0 for t in times)
            or not direct and times and times[-1] - times[0] > data["elapsed_s"] + 1e-6):
        raise ValueError("직접 검사 또는 HTTP 원본의 도착 시각이 다릅니다.")
    amounts = {"normal": 0, "busy": 0}
    batches = {k: Counter() for k in amounts}
    start = 0
    inferred = 0

    def advance(position):
        nonlocal start
        while start < position:
            amounts[routes.arrival(times[start])] += 1
            start += 1

    for position, n, waiting, mode in decisions:
        if (type(position) is not int or not start <= position <= expected or type(n) is not int or not 1 <= n <= 4
                or direct and (waiting is not None or position != expected)
                or not direct and (type(waiting) is not int or waiting < 0 or inferred + n > position
                                   or waiting > position - inferred - n or n + waiting > 12)):
            raise ValueError("배치 결정 시점의 실제 요청 수와 준비·대기 수가 다릅니다.")
        advance(position)
        if mode != routes.choose(n, backlog=waiting):
            raise ValueError("실제 요청에 선택된 엔진과 규칙 재생 결과가 다릅니다.")
        batches[mode][str(n)] += 1
        routes.complete(n, 0)
        inferred += n
    advance(expected)
    if (not _same(routes.report(), execution["routes"]) or not _same(routes.summary(), execution["demand"])
            or not _same(batches, execution["batches"])):
        raise ValueError("재구성한 부하 전환이나 엔진별 사진 수가 다릅니다.")
    if not direct and any(execution["admission"][k] != v for k, v in amounts.items()):
        raise ValueError("서버가 접수한 대기열별 요청 수와 다릅니다.")


def check_evidence(record):
    import l4_http
    try:
        task, data = record["task"], record["data"]
        if "key" in record:
            expected = suite.tasks()[record["key"]]
        else:
            # 장시간 실행은 한 정책의 직접 실행과 전체 HTTP 두 기록만 존재한다.
            state = record["state"]
            if state["source"] != suite.SUITE or state["suite"] != "endurance":
                raise ValueError("연속 측정의 정책 식별자가 예비 경로와 다릅니다.")
            plan = suite.tasks()
            transition = plan["transition-" + state["candidate"]]
            name, n = transition["name"], transition["batch"]
            expected = (plan[f"final-{name}-b{n}"] if task["kind"] == "validation"
                        else dict(kind="http", name=name, batch=n, stage="duration", policy=transition["policy"]))
        if not _same(expected, task):
            raise ValueError("전환과 접수 검증용 계획이 아닙니다.")
        dual_evidence.check_evidence(record, suite.configurations()[task["name"]])
        l4_http.check_arrivals(task, data)
        replay(task, data, record["observed"]["execution"])
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("부하 신호 원본이 불완전합니다.") from exc


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
