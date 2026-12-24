"""HTTP 발송·도착 시각과 단계별 실행 수를 TensorRT 장치 기록에 대조한다."""
import math

import l4_flow as suite
import l4_kernels_report as kernels
import l4_refine_report as refine


STEPS = {"det": {"det_prepare", "det_forward", "pick_boxes"},
         "pose": {"pose_prepare", "pose_forward", "coordinates"}}


def _timing(stats, count):
    keys = {"count", "mean_ms", "sum_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms"}
    if (not isinstance(stats, dict) or set(stats) != keys or type(stats["count"]) is not int
            or stats["count"] != count or count < 1
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in stats.values())
            or not stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"] <= stats["max_ms"]
            or stats["mean_ms"] > stats["max_ms"] + 1e-8
            or not math.isclose(stats["sum_ms"], stats["mean_ms"] * count, abs_tol=1e-8)):
        raise ValueError("처리 시간 표본 수, 총합 또는 분위수 순서가 다릅니다.")


def check_times(task, data):
    times = data["arrival_us"]
    schedule = suite.plan.TRANSITION if task["kind"] == "transition" else ((task["rps"], task["seconds"]),)
    elapsed, expected = 0, []
    for rate, seconds in schedule:
        expected.extend(elapsed + i / rate for i in range(rate * seconds))
        elapsed += seconds
    if not len(expected) == len(times) == len(data["records"]):
        raise ValueError("예정 발송 시각과 도착 시각의 수가 다릅니다.")
    lags = []
    for t, received, row in zip(expected, times, data["records"], strict=True):
        if type(received) is not int or not 0 <= received <= 1e6 * data["elapsed_s"] + 1.001:
            raise ValueError("측정 시간 밖의 응답이 있습니다.")
        # 응답 시각과 요청 지연을 각각 마이크로초로 반올림했으므로 최대 1µs의 차이가 난다.
        lags.append(received / 1e3 - row[2] - t * 1e3)
    if min(lags) < -.0011 or abs(max(lags) - data["max_send_lag_ms"]) > .00151:
        raise ValueError("응답 도착 시각과 발송 지연이 다릅니다.")
    steps = data["step_times"]
    split = task["policy"]["two_stage"]
    models = steps["model"]
    if set(models) != (set(STEPS) if split else {"model"}) or set(steps) != {"model", "http"}:
        raise ValueError("서버에 지정한 실행 단계와 수집 결과가 다릅니다.")
    for stage, sizes in models.items():
        if set(sizes) != set(data["batches"]):
            raise ValueError("처리 시간을 집계한 배치 크기가 다릅니다.")
        required = (STEPS[stage] if split else STEPS["det"] | STEPS["pose"]) | {"tail", "total"}
        for n, row in sizes.items():
            count = data["batches"][n]
            ops = row["operations"]
            if (any(type(row[k]) is not int for k in ("count", "images", "failed"))
                    or row["count"] != count or row["images"] != int(n) * count
                    or row["failed"] != 0 or set(ops) != required):
                raise ValueError("모델 단계별 실행 수가 다릅니다.")
            for value in ops.values():
                _timing(value, count)
            wall = sum(value["sum_ms"] for key, value in ops.items() if key != "total")
            if not math.isclose(wall, ops["total"]["sum_ms"], abs_tol=1e-7):
                raise ValueError("모델 계측 구간 길이 합계가 다릅니다.")
    # 즉시 거절한 503은 모델 작업 없이 반환된다. HTTP 레코드에서 모은 개수로만 평가한다.
    ok = sum(row[1] == 200 for row in data["records"])
    success = steps["http"].get("200", {"count": 0, "operations": {}})
    wanted = {"read", "decode", "queue", "inference_wait", "response"}
    if split:
        wanted.add("detector_wait")
    if (type(success["count"]) is not int or ok != success["count"]
            or ok and set(success["operations"]) != wanted):
        raise ValueError("서버 단계별 성공 기록과 HTTP 응답 수가 다릅니다.")
    for value in success["operations"].values():
        _timing(value, ok)


def check_evidence(record):
    task, config = record["task"], record["config"]
    if config != suite.configurations()[task["name"]]:
        raise ValueError("후보와 고정 엔진 설정이 다릅니다.")
    kernels.check_builder(config, record["runtime"], record["observed"]["placement"]["fast"])
    if "policy" in task and task.get("stage") != "duration":
        kernels.check_batches(record["data"], config["maximum"])
        check_times(task, record["data"])
    refine.check_evidence(record)


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
