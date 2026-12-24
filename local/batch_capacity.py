"""evaluate.py 로그에서 측정한 크기의 완전한 배치만으로 3단계 처리 여력을 비교한다."""
import argparse
import json
import math
from pathlib import Path

from capacity import STAGES
from simulate import TIMEOUT

RPM = next(rpm for name, rpm, _ in STAGES if name == "3")
WORKERS = (8, 7)
DEADLINE_MS = TIMEOUT * 1000


def read_rows(paths):
    for path in paths:
        found = False
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.lstrip().startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} {number}행 JSON 오류") from exc
                if "batch" in row or "full_batch_model" in row:
                    found = True
                    yield row
        if not found:
            raise ValueError(f"{path}에 배치 측정값이 없습니다.")


def conditions(row):
    keys = ("device", "profile", "precision", "threads", "folded", "seed", "n")
    if any(k not in row for k in keys) or not isinstance(row.get("ms_per_image"), dict):
        raise ValueError("장치, 모델, 스레드, 시드와 계측 조건이 모두 필요합니다.")
    if (row["device"] not in ("cpu", "cuda:0") or row["precision"] not in ("fp32", "fp16")
            or not isinstance(row["profile"], str) or not row["profile"]
            or type(row["threads"]) is not int or row["threads"] < 1):
        raise ValueError("장치, 정밀도, 프로필과 스레드 수를 확인하세요.")
    return dict({k: row[k] for k in keys}, native=row.get("native"), runtime=row.get("runtime"),
                timings=bool(row["ms_per_image"]))


def stage3(rps):
    # evaluate.py는 초당 처리량을 소수 셋째 자리까지 기록하므로 경계에서는 판정을 보류한다.
    meets = {}
    for workers in WORKERS:
        demand = RPM / (60 * workers)
        meets[str(workers)] = None if abs(rps - demand) <= 0.0005 else rps > demand
    return meets


def summarize(row):
    batch, n, wrong = (row.get(k) for k in ("batch", "n", "wrong"))
    if (any(type(i) is not int for i in (batch, n, wrong))
            or not (1 <= batch <= 32 and 1 <= n <= 1000 and 0 <= wrong <= n)):
        raise ValueError("배치 크기, 연습 사진 수와 오답 수를 확인하세요.")
    accuracy = (n - wrong) / n
    observed = row.get("accuracy")
    if type(observed) not in (float, int) or not math.isclose(accuracy, observed):
        raise ValueError("기록된 정확도와 오답 수가 일치하지 않습니다.")
    over = row.get("images_over_model_deadline")
    if over is not None and (type(over) is not int or not 0 <= over <= n or over % batch not in (0, n % batch)):
        raise ValueError("추론 시간 초과 사진 수를 확인하세요.")

    model = row.get("full_batch_model")
    samples, partial = divmod(n, batch)
    if (not samples or not isinstance(model, dict) or type(model.get("samples")) is not int
            or model["samples"] != samples or row.get("partial_images") != partial):
        raise ValueError(f"배치 {batch}의 완전한 지연 표본 수와 나머지 사진 수를 확인하세요.")
    rps, p50, p95 = (model.get(key) for key in ("images_per_second", "p50_ms", "p95_ms"))
    if (not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in (rps, p50, p95))
            or p50 > p95 or (p95 > DEADLINE_MS and over == 0)):
        raise ValueError(f"배치 {batch}의 모델 처리량, 지연 분포와 시간 초과 수를 확인하세요.")

    def scenario(ms):
        # 백분위 지연을 매번 반복한다고 가정한 비교값이다. 평균 처리량은 별도 실측값을 쓴다.
        return dict(ms=ms, rps_if_repeated=round(batch * 1000 / ms, 3),
                    deadline_margin_ms=round(DEADLINE_MS - ms, 3))

    return dict(batch=batch, samples=samples, partial_images=partial, wrong=wrong,
                coordinate_accuracy=accuracy, coordinate_accuracy_ge_95=accuracy >= .95,
                images_over_model_deadline=over, p50=scenario(p50), p95=scenario(p95),
                model_rps_per_worker=rps, stage3_capacity_met=stage3(rps),
                stage3_max_mean_batch_ms={str(w): batch * w * 60000 / RPM for w in WORKERS})


def analyze(rows):
    settings = None
    results = {}
    for row in rows:
        current = conditions(row)
        if settings is not None and settings != current:
            diff = ", ".join(k for k in current if settings[k] != current[k])
            raise ValueError(f"비교 조건이 다릅니다 ({diff}).")
        settings = current
        summary = summarize(row)
        batch = summary["batch"]
        if batch in results:
            raise ValueError(f"배치 {batch} 기록이 중복됩니다. 실행별로 분석하세요.")
        results[batch] = summary
    if not results:
        raise ValueError("배치 측정값이 없습니다.")
    return dict(settings=settings, deadline_ms=DEADLINE_MS, stage3_rpm=RPM,
                required_rps_per_worker={str(w): round(RPM / (60 * w), 6) for w in WORKERS},
                batches=[results[b] for b in sorted(results)],
                notes=[
                    "동일 장비 8대 또는 장애 제외 후 7대에 균등 분배하고 매번 완전한 배치를 직렬 처리할 때의 낙관적 추정이다.",
                    "용량은 완전한 배치의 총 사진 수를 총 추론 시간으로 나눠 비교한다. 반올림 경계의 판정은 null이다.",
                    "p50·p95 반복값은 가정이며 표본이 적으면 꼬리 지연을 판단하기 어렵다. CPU 결과를 GPU로 환산하지 않는다.",
                    "좌표 정확도와 초과 사진 수는 마지막 불완전 배치까지 포함한다. 초과 수가 null이면 미기록이다.",
                    "디코딩, 배치 대기, 라우팅과 네트워크를 제외하므로 실제 10초 응답률과 복구 시간은 알 수 없다.",
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", help="같은 표본과 실행 조건의 evaluate.py 로그")
    args = parser.parse_args()
    try:
        report = analyze(read_rows(args.logs))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
