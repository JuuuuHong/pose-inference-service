"""기록된 L4 측정 결과만 읽어 처리량, 오답, 추론 지연과 병목을 비교한다."""
import argparse
import json
import math
from pathlib import Path

from batch_capacity import stage3, summarize
from capacity import STAGES
from l4_worker import BATCHES, CONFIGS, COUNT, GCP_CONFIGS
from simulate import TIMEOUT


def compare(data):
    configs = GCP_CONFIGS if data.get("provider") == "gcp" else CONFIGS
    remaining = {(profile, precision, b) for profile, precision in configs for b in BATCHES}
    conditions = set()
    rows = []
    for row in data["results"]:
        key = row["profile"], row["precision"], row["batch"]
        if key not in remaining or row["n"] != COUNT or row["runtime"] != data["runtime"]:
            raise ValueError("중복, 다른 장비 또는 잘못된 측정 조건을 확인하세요.")
        remaining.remove(key)
        conditions.add((row["seed"], row["threads"], row["device"]))
        stats = summarize(row)
        rate = row["images_per_second"]
        if not math.isfinite(rate) or not 0 < rate <= stats["model_rps_per_worker"]:
            raise ValueError("JPEG 디코딩 포함 처리량을 확인하세요.")
        correct = round(rate * row["accuracy"], 3)
        eligible = stats["coordinate_accuracy_ge_95"] and stats["images_over_model_deadline"] == 0
        rows.append(dict(key=key, samples=stats["samples"], correct=COUNT - row["wrong"],
                         rate=rate, correct_rate=correct, p95=stats["p95"]["ms"], eligible=eligible,
                         memory=row["peak_allocated_mib"], stage3=stage3(correct)))
    if len(conditions) != 1 or sorted(map(tuple, data["missing"])) != sorted(remaining):
        raise ValueError("측정 조건이나 누락 목록이 일치하지 않습니다.")
    return sorted(rows, key=lambda r: (not r["eligible"], -r["correct_rate"], r["p95"]))


def peak_capacity(rows):
    """실측 평균이 계속 유지될 때 대기열로 얻을 수 있는 여유를 낙관적으로 계산한다."""
    _, rpm, seconds = next(stage for stage in STAGES if stage[0] == "5")
    workers = 8
    sent = rpm * seconds // 60
    target = rpm / 60 / workers
    # 10초를 마지막 요청까지 모두 사용하며, 앞 구간의 대기 작업과 장애는 없다고 가정한다.
    fastest = max(row["rate"] for row in rows)
    correct = max(row["correct_rate"] for row in rows)
    capacity = min(sent, math.floor(fastest * workers * (seconds + TIMEOUT)))
    return dict(sent=sent, target=target, rate=fastest, correct_rate=correct,
                required_factor=target / correct if correct else None,
                completion_limit=capacity, shortfall=sent - capacity)


def render(data):
    rows = compare(data)
    lines = [
        "## L4 직접 추론 결과", "",
        f"후보별 동일한 {COUNT}장을 사용했다. 측정 완료 {len(rows)}개, 미측정 {len(data['missing'])}개다. "
        "좌표 통과율 95% 이상이며 모델만으로 10초를 넘긴 사진이 없는 후보를 먼저 표시한다. "
        "정답 처리량은 디코딩과 추론 시간을 합산해 계산했다. HTTP와 대기열은 제외했다.",
        "",
        "| 설정 | 정밀도 | 배치 | 정답 | 장/초 | 정답/초 | 추론 p95(ms) | 배치 횟수 | GPU 할당(MiB) | 3단계 7대 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        profile, precision, batch = row["key"]
        met = {True: "충족", False: "미달", None: "경계"}[row["stage3"]["7"]] if row["eligible"] else "제외"
        lines.append(f"| {profile} | {precision} | {batch} | {row['correct']}/{COUNT} | {row['rate']:.3f} | "
                     f"{row['correct_rate']:.3f} | {row['p95']:.2f} | {row['samples']} | {row['memory']:.1f} | {met} |")
    lines.extend(["", "3단계는 7대로 대당 초당 정답 23.81건을 처리할 수 있는지 단순 비교했다. "
                  "항상 배치를 채우고 부하가 고르게 분산된다는 가정이다. 실전 성공률과 지연은 별도 측정이 필요하다."])
    peak = peak_capacity(rows)
    lines.extend(["", "### 최고 부하에서 필요한 처리량", "",
                  f"8대에 균등 분배하면 대당 초당 {peak['target']:g}건이 도착한다. "
                  f"표본에서 가장 빠른 정답 처리량은 대당 초당 {peak['correct_rate']:.3f}건이다.",
                  "",
                  f"오답까지 포함한 최고 처리량 {peak['rate']:.3f}장/초가 계속된다고 가정한다. "
                  f"8대 모두 장애 없이 마지막 요청의 {TIMEOUT}초까지 처리에 쓰고 네트워크 시간을 빼도 "
                  f"{peak['sent']:,}건 중 약 {peak['completion_limit']:,}건을 처리할 수 있다. "
                  f"이 가정에서 부족한 용량은 약 {peak['shortfall']:,}건이다."])
    if peak["required_factor"] is not None:
        lines.append(f"밀리지 않고 처리하려면 실측 최고 정답 처리량의 {peak['required_factor']:.2f}배가 필요하다.")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    args = parser.parse_args()
    print(render(json.loads(args.measurement.read_text())))
