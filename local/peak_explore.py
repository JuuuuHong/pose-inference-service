"""기존 MPS 신호가 같은 연습 사진의 L4 오답을 얼마나 예고하는지 로컬에서 대조한다."""
import gzip
import json
import math
from pathlib import Path
import random

import l4_bundle as bundle
from l4_score import _judge


ROOT = Path(__file__).resolve().parent / "results/goal"
N = 1000
SPLIT = 4191
MPS = 541
L4 = 233


def undo(rows, seed):
    order = list(range(N))
    random.Random(seed).shuffle(order)
    result = [None] * N
    for index, row in zip(order, rows, strict=True):
        result[index] = row
    return result


def load():
    if bundle.SEED != L4 or bundle.COUNT != N:
        raise ValueError("L4 순서가 달라졌습니다.")
    signals = undo(json.loads((ROOT / "metal-risk-fast-detail.json").read_text()), MPS)
    answers, tol = bundle.answers()
    labels = {}
    for mode in ("half", "strict"):
        with gzip.open(ROOT / f"gce/l4trial2/out/final-{mode}-b4.json.gz", "rt") as f:
            raw = json.load(f)
        if raw["task"] != dict(name=mode, batch=4, n=N, kind="validation"):
            raise ValueError("기대하는 배치 4 검증 결과가 아닙니다.")
        outcomes = [_judge(pair, answer, tol) for pair, answer in
                    zip(raw["data"]["predictions"], answers, strict=True)]
        if not set(outcomes) <= {"ok", "wrong"}:
            raise ValueError("잘못된 좌표가 있습니다.")
        labels[mode] = undo([outcome == "wrong" for outcome in outcomes], L4)
    # 기존 metal_calibrate.split_sources의 사진별 분할을 재현한다. 판정 규칙에는 순서를 전달하지 않는다.
    directory = bundle.pilot.HERE / "data"
    items, _ = bundle.pilot.loadtool.load_answers(directory / "practice_answers_v1.jsonl",
                                                 directory / "coco_practice_v1/images")
    order = sorted(range(N), key=lambda i: items[i][0])
    random.Random(SPLIT).shuffle(order)
    rows = []
    for i in order:
        r = signals[i]
        features = tuple(r[k] for k in ("low_score", "near_xy", "near_z", "mid_xy", "mid_z"))
        if not all(map(math.isfinite, features)) or type(r["wrong_first"]) is not bool:
            raise ValueError("신호와 초기 오답 여부를 확인하세요.")
        rows.append((features, labels["half"][i], r["wrong_first"], labels["strict"][i]))
    return rows


def flags(low, near_xy, near_z, mid_xy, mid_z):
    """개발 600장과 검증 200장에서 정한 기준이다. 남긴 200장으로 순위를 바꾸지 않는다."""
    separated = near_xy >= 1.75
    return {
        "target_05": separated or (low <= .35 and (mid_xy >= .875 or mid_z >= 12.5)),
        "target_10": separated or low <= .35 or (low <= .50 and mid_xy >= .21875),
        "target_15": separated or low <= .50,
        # 아래 대조군으로 공간 신호의 추가 효과를 따로 확인한다.
        "low_only": low <= .50,
        "low_near_05": separated or low <= .30,
        "low_near_10": separated or low <= .425,
        "low_near_z": separated or low <= .50 or near_z >= 12.5,
    }


def summary(rows):
    selected = [flags(*r[0]) for r in rows]
    n = len(rows)
    errors = {name: sum(r[j] for r in rows) for j, name in enumerate(("l4", "mps", "strict"), 1)}
    comparisons = {}
    for rule in selected[0]:
        chosen = [r for r, mask in zip(rows, selected, strict=True) if mask[rule]]
        measures = dict(retry=len(chosen), retry_rate=len(chosen) / n)
        for i, name in enumerate(("l4", "mps", "strict"), 1):
            caught = sum(r[i] for r in chosen)
            unused = len(chosen) - caught
            measures[name] = dict(detected=caught, missed=errors[name] - caught,
                                  unnecessary=unused, unnecessary_rate=unused / (n - errors[name]))
        comparisons[rule] = measures
    return dict(n=n, wrong=errors, both_wrong=sum(r[1] and r[2] for r in rows),
                l4_wrong_also_strict_wrong=sum(r[1] and r[3] for r in rows), rules=comparisons)


def main():
    rows = load()
    out = dict(split_seed=SPLIT, mps_seed=MPS, l4_seed=L4,
               note="신호는 MPS 배치 1에서, L4 오답은 배치 4에서 얻었다. 탐지는 FP32 복구를 보장하지 않는다.",
               development=summary(rows[:600]), validation=summary(rows[600:800]),
               calibration=summary(rows[:800]), holdout=summary(rows[800:]), all=summary(rows))
    with (ROOT / "peak-explore.json").open("w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    for name in ("calibration", "holdout", "all"):
        s = out[name]
        print(name, s["n"], s["wrong"], "공통 오답", s["both_wrong"])
        for rule, m in s["rules"].items():
            print(rule, m["retry"], *(m[k]["detected"] for k in ("l4", "mps", "strict")),
                  f'{m["l4"]["unnecessary_rate"]:.2%}')


if __name__ == "__main__":
    main()
