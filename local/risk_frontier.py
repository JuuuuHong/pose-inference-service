"""원본별 개발·검증 분할만으로 재추론 기준을 고른 뒤 남겨둔 표본에서 한 번 비교한다."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from risk_features import apply


LABELS = ("development", "validation", "holdout")
BASELINES = ("weak", "cautious", "strict")
BUDGETS = (.15, .25, .50, 1.)
BOUNDARIES = (.8, .9, 1.)


def grid():
    # 신뢰도와 검출 경계에만 적용하는 고정 후보들이다. 사진 순서나 파일명을 입력으로 쓰지 않는다.
    for k, values in (
            ("border", [.0005, .001, .002, .005, .01, .02, .05]),
            ("gap", [.0001, .0002, .0005, .001, .002, .005, .01]),
            ("odds", [.001, .002, .005, .01, .02, .03, .05, .1]),
            ("peak", np.arange(3, 10) / 10.),
            ("minimum", [-.05, 0, .01, .05, .1, .15, .2, .25, .3, .35, .4, .5]),
            ("closest", [.002, .005, .01, .02, .04, .08, .12, .16, .2, .25, .3, .4]),
            ("tenth", np.arange(5, 17) / 20.),
            ("quartile", np.arange(6, 19) / 20.)):
        for threshold in values:
            yield k, float(threshold)
    for k in ("median", "mean", "face_mean", "body_mean", "hands_mean"):
        for i in range(6, 23):
            yield k, i / 20


def number(mask):
    return int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), byteorder="little")


def table(record):
    rows = record["rows"]
    fields = {k for k, _ in grid()}
    if not rows or len(rows) != record["n"]:
        raise ValueError("불완전한 실험 결과입니다.")
    for r in rows:
        if (set(r["signals"]) != fields or set(r["flags"]) != set(BASELINES)
                or not all(type(x) is bool for x in r["flags"].values())
                or not all(np.isfinite(x) for x in r["signals"].values())
                or not 0 <= min(r["xy"], r["xyz"]) <= r["ratio"] < float("inf")
                or max(r["xy"], r["xyz"]) != r["ratio"]):
            raise ValueError("신호·오차 자료를 확인하세요.")
    signals = {k: np.array([r["signals"][k] for r in rows]) for k in sorted(fields)}
    flags = {k: np.array([r["flags"][k] for r in rows]) for k in BASELINES}
    ratio = np.array([r["ratio"] for r in rows])
    return signals, flags, ratio


def candidates(signals, ratio):
    """개발 분할에서 세 개 이하의 임곗값을 조합한다. 가능한 처리량마다 놓친 위험 표본 수를 먼저 줄인다."""
    n = len(ratio)
    levels = {level: number(ratio > level) for level in BOUNDARIES}
    masks = {}
    for name, value in grid():
        m = number(signals[name] <= value)
        if m & levels[min(BOUNDARIES)]:
            masks.setdefault(m, (name, value))
    best = {(b, q): ((levels[b].bit_count(), 0, 0), ()) for b in BOUNDARIES for q in BUDGETS}
    for count in (1, 2, 3):
        for group in combinations(masks, count):
            if len({masks[m][0] for m in group}) < count:
                continue
            union = group[0] | group[-1] | group[count // 2]
            cost = union.bit_count()
            for b, positive in levels.items():
                key = ((positive & ~union).bit_count(), cost, count)
                for q in BUDGETS:
                    if cost <= n * q and key < best[(b, q)][0]:
                        best[(b, q)] = (key, group)
    return sorted({tuple(masks[m] for m in chosen) for _, chosen in best.values()})


def summary(ratio, chosen):
    wrong = ratio > 1
    n, retry = len(wrong), int(chosen.sum())
    missed = int((wrong & ~chosen).sum())
    return dict(n=n, first_wrong=int(wrong.sum()), selected=retry, rate=retry / n,
                corrected=int(wrong.sum()) - missed, remaining=missed,
                unused_retries=int((chosen & ~wrong).sum()),
                max_remaining_ratio=round(float(ratio[~chosen].max(initial=0.)), 6))


def evaluate(x, rule):
    signals, flags, ratio = x
    mask = flags[rule] if isinstance(rule, str) else apply(signals, rule)
    return summary(ratio, mask)


def choose(development, validation):
    candidates_list = list(BASELINES) + candidates(development[0], development[2])
    comparisons = [dict(rule=r, development=evaluate(development, r), validation=evaluate(validation, r))
                   for r in candidates_list]

    def order(r):
        v, d = r["validation"], r["development"]
        return v["remaining"], d["remaining"], v["rate"] + d["rate"]

    comparisons.sort(key=order)
    return comparisons[0]["rule"], comparisons


def run(folder):
    meta = {}

    def load(index):
        group = LABELS[index]
        r = json.loads((folder / (group + ".json")).read_text())
        if (r["group"] != group or r["version"] != 1 or r["device"] != "mps" or r["batch"] != 4
                or r["reference"] != "mps-fp32-b1" or r["sources"] != (600, 200, 200)[index]
                or r["variant_seed"] != r["split_seed"] + 100 * (index + 1)):
            raise ValueError("개발·검증·별도 평가 구성 또는 시드가 다릅니다.")
        if meta and any(meta[LABELS[0]][k] != r[k] for k in ("torch", "tolerance", "split_seed")):
            raise ValueError("분할 간 입력 조건이 다릅니다.")
        meta[group] = {k: v for k, v in r.items() if k != "rows"}
        return table(r)

    chosen, comparison = choose(load(0), load(1))
    # 이 아래 결과는 위의 순위나 임곗값 계산에 다시 반영하지 않는다.
    test = load(2)
    return dict(condition=meta, selection=chosen, comparisons=comparison,
                holdout={**{k: evaluate(test, k) for k in BASELINES}, "selected": evaluate(test, chosen)},
                note="맥 GPU에서 변형 JPEG를 FP32 한 장씩 다시 계산한 수치다. 정답·HTTP·L4 판정과는 구분한다.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(run(parser.parse_args().source), ensure_ascii=False, allow_nan=False))
