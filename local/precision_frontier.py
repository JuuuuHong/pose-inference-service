"""L4 FP16 대조군의 현재 입력 신호만으로 정밀도 재검사 후보를 비교한다. 파일을 쓰지 않는다."""
import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import random

import peak_policy
import peak_review as review


ROOT = Path(__file__).resolve().parent / "results/goal"
PACKAGE = ROOT / "bundles/peaks1/pilot"
SOURCE = ROOT / "gce/l4trial7/out"
GROUPS = ("development", "validation", "final")
BUDGETS = (5, 10, 15)
KEY, TASK = next(review.suite.tests("peak-off"))
# 오답을 읽기 전에 고정한 눈금이다. 거리 단위는 공식 허용 오차 3.5px와 25mm의 배수다.
FRACTIONS = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1., 1.5, 2., 3.)
GRID = {
    "tenth": tuple(i / 40 for i in range(4, 25)),
    "first": tuple(i / 20 for i in range(6, 18)),
    "second": tuple(i / 10 for i in range(3, 10)),
    "gap": (.00025, .0005, .001, .002, .005, .01, .02),
    "border": (.0005, .001, .002, .005, .01, .02, .05),
    **{k: tuple(f * (3.5 if k.endswith("_xy") else 25.) for f in FRACTIONS) for k in peak_policy.SIGNALS},
}
LOW = {"tenth", "first", "gap", "border"}
INDEX = {key: i for i, key in enumerate(peak_policy.FEATURES)}


def _test(row, atom):
    name, threshold = atom
    if name == "border":
        return abs(row[1] - .3) <= threshold
    if name == "gap":
        return row[1] >= .3 and row[1] - row[2] <= threshold
    return row[INDEX[name]] <= threshold if name in LOW else row[INDEX[name]] >= threshold


@dataclass(frozen=True)
class Rule:
    op: str
    atoms: tuple

    def __post_init__(self):
        if ({"off": 0, "single": 1, "and": 2, "or": 2}.get(self.op) != len(self.atoms)
                or any(value not in GRID.get(name, ()) for name, value in self.atoms)
                or len(self.atoms) == 2 and self.atoms[0][0] == self.atoms[1][0]):
            raise ValueError("고정 신호와 임곗값 조합을 확인하세요.")

    def decide(self, values):
        """사진 식별자, 순번, 정답과 관계없이 현재 추론에서 얻은 신호만 받는다."""
        if self.op == "off":
            return False
        test = all if self.op == "and" else any
        return test(_test(values, atom) for atom in self.atoms)

    def describe(self):
        return dict(op=self.op, terms=[dict(signal=k, comparison="<=" if k in LOW else ">=", value=v)
                                       for k, v in self.atoms])


@dataclass(frozen=True)
class Sample:
    values: tuple
    wrong: bool

    def __post_init__(self):
        if type(self.wrong) is not bool:
            raise ValueError("오답 여부가 필요합니다.")
        peak_policy.decision("off", self.values)


def _mask(flags):
    return sum(1 << i for i, flag in enumerate(flags) if flag)


def candidates(rows):
    """신호 하나 또는 서로 다른 두 신호의 교집합·합집합만 비교한다."""
    masks = {}
    yield Rule("off", ()), 0
    for key, thresholds in GRID.items():
        for value in thresholds:
            atom = key, value
            masks[atom] = _mask(_test(row.values, atom) for row in rows)
            yield Rule("single", (atom,)), masks[atom]
    for left, right in combinations(masks, 2):
        if left[0] != right[0]:
            yield Rule("or", (left, right)), masks[left] | masks[right]
            yield Rule("and", (left, right)), masks[left] & masks[right]


def fit(development):
    """개발 표본에서 놓친 오답 수, 재검사 장수, 조건 수 순으로 정렬한다. 동률은 고정 격자 순서다."""
    n = len(development)
    if not n:
        raise ValueError("개발 표본이 필요합니다.")
    wrong = _mask(row.wrong for row in development)
    best, curve = {}, {}
    count = 0
    for rule, selected in candidates(development):
        count += 1
        retry = selected.bit_count()
        missed = (wrong & ~selected).bit_count()
        rank = missed, retry, len(rule.atoms)
        names = ["primary"]
        if len(rule.atoms) <= 1:
            names.append("single")
        names.extend(f"budget_{p}" for p in BUDGETS if retry * 100 <= n * p)
        for name in names:
            if name not in best or rank < best[name][0]:
                best[name] = rank, rule
        if missed not in curve or retry < curve[missed][0]:
            curve[missed] = retry, rule
    # 같은 수 이상의 오답을 더 적은 재검사로 잡을 수 있는 후보는 표에서 뺀다.
    frontier = []
    lowest = n + 1
    for missed, (retry, rule) in sorted(curve.items()):
        if retry < lowest:
            frontier.append(dict(missed=missed, retry=retry, rule=rule.describe()))
            lowest = retry
    return {key: pair[1] for key, pair in best.items()}, count, frontier


def score(rows, decide):
    if not rows:
        raise ValueError("점수를 계산할 표본이 없습니다.")
    chosen = [row for row in rows if decide(row.values)]
    n, retry = len(rows), len(chosen)
    wrong = sum(row.wrong for row in rows)
    hit = sum(row.wrong for row in chosen)
    missed = wrong - hit
    return dict(n=n, wrong=wrong, retry=retry, retry_rate=retry / n, detected=hit, missed=missed,
                unnecessary=retry - hit, unnecessary_rate=(retry - hit) / (n - wrong) if n > wrong else None,
                recall=hit / wrong if wrong else None, correct_upper=n - missed,
                accuracy_upper_pct=round(100 * (n - missed) / n, 5))


def split(items, off):
    """기존 홀드아웃을 그대로 유지한다. 원본 경로는 분할 확인에만 사용한다."""
    holdout = review._holdout(items)
    order = sorted(range(len(items)), key=lambda i: items[i][0])
    random.Random(review.SPLIT_SEED).shuffle(order)
    if (len(off.rows) != len(order) or set(order[800:]) != holdout or len(holdout) != 200
            or off.selected or off.timeouts):
        raise ValueError("분할·수집 개수, 재검사 비활성 또는 시간 제한을 확인하세요.")
    return {name: tuple(Sample(tuple(off.rows[i]), i in off.wrong) for i in indices)
            for name, indices in zip(GROUPS, (order[:600], order[600:800], order[800:]), strict=True)}


def load(package, folder):
    """같은 실행의 대조군 파일만 읽는다. 다른 규칙의 기록과 HTTP 로그는 필요하지 않다."""
    state = review.suite.identity(review.bundle.verify(package), False)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("실제 측정 폴더가 필요합니다.")
    state_path = folder / "state.gz"
    if state_path.is_symlink() or state_path.exists() and review._read(state_path) != state:
        raise ValueError("대조군 폴더와 패키지의 실행 정보가 다릅니다.")
    record = review._read(folder / f"{KEY}.json.gz")
    try:
        review.focus.validate_record(record, KEY, TASK, state, review.suite)
        items, tolerance = review.bundle._items()
        if (any(expected is None for _, expected in items)
                or tolerance["keypoints_2d_px"] != 3.5 or tolerance["keypoints_3d_mm"] != 25):
            raise ValueError("정답 또는 허용 오차가 다릅니다.")
        off = review._score(record, TASK, [expected for _, expected in items], tolerance)
        return split(items, off)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("대조군 측정 기록이 손상됐습니다.") from exc


def evaluate(groups, *, development_only=False):
    chosen, count, curve = fit(groups["development"])
    # 아래에서는 평가만 한다. 검증과 최종 표본의 결과로 규칙을 교체하지 않는다.
    partitions = {"development": groups["development"]}
    if not development_only:
        partitions.update(validation=groups["validation"], final=groups["final"])
        partitions["all"] = tuple(row for group in partitions.values() for row in group)

    def metrics(decide):
        return {name: score(rows, decide) for name, rows in partitions.items()}

    return dict(mode="offline", source=KEY, split_seed=review.SPLIT_SEED, candidate_count=count, grid=GRID.copy(),
                rules={key: rule.describe() for key, rule in chosen.items()}, development_frontier=curve,
                scores={key: metrics(rule.decide) for key, rule in chosen.items()},
                baselines={key: metrics(lambda row: peak_policy.decision(key, row)) for key in peak_policy.RULES},
                notes=[
                    "개발 600장만 규칙 선택에 사용한다. 검증 200장과 최종 200장은 기존 4191 분할을 유지한다.",
                    "과거 다른 장치에서도 사용한 연습 사진이므로 비공개 시험에서의 탐지율은 미확인이다.",
                    "primary는 개발 오답 누락과 재검사 수를 차례로 최소화한다. single은 단일 조건으로 제한한 별도 비교다.",
                    "후보는 단일 조건과 두 조건의 AND·OR다. gap은 첫 검출 점수가 0.3 이상일 때 두 점수의 차이, border는 0.3까지의 거리다.",
                    "예산은 개발 표본에서 재검사할 전체 비율이다. 검증과 최종 표본에는 다시 맞추지 않는다.",
                    "accuracy_upper_pct는 재검사한 오답을 FP32가 전부 고치고 정답을 망치지 않는다고 가정한 정확도 상한이다.",
                    "기존 규칙도 동일한 대조군 신호에서 다시 계산한다. 실제 복구율·응답시간·시험 총점은 측정하지 않았다.",
                ])


def collect(package=PACKAGE, folder=SOURCE, *, development_only=False):
    return evaluate(load(package, folder), development_only=development_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=PACKAGE)
    parser.add_argument("--results", type=Path, default=SOURCE)
    parser.add_argument("--development-only", action="store_true", help="검증과 최종 점수를 출력하지 않음")
    args = parser.parse_args()
    print(json.dumps(collect(args.package, args.results, development_only=args.development_only),
                     ensure_ascii=False, allow_nan=False, indent=2))
