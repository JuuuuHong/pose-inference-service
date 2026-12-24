"""오프라인 실측 원본을 기존 판정기로 검증하고 집계만 표준출력에 쓴다."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import l4_bundle as bundle
import l4_continuous_report as continuous
import l4_endurance_report as endurance
import l4_focus as focus
import l4_focus_report as judge
import l4_photo_coverage as coverage
import l4_surge as surge
import l4_surge_report
import l4_sweep as sweep
import sustained_http as bench


def practice(package):
    """주석 20바이트만 제거한 JPEG를 정답 순서의 원본과 대조한다."""
    items, tolerance = bundle._items()
    unique, sizes = set(), []
    for i, (source, _) in enumerate(items):
        path = package / "sample" / f"{i:04d}.jpg"
        if package.is_symlink() or path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("묶음에 올바른 연습 사진이 필요합니다.")
        image = path.read_bytes()
        if (not image.startswith(b"\xff\xd8\xff\xfe\x00\x12")
                or image[:2] + image[22:] != source.read_bytes()):
            raise ValueError("임의 주석을 제외한 원본 또는 발송 순서가 다릅니다.")
        unique.add(hashlib.sha256(image[22:]).digest())
        sizes.append(len(image))
    if len(unique) != len(items) or len(items) != bundle.COUNT:
        raise ValueError("서로 다른 원본 전체가 필요합니다.")
    quartiles = [None] * len(items)
    for rank, i in enumerate(sorted(range(len(items)), key=sizes.__getitem__)):
        quartiles[i] = rank * 4 // len(items)
    return [answer for _, answer in items], tolerance, quartiles


def direct_flags(record, answers, tol):
    # 직접 판정은 원본마다 한 번뿐이다. 잘못된 형식 또는 시간 초과가 있으면 대조하지 않는다.
    row, _ = judge.score(record["task"], record["data"], answers, tol)
    if row["bad_format"] or row["timeouts"] or row["judged"] != len(answers):
        raise ValueError("모든 원본의 유효한 직접 판정이 필요합니다.")
    predictions = record["data"]["predictions"]
    flags = [judge.scorer._judge(pair, answer, tol) == "ok"
             for pair, answer in zip(predictions, answers, strict=True)]
    if sum(flags) != row["correct"]:
        raise ValueError("직접 전수 판정이 달라졌습니다.")
    return flags


def require_summary(folder):
    if folder.is_symlink() or any((folder / name).is_symlink() or not (folder / name).is_file()
                                  for name in ("state.gz", "summary.gz")):
        raise ValueError("완료된 실측의 시작·종료 기록이 필요합니다.")


def surge_report(package, folder):
    require_summary(folder)
    answers, tol, quartiles = practice(package)
    direct, groups = {}, {}

    def inspect(record):
        l4_surge_report.check_evidence(record)
        task, key = record["task"], record["key"]
        if task["kind"] in ("screen", "validation"):
            direct[key] = direct_flags(record, answers, tol)
        elif task["kind"] == "http" and task["stage"] in ("high", "peak"):
            traffic = coverage.Traffic(len(answers))
            for i, row in enumerate(record["data"]["records"]):
                expected = (task["offset"] + i) % len(answers)
                # 단기 원본은 전송 지연 열이 없어 별도의 기존 구간 검증을 통과해야 한다.
                status, outcome, *_ = continuous._outcome([*row, 0.], expected, answers, tol)
                if status == 504:
                    outcome = "timeout"  # 단기 판정기의 504 분류를 따른다.
                traffic.add(expected, status, outcome)
            groups[key] = traffic

    result = judge.collect(package, folder, suite=surge, validator=inspect)
    scores = result["scores"]
    stages = {}
    for key, group in sorted(groups.items()):
        row = scores[key]
        group.check(row)
        final = f"final-{row['name']}-b{row['batch']}"
        screen = f"screen-{row['name']}-b{row['batch']}"
        if not scores[final]["placement_id"] == scores[screen]["placement_id"] == row["placement_id"]:
            raise ValueError("직접 검사와 HTTP 측정에 사용한 엔진 기록이 다릅니다.")
        stages[key] = group.report(direct=dict(normal=direct[final], busy=direct[screen]), quartiles=quartiles)
    return dict(suite="surge", checked=result["checked"], stages=stages,
                scope="각 10초 단기 실험의 고부하·최고 부하만 표시한다. 37분 전체의 자격은 추정하지 않는다.",
                note=coverage.NOTE)


def historical_screen(package, folder, start, answers, tol):
    """별도 실행에 속하는 혼잡 전수 판정은 조건이 맞을 때 과거 참고값으로만 사용한다."""
    require_summary(folder)
    state = surge.identity(bundle.verify(package), False)
    practice(package)
    if (start["state"]["source"] != surge.SUITE or endurance._read(folder, "state.gz", None) != state):
        raise ValueError("비교 대상과 같은 계열의 완료된 원본이 필요합니다.")
    summary = endurance._read(folder, "summary.gz", None)
    if summary["state"] != state or summary["missing"] or summary["events"]:
        raise ValueError("과거 측정의 종료 기록이 불완전합니다.")
    task = start["task"]
    key = f"screen-{task['name']}-b{task['batch']}"
    record = endurance._read(folder, key + ".json.gz", None)
    focus.validate_record(record, key, surge.tasks()[key], state, surge)
    l4_surge_report.check_evidence(record)
    if any(sweep.fingerprint(start[k]) != sweep.fingerprint(record[k]) for k in ("config", "runtime")):
        raise ValueError("실행 환경 또는 경로 구성이 달라 과거 결과를 연결할 수 없습니다.")
    now = start["placement"]["busy"]["fast"]
    past = record["observed"]["placement"]["busy"]["fast"]
    if any(now[k]["graph_sha256"] != past[k]["graph_sha256"] for k in ("det", "pose")):
        raise ValueError("혼잡 경로 모델 그래프가 변경됐습니다.")
    match = {k: now[k]["engine_sha256"] == past[k]["engine_sha256"] for k in ("det", "pose")}
    return direct_flags(record, answers, tol), match


def _spread(rows):
    acc = [r["accuracy"] for r in rows if r["judged"]]
    seen = [r["photos_judged"] for r in rows]
    return dict(windows=len(rows), no_judgments=len(rows) - len(acc),
                accuracy_below_95=sum(r["judged"] > 0 and r["correct"] * 100 < 95 * r["judged"] for r in rows),
                accuracy_range=[min(acc), max(acc)] if acc else None, judged_photos_range=[min(seen), max(seen)])


def recheck(folder, verified, answers, tol, quartiles, comparisons):
    """검증한 바이트와 동일한 10초 조각만 한 번씩 다시 읽고 원본별로 묶는다."""
    report, state = verified["report"], verified["state"]
    key = continuous._canonical(state)
    measured = coverage.Traffic(len(answers))
    overload = coverage.Traffic(len(answers))
    parts = iter(report["windows"])
    stages, total = {}, 0
    for segment, expected in zip(bench.segments(state["worker_index"]), report["stages"], strict=True):
        group = coverage.Traffic(len(answers))
        stats = []
        for offset in range(0, segment.seconds, state["interval"]):
            window = next(parts)
            number = window["part"]
            path = folder / f"part-{number:04d}.json.gz"
            records, digest = continuous._read(path, key, number, segment, offset, window["seconds"], window["planned"])
            if window["sha256"] != digest:
                raise ValueError("검증 이후 변경된 10초 기록입니다.")
            chunk = coverage.Traffic(len(answers))
            for record in records:
                index = total % len(answers)
                status, outcome, *_ = continuous._outcome(record, index, answers, tol)
                chunk.add(index, status, outcome)
                group.add(index, status, outcome)
                if segment.included:
                    measured.add(index, status, outcome)
                if segment.name in ("4", "5"):
                    overload.add(index, status, outcome)
                total += 1
            del records
            chunk.check(window)
            stats.append(coverage.totals(chunk.photos))
        group.check(expected)
        busy = segment.name in ("4", "5")
        direct = comparisons if busy else dict(normal=comparisons["normal"])
        stages[segment.name] = dict(group.report(direct=direct, quartiles=quartiles if busy else None),
                                    included=segment.included, ten_seconds=_spread(stats))
    if next(parts, None) or total != report["overall"]["sent"]:
        raise ValueError("10초 원본 수와 총 발송량이 맞지 않습니다.")
    measured.check(report["measured"])
    return dict(checked_windows=len(report["windows"]), stages=stages, overall_sent=total,
                measured=measured.report(direct=dict(normal=comparisons["normal"])),
                overload=overload.report(direct=comparisons, quartiles=quartiles),
                five_stage_success_mean=report["five_stage_success_mean"])


def endurance_report(package, folder, *, past=None):
    require_summary(folder)
    verified = endurance.collect(package, folder)
    return _from_verified(package, folder, verified, past=past)


def _from_verified(package, folder, verified, *, past=None):
    """공통 원본 검사가 성공한 직후 같은 파일의 조각별 해시를 다시 확인한다."""
    state = verified["state"]
    receipts = {}
    start = endurance._read(folder, "initial.gz", receipts)
    if start["state"] != state or receipts["initial.gz"] != verified["receipts"]["initial.gz"]:
        raise ValueError("검증 이후 직접 판정 기록이 변경됐습니다.")
    answers, tol, quartiles = practice(package)
    comparisons = dict(normal=direct_flags(start, answers, tol))
    match = None
    if past:
        comparisons["historical_busy"], match = historical_screen(*past, start, answers, tol)
    del start
    data = recheck(folder, verified, answers, tol, quartiles, comparisons)
    return dict(suite="endurance", candidate=state["candidate"], historical_busy_engine_match=match, **data,
                scope="단일 L4의 8분의 1 부하를 측정했다. 워밍업·한가를 제외한 1~5단계가 measured이며 "
                      "overload는 4·5단계만 합산했다. 강제 장애는 재현하지 않았다. "
                      "혼잡 전수 비교는 별도 실행의 과거 기준으로, 동일 실행의 혼잡 전수 결과는 없다.",
                note=coverage.NOTE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("surge", "endurance"))
    p.add_argument("package", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--past-surge", type=Path, nargs=2, metavar=("PACKAGE", "FOLDER"))
    args = p.parse_args()
    if args.suite == "surge" and args.past_surge:
        p.error("과거 혼잡 경로는 연속 측정에서만 비교합니다.")
    try:
        result = (surge_report(args.package, args.folder) if args.suite == "surge"
                  else endurance_report(args.package, args.folder, past=args.past_surge))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, IndexError, KeyError, OSError, ArithmeticError, EOFError, StopIteration) as exc:
        # 연습 파일명과 요청별 데이터를 예외에도 노출하지 않는다.
        sys.exit("원본 완결성 또는 집계를 확인하세요. " + type(exc).__name__)


if __name__ == "__main__":
    main()
