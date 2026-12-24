"""검출·관절 축약 출력만 사용한 재추론을 원본과 연습 도구의 변형 사진에서 대조한다."""
import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

if __package__:
    from .confidence_rules import RULES, select
    from .metal_bench import CompactMetal, decode_jpeg
    from .practice_loadtool_v1 import loadtool
else:
    from confidence_rules import RULES, select
    from metal_bench import CompactMetal, decode_jpeg
    from practice_loadtool_v1 import loadtool


class Observed(CompactMetal):
    def candidates(self, outputs):
        values = super().candidates(outputs)
        self.top_two = values[:, :2].copy()
        return values

    def coordinates(self, axes, centers, scales, images):
        self.scores = axes[:, :, 3].copy()
        return super().coordinates(axes, centers, scales, images)


class Retry:
    """실제 추론과 같은 순서로만 실행하며 이전 배치의 결과는 남기지 않는다."""
    def __init__(self, fast, reference, rule, *, pose_only=False):
        if pose_only and (fast.layers["det"] is not reference.layers["det"]
                          or fast.precisions["det"] != reference.precisions["det"]
                          or any(fast.precisions["det"][:3])):
            raise ValueError("검출을 건너뛰려면 동일한 FP32 검출기를 공유해야 합니다.")
        self.fast = fast
        self.reference = reference
        self.rule = rule
        self.pose_only = pose_only
        self.calls = Counter()

    def __call__(self, images, mark=None):
        # 현재 요청에서만 같은 검출기를 한 번 실행한다. 다음 배치가 오기 전에 상자를 버린다.
        if self.pose_only:
            people = self.fast.detect_people(images)
            if len(people) != len(images):
                raise ValueError("입력과 사람 상자 수가 다릅니다.")
            initial = list(self.fast.estimate_poses(people))
        else:
            initial = list(self.fast(images))
        mask = select(self.fast.scores, self.fast.top_two, self.rule)
        if len(initial) != len(images) or len(mask) != len(images):
            raise ValueError("입력과 출력 수가 다릅니다.")
        selected = np.flatnonzero(mask).tolist()
        self.calls["first"] += len(initial)
        self.calls["repeated"] += len(selected)
        if selected:
            if self.pose_only:
                replacements = self.reference.estimate_poses([people[i] for i in selected])
                self.calls["reused_current_boxes"] += len(selected)
            else:
                replacements = self.reference([images[i] for i in selected])
            for index, answer in zip(selected, replacements, strict=True):
                initial[index] = answer
        if mark:
            mark("two_pass")
        return initial


def error(result, answer, tol):
    data = dict(keypoints_2d=result[0], keypoints_3d=result[1])
    return loadtool.check_answer(data, answer, tol)[0] != "ok"


def audit(fast, reference, samples, tol, batch, variants, cross):
    """별도 검사에서 모든 사진의 기준 경로까지 실행한다. 여기서 잰 시간은 서비스 지연이 아니다."""
    results = {name: Counter(first_wrong=0, retries=0, corrected=0, regressed=0, wrong=0) for name in RULES}
    alternatives = Counter()
    sizes = Counter()
    for offset in range(0, len(samples), batch):
        group = samples[offset:offset + batch]
        images = [decode_jpeg(loadtool.with_random_comment(x if variants else x.read_bytes())) for x, _ in group]
        if any(image is None for image in images):
            raise ValueError("연습 사진을 읽지 못했습니다.")
        small = fast.detect_people(images)
        first = fast.estimate_poses(small)
        masks = {name: select(fast.scores, fast.top_two, name) for name in RULES}
        # 변형 사진은 원본 정답을 사용할 수 없다. FP32 배치 1을 사진마다 새로 계산한다.
        if variants:
            large, exact = [], []
            for image in images:
                one = reference.detect_people([image])
                large.extend(one)
                exact.extend(reference.estimate_poses(one))
        else:
            large = reference.detect_people(images)
            exact = reference.estimate_poses(large)
        expected = ([dict(k2=x[0], k3=x[1]) for x in exact] if variants else [target for _, target in group])
        predictions = {"both_fast": first, "both_fp32": exact}
        if cross:
            predictions.update(det_fast_pose_fp32=reference.estimate_poses(small),
                               det_fp32_pose_fast=fast.estimate_poses(large))
        for key, rows in predictions.items():
            alternatives[key] += sum(error(x, y, tol) for x, y in zip(rows, expected, strict=True))
        sizes[len(group)] += 1
        for i, (quick, precise, truth) in enumerate(zip(first, exact, expected, strict=True)):
            start, end = error(quick, truth, tol), error(precise, truth, tol)
            for name, stats in results.items():
                flagged = bool(masks[name][i])
                stats["first_wrong"] += int(start)
                stats["retries"] += int(flagged)
                stats["corrected"] += int(flagged and start and not end)
                stats["regressed"] += int(flagged and not start and end)
                stats["wrong"] += int(end if flagged else start)
        done = offset + len(group)
        if done // 100 > offset // 100 or done == len(samples):
            print(f"{done}/{len(samples)}장, 첫 경로 불일치 {alternatives['both_fast']}장", file=sys.stderr, flush=True)
    return dict(kind="audit", rates=results, disagreements=alternatives, batches=sizes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=541)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--variants", action="store_true", help="연습 부하 도구의 랜덤 잘라내기·반전·재인코딩 사진")
    parser.add_argument("--cross", action="store_true", help="검출 또는 관절만 FP32로도 검사")
    parser.add_argument("--rule", choices=RULES, help="지정하면 원본 사진으로 해당 정책만 실행해 실제 시간 측정")
    parser.add_argument("--http", type=int, help="원본 사진을 초당 지정한 요청 수로 발송")
    parser.add_argument("--pose-only", action="store_true", help="FP32 검출, FP16 관절 모델")
    args = parser.parse_args()
    if not 1 <= args.batch <= min(16, args.limit) or not 1 <= args.limit <= 1000:
        parser.error("배치와 사진 수를 확인하세요.")
    if (args.variants or args.cross) and args.rule:
        parser.error("변형과 교차 분석은 전체 대조에서만 지원합니다.")
    if args.http is not None and (not args.rule or args.http <= 0 or args.limit % args.http):
        parser.error("HTTP 검사는 정책 이름과 사진 수를 나눌 수 있는 초당 요청 수가 필요합니다.")
    root = Path(__file__).resolve().parent / "data"
    folder = root / "coco_practice_v1/images"
    paths, tol = loadtool.load_answers(root / "practice_answers_v1.jsonl", folder)
    if len(paths) != 1000:
        parser.error("연습 사진 1,000장이 필요합니다.")
    random.Random(args.seed).shuffle(paths)
    samples = ([(blob, None) for blob in loadtool.make_variants(folder, args.limit, args.seed)]
               if args.variants else paths[:args.limit])
    torch.set_num_threads(1)
    ref = CompactMetal()
    fast = Observed(["pose"], True, {} if args.pose_only else {"det": "features"}, share=ref)
    warm = [decode_jpeg(p.read_bytes()) for p, _ in paths[:args.batch]]
    for model in (ref, fast):
        for _ in range(3):
            model(warm[:1])
        for n in range(2, args.batch + 1):
            model(warm[:n])
        model.release_stats()
    started = time.perf_counter()
    if args.rule is None:
        report = audit(fast, ref, samples, tol, args.batch, args.variants, args.cross)
        failed = False
    else:
        predictor = Retry(fast, ref, args.rule, pose_only=args.pose_only)
        if args.http is not None:
            from bench_model import benchmark
            stage, = asyncio.run(benchmark(predictor, decode_jpeg, samples, tol, [args.http],
                                           args.limit // args.http, batch_size=args.batch))
            report = dict(kind="http", stage=stage)
            failed = not stage["schedule_ok"] or stage["counts"]["ok"] != args.limit
        else:
            from evaluate import evaluate
            stats = evaluate(predictor, samples, tol, args.batch, decode_jpeg=decode_jpeg)
            report = dict(kind="measured", validation=stats)
            failed = bool(stats["wrong"] or stats["images_over_model_deadline"])
        report.update(rule=args.rule, calls=predictor.calls)
    report.update(n=args.limit, batch=args.batch, seed=args.seed, variants=args.variants, pose_only=args.pose_only,
                  target="mps_fp32_b1" if args.variants else "practice_answers", device="mps", torch=torch.__version__,
                  fast=fast.release_stats(), precise=ref.release_stats(), elapsed_s=time.perf_counter() - started)
    print(json.dumps(report, allow_nan=False))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
