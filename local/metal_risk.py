"""맥 GPU에서 저정밀도 추론의 불확실성과 FP32 재추론 비용을 함께 검증한다."""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch

if __package__:
    from .metal_bench import MetalModel, decode_jpeg
    from .precision_risk import box_signals, pose_signals, needs_retry
    from .practice_loadtool_v1.loadtool import check_answer, load_answers, mean_dist, with_random_comment
else:
    from metal_bench import MetalModel, decode_jpeg
    from precision_risk import box_signals, pose_signals, needs_retry
    from practice_loadtool_v1.loadtool import check_answer, load_answers, mean_dist, with_random_comment


class InstrumentedMetal(MetalModel):
    def boxes(self, outputs, images, inverse):
        self.signals = box_signals([v.numpy() for v in outputs[0]])
        self.last_boxes = super().boxes(outputs, images, inverse)
        return self.last_boxes

    def coordinates(self, axes, centers, scales, images):
        for current, scale, rows in zip(self.signals, scales, zip(*(a.numpy() for a in axes)), strict=True):
            current.update(pose_signals(rows, scale))
        return super().coordinates(axes, centers, scales, images)


class Guard:
    def __init__(self, fast, full, rule, det_half):
        self.fast, self.full, self.rule, self.det_half = fast, full, rule, det_half
        self.retried = 0
        self.retry_seconds = 0.

    def __call__(self, images):
        quick = self.fast(images)
        self.last = quick
        if len(self.fast.signals) != len(images) or len(quick) != len(images):
            raise RuntimeError("점수와 입력 개수가 다릅니다.")
        chosen = [i for i, s in enumerate(self.fast.signals) if needs_retry(s, self.rule, det_half=self.det_half)]
        if not chosen:
            return quick
        start = time.perf_counter()
        selected = [images[i] for i in chosen]
        # 관절만 FP16으로 실행한 실험은 동일한 검출 상자에 관절만 다시 추론한다.
        if self.det_half:
            retry = self.full(selected)
        else:
            retry = self.full.estimate_poses([(im, self.fast.last_boxes[i])
                                               for im, i in zip(selected, chosen, strict=True)])
        self.retry_seconds += time.perf_counter() - start
        self.retried += len(chosen)
        updated = list(quick)
        for i, output in zip(chosen, retry, strict=True):
            updated[i] = output
        return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=541)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--rule", choices=("near", "mid", "wide", "off"), default="off")
    parser.add_argument("--pose-only", action="store_true")
    parser.add_argument("--details", type=Path, help="정답·좌표·파일명 없이 수치만 새 로컬 파일에 기록")
    args = parser.parse_args()
    root = Path(__file__).parent / "data"
    items, tol = load_answers(root / "practice_answers_v1.jsonl", root / "coco_practice_v1/images")
    if not 1 <= args.limit <= len(items) or not 1 <= args.batch <= min(args.limit, 16):
        parser.error("올바른 표본 수와 배치를 지정하세요.")
    torch.set_num_threads(1)
    random.Random(args.seed).shuffle(items)
    items = items[:args.limit]
    fast = InstrumentedMetal(["pose"], True, {} if args.pose_only else {"det": "features"})
    full = MetalModel() if args.rule != "off" else None
    sample = [decode_jpeg(p.read_bytes()) for p, _ in items[:args.batch]]
    for model in (fast, full):
        if model is not None:
            model(sample[:1])
            model(sample)
    predictor = Guard(fast, full, args.rule, not args.pose_only)
    checks, rows, timings = {k: Counter() for k in ("near", "mid", "wide")}, [], []
    start = time.perf_counter()
    for idx in range(0, len(items), args.batch):
        group = items[idx:idx + args.batch]
        before = time.perf_counter()
        images = [decode_jpeg(with_random_comment(path.read_bytes())) for path, _ in group]
        results = predictor(images)
        elapsed = time.perf_counter() - before
        timings.append(elapsed)
        for (_, expected), signals, raw, final in zip(group, fast.signals, predictor.last, results, strict=True):
            def wrong(pair):
                payload = dict(keypoints_2d=pair[0], keypoints_3d=pair[1])
                return check_answer(payload, expected, tol)[0] != "ok"
            err = wrong(raw)
            for rule, counter in checks.items():
                flagged = needs_retry(signals, rule, det_half=not args.pose_only)
                counter["flagged"] += int(flagged)
                counter["detected"] += int(flagged and err)
                counter["missed"] += int(not flagged and err)
            rows.append(dict(**signals, wrong_first=err, wrong_final=wrong(final), timeout=elapsed > 10,
                             px=mean_dist(final[0], expected["k2"]), mm=1000*mean_dist(final[1], expected["k3"])))
        if (idx + len(group)) // 100 > idx // 100:
            print(f"{idx + len(group)}/{len(items)}장, 재추론 {predictor.retried}장", file=sys.stderr, flush=True)
    seconds = time.perf_counter() - start
    report = dict(device="mps", seed=args.seed, n=len(items), batch=args.batch, rule=args.rule, pose_only=args.pose_only,
                  wrong_first=sum(r["wrong_first"] for r in rows), wrong_final=sum(r["wrong_final"] for r in rows),
                  timeouts=sum(r["timeout"] for r in rows), retry_count=predictor.retried,
                  max_mean_px=max(r["px"] for r in rows), max_mean_mm=max(r["mm"] for r in rows),
                  retry_seconds=predictor.retry_seconds, seconds=seconds, max_batch_seconds=max(timings), tests=checks)
    if args.details:
        with args.details.open("x") as f:
            json.dump(rows, f, allow_nan=False)
    print(json.dumps(report, allow_nan=False))
    return int(bool(report["wrong_final"] or report["timeouts"]))


if __name__ == "__main__":
    raise SystemExit(main())
