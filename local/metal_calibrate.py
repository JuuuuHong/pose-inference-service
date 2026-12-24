"""연습 도구의 변형을 서로 다른 원본 세 집합에 적용해 재추론 신호를 수집한다."""
import argparse
import json
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np
import torch

from confidence_rules import select
from metal_confidence import CompactMetal, Observed, decode_jpeg, loadtool
from risk_features import features


ROOT = Path(__file__).resolve().parent
GROUPS = ("development", "validation", "holdout")
RULES = ("weak", "cautious", "strict")
VERSION = 1


def split_sources(paths, seed):
    paths = sorted(paths)
    if len(paths) != 1000 or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("서로 다른 연습 사진 1,000장이 필요합니다.")
    random.Random(seed).shuffle(paths)
    return (paths[:600], paths[600:800], paths[800:])


def run_set(fast, full, paths, count, seed, batch, tolerance, label):
    started = time.perf_counter()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        # 변형 생성기는 디렉터리를 받는다. 각 집합에 속한 파일만 연결하고 원본은 바꾸지 않는다.
        root = Path(tmp)
        for i, path in enumerate(paths):
            (root / f"{i:04d}.jpg").symlink_to(path.resolve())
        for offset in range(0, count, 200):
            # 한꺼번에 모든 사진을 메모리에 올리지 않는다. 블록별 난수열도 겹치지 않게 한다.
            current = min(200, count - offset)
            variants = loadtool.make_variants(root, current, seed + offset // 200)
            for j in range(0, current, batch):
                images = [decode_jpeg(loadtool.with_random_comment(b)) for b in variants[j:j+batch]]
                if any(im is None for im in images):
                    raise ValueError("변형 JPEG 디코딩에 실패했습니다.")
                candidates = fast(images)
                signals = features(fast.scores, fast.top_two)
                masks = {r: select(fast.scores, fast.top_two, r) for r in RULES}
                for i, (image, (xy, xyz)) in enumerate(zip(images, candidates, strict=True)):
                    (true_xy, true_xyz), = full([image])
                    two = loadtool.mean_dist(xy, true_xy) / tolerance["keypoints_2d_px"]
                    three = loadtool.mean_dist(xyz, true_xyz) * 1000 / tolerance["keypoints_3d_mm"]
                    if not np.isfinite([two, three]).all():
                        raise ValueError("좌표에 유한하지 않은 값이 있습니다.")
                    results.append(dict(signals={k: float(v[i]) for k, v in signals.items()},
                                        flags={k: bool(v[i]) for k, v in masks.items()},
                                        ratio=max(two, three), xy=two, xyz=three))
            print(label, len(results), "/", count, "변형 처리 완료", flush=True, file=sys.stderr)
    if len(results) != count:
        raise ValueError("집계 수를 확인하세요.")
    return dict(group=label, sources=len(paths), n=count, variant_seed=seed, rows=results,
                elapsed_s=round(time.perf_counter() - started, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4191)
    parser.add_argument("--counts", type=int, nargs=3, default=(2400, 1200, 1400))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not 0 <= args.seed <= 10**7 or any(n < 1 or n > 10000 for n in args.counts):
        parser.error("분할 시드 또는 표본 수가 올바르지 않습니다.")
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    data = ROOT / "data"
    items, tolerance = loadtool.load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    groups = split_sources([p for p, _ in items], args.seed)
    del items
    torch.set_num_threads(1)
    full = CompactMetal()
    fast = Observed(["pose"], True, {"det": "features"}, share=full)
    for i, (label, paths, n) in enumerate(zip(GROUPS, groups, args.counts, strict=True)):
        r = run_set(fast, full, paths, n, args.seed + (i+1)*100, 4, tolerance, label)
        r.update(split_seed=args.seed, device="mps", reference="mps-fp32-b1", batch=4,
                 tolerance=tolerance, version=VERSION, torch=str(torch.__version__))
        with (args.out / (label + ".json")).open("x") as f:
            json.dump(r, f, allow_nan=False)
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
