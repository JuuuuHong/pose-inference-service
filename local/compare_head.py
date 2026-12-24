"""동일한 검출 특징에 두 가지 후처리를 적용해 시간과 선택한 박스를 비교한다."""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mmengine.dataset import pseudo_collate

sys.path.insert(0, "/app")
from model import Model, decode_jpeg, filtered_config, reference
from person import predict
from practice_loadtool_v1.loadtool import load_answers, with_random_comment


def run_head(head, outputs, meta, shape, config):
    begin = time.perf_counter()
    if config is None:
        fallback = 0

        def select(results, shapes):
            nonlocal fallback
            fallback += len(results)
            return reference.pick_boxes(results, shapes)

        box, = predict(head, outputs, [meta], select)
        return (time.perf_counter() - begin) * 1000, fallback, box
    pred, = head.predict_by_feat(*outputs, batch_img_metas=[meta], cfg=config, rescale=True)
    box, = reference.pick_boxes([SimpleNamespace(pred_instances=pred)], [shape])
    return (time.perf_counter() - begin) * 1000, len(pred), box


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    data = Path(__file__).parent / "data"
    items, _ = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if not 1 <= args.limit <= len(items) or not 1 <= args.repeats <= 100:
        parser.error("사진 수와 반복 횟수를 확인하세요.")
    random.Random(args.seed).shuffle(items)
    model = Model("cpu", "fp32", "direct" if args.direct else "fused")
    head = model.det.bbox_head
    configs = [head.test_cfg, None if args.direct else filtered_config(head)]
    elapsed, counts = [[], []], [[], []]
    mismatched = []
    for path, _ in items[:args.limit]:
        image = decode_jpeg(with_random_comment(path.read_bytes()))
        item = model.det_input(dict(img=image, img_id=0))
        batch = model.det.data_preprocessor(pseudo_collate([item]), training=False)
        outputs = head(model.det.extract_feat(batch["inputs"]))
        meta = batch["data_samples"][0].metainfo
        boxes = [None, None]
        # 각 설정을 한 번씩 예열하고 실행 순서를 번갈아 바꾼다.
        for step in range(args.repeats + 1):
            for index in (step % 2, 1 - step % 2):
                ms, count, boxes[index] = run_head(head, outputs, meta, image.shape[:2], configs[index])
                if step:
                    elapsed[index].append(ms)
                else:
                    counts[index].append(count)
            if not np.array_equal(*boxes) and path.name not in mismatched:
                mismatched.append(path.name)
    print(json.dumps(dict(n=args.limit, seed=args.seed, repeats=args.repeats,
                          median_ms=[round(statistics.median(a), 3) for a in elapsed],
                          profiles=["original_nms", "direct"] if args.direct else ["fused", "filtered"],
                          detections=counts[:1] if args.direct else counts,
                          direct_fallback=sum(counts[1]) if args.direct else None, mismatched=mismatched)))
    return int(bool(mismatched))


if __name__ == "__main__":
    sys.exit(main())
