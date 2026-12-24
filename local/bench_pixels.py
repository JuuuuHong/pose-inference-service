"""검출·관절 모델의 기존 입력과 일괄 입력에 대해 픽셀, 메타데이터, 준비 시간을 교차 비교한다."""
import argparse
import asyncio
import json
import random
import sys
from pathlib import Path
from statistics import median
from time import monotonic, perf_counter

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "inference"
sys.path.insert(0, str(SOURCE) if SOURCE.is_dir() else "/app")
from batch_pixels import detector_batch, pose_batch, resize_batch
from practice_loadtool_v1.loadtool import with_random_comment


def pose_functions(model, decode_jpeg, pseudo_collate):
    def boxes_for(images):
        # 가로·세로·소수점 좌표와 전체 사진을 번갈아 넣는다.
        crops = [(0., 0., 1., 1.), (.05, .26, .96, .63), (.27, .04, .65, .97)]
        return [np.float32(crops[(h + w) % 3]) * np.float32([w, h, w, h])
                for h, w, _ in (im.shape for im in images)]

    def meta(samples):
        return [dict(ori_shape=tuple(s.ori_shape), input_size=tuple(s.input_size),
                     center=s.input_center.tolist(), scale=s.input_scale.tolist(),
                     root_z=list(s.gt_instances.root_z), boxes=s.gt_instances.bboxes.tolist(),
                     scores=s.gt_instances.bbox_scores.tolist(),
                     camera=s.gt_instances.get("camera_params")) for s in samples]

    def original(images):
        inputs = []
        for image, box in zip(images, boxes_for(images), strict=True):
            sample = dict(img=image, bbox=box[None], bbox_score=np.ones(1, dtype=np.float32))
            sample.update(model.pose.dataset_meta)
            inputs.append(model.pose_input(sample))
        values = model.pose.data_preprocessor(pseudo_collate(inputs), training=False)
        return values["inputs"], values["data_samples"]

    def packed(images):
        return pose_batch(images, boxes_for(images), model.pose)

    return decode_jpeg, original, packed, meta


def functions(official, pose):
    if official:
        from model import Model, decode_jpeg
        from mmengine.dataset import pseudo_collate

        model = Model("cpu", "fp32", "direct", batch_pixels=True)
        if pose:
            return pose_functions(model, decode_jpeg, pseudo_collate)
        pre = model.det.data_preprocessor

        def original(images):
            inputs = [model.det_input(dict(img=im, img_id=i)) for i, im in enumerate(images)]
            values = pre(pseudo_collate(inputs), training=False)
            return values["inputs"], [s.metainfo for s in values["data_samples"]]

        return decode_jpeg, original, lambda images: detector_batch(images, pre), None

    from native_cpu import decode_jpeg, detector_input

    def original(images):
        pixels, inverse = zip(*(detector_input(im) for im in images))
        return torch.from_numpy(np.stack(pixels)), np.asarray(inverse)

    def packed(images):
        pixels, shapes = resize_batch(images)
        inverse = np.array([[width / w, height / h] * 2 for height, width, h, w in shapes], np.float32)
        return torch.from_numpy(pixels), inverse

    return decode_jpeg, original, packed, None


@torch.no_grad()
def run(files, batch_size, repeats, official, funcs):
    decode, original, packed, extract = funcs
    totals = [0., 0.]
    pairs = [[], []]
    for start in range(0, len(files), batch_size):
        images = [decode(with_random_comment(p.read_bytes())) for p in files[start:start + batch_size]]
        if not start:
            original(images)
            packed(images)
        for repeat in range(repeats):
            first = (repeat + start // batch_size) % 2
            got = [None, None]
            for i in (first, 1 - first):
                before = perf_counter()
                got[i] = (original, packed)[i](images)
                elapsed = (perf_counter() - before) * 1000
                totals[i] += elapsed
                pairs[i].append(elapsed / len(images))
            (old, meta), (new, compact_meta) = got
            if not torch.equal(old, new) or old.stride() != new.stride() or old.dtype != new.dtype:
                diff = (old != new).sum().item()
                raise AssertionError(f"{start}번 묶음의 텐서 불일치, 다른 원소 {diff}개, 보폭 {old.stride()} / {new.stride()}")
            if official:
                if extract:
                    meta, compact_meta = extract(meta), extract(compact_meta)
                if meta != compact_meta:
                    raise AssertionError(f"메타데이터 불일치 {meta[0]} / {compact_meta[0]}")
            else:
                np.testing.assert_array_equal(meta, compact_meta)
            del got, old, new
    return dict(n=len(files), batch=batch_size, repeats=repeats, official=official,
                identical=len(files), ms_per_image=[round(t / len(files) / repeats, 5) for t in totals],
                median_ms_per_image=[round(median(v), 5) for v in pairs],
                reduction_pct=round(100 * (1 - totals[1] / totals[0]), 3))


def check_predictions(args):
    from evaluate import http_check
    from model import Model, decode_jpeg
    from pipeline import DetectionPipeline
    from practice_loadtool_v1.loadtool import check_answer, load_answers, mean_dist

    data = HERE / "data"
    items, tol = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    random.Random(args.seed).shuffle(items)
    items = items[:args.limit]
    model = Model("cpu", "fp32", "direct", batch_pixels=True)
    model.warmup()
    pipeline = DetectionPipeline(model) if args.prefetch else None
    for size in args.batch:
        matches = passed = 0
        max_px = max_mm = 0.
        for start in range(0, len(items), size):
            group = items[start:start + size]
            images = [decode_jpeg(with_random_comment(path.read_bytes())) for path, _ in group]
            if pipeline is None:
                model.batch_pixels = False
                base = model(images)
                model.batch_pixels = True
                actual = model(images)
            else:
                # 준비 순서와 추론 순서가 달라져도 좌표와 사진이 바뀌지 않아야 한다.
                def prepare():
                    return [pipeline._prepare(im, monotonic() + 10) for im in images][::-1]

                inputs = prepare()
                normalizer = model.det.data_preprocessor
                x, meta = detector_batch(images[::-1], normalizer)
                y, prefetched_meta = detector_batch(images[::-1], normalizer, prepared=[v.detection for v in inputs])
                if not torch.equal(x, y) or x.stride() != y.stride() or meta != prefetched_meta:
                    raise RuntimeError("선행 처리한 검출 텐서 또는 사진 정보가 달라졌습니다.")
                base = model(images[::-1])[::-1]
                actual = pipeline(prepare())[::-1]
            for a, b, (_, truth) in zip(base, actual, group, strict=True):
                matches += a == b
                status, _ = check_answer(dict(keypoints_2d=b[0], keypoints_3d=b[1]), truth, tol)
                passed += status == "ok"
                max_px = max(max_px, mean_dist(b[0], truth["k2"]))
                max_mm = max(max_mm, mean_dist(b[1], truth["k3"]) * 1000)
        print(json.dumps(dict(batch=size, n=len(items), seed=args.seed, threads=args.threads, identical=matches,
                              prefetch=args.prefetch, passed=passed, max_px=round(max_px, 5),
                              max_mm=round(max_mm, 5))), flush=True)
        if matches != len(items) or passed < .95 * len(items):
            raise RuntimeError("최종 좌표 일치 또는 정답률 조건을 충족하지 못했습니다.")
    if not asyncio.run(http_check(model, items, tol, max(args.batch), 1, decode_jpeg, pipeline=pipeline)):
        raise RuntimeError("일괄 전처리의 단독 HTTP 검증에 실패했습니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--pose", action="store_true")
    parser.add_argument("--verify", action="store_true", help="실제 두 모델의 좌표 대조 및 단독 HTTP 검사")
    parser.add_argument("--prefetch", action="store_true", help="일괄 입력으로 검출 선행 처리 전후의 차이 확인")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 3, 4, 8])
    parser.add_argument("--seed", type=int, default=233)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    files = sorted((HERE / "data/coco_practice_v1/images").glob("*.jpg"))
    if (not 1 <= args.limit <= len(files) or not 1 <= args.repeats <= 20
            or not 1 <= args.threads <= 32 or any(not 1 <= b <= min(32, args.limit) for b in args.batch)):
        parser.error("사진 수, 스레드 수, 반복 횟수와 배치 크기를 확인하세요.")
    random.Random(args.seed).shuffle(files)
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    if args.prefetch and not args.verify:
        parser.error("--prefetch에는 --verify가 필요합니다.")
    if args.verify:
        if not args.official or args.pose:
            parser.error("두 모델을 함께 검증하려면 --official --verify를 지정하세요.")
        return check_predictions(args)
    if args.pose and not args.official:
        parser.error("관절 전처리 비교는 기준 모델이 있는 컨테이너에서만 가능합니다.")
    funcs = functions(args.official, args.pose)
    for size in args.batch:
        data = run(files[:args.limit], size, args.repeats, args.official, funcs)
        print(json.dumps(dict(**data, stage="pose" if args.pose else "det", seed=args.seed,
                              threads=args.threads, torch=str(torch.__version__),
                              cv2=cv2.__version__)), flush=True)


if __name__ == "__main__":
    main()
