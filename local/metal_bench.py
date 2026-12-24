"""맥의 내장 GPU로 검출과 관절 모델을 반복 검증한다. L4 수치와 합치지 않는다."""
import argparse
import asyncio
import io
import json
import math
import os
import random
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

if __package__:
    from .native_cpu import NativeCPU, decode_jpeg, restore_pose
    from .onnx_export import SOURCE, TARGET, digest
else:
    from native_cpu import NativeCPU, decode_jpeg, restore_pose
    from onnx_export import SOURCE, TARGET, digest


def lower_scalars(graph):
    """실수 텐서에 곱하거나 나누는 0차원 상수만 MPS가 지원하는 자료형으로 바꾼다."""
    changes = []
    for node in graph.nodes():
        if node.kind() != "prim::Constant":
            continue
        tensor = node.output().toIValue()
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float64:
            continue
        if (tensor.ndim or not torch.isfinite(tensor.float()).item() or
                any(u.user.kind() not in {"aten::mul", "aten::div"} or u.offset != 1
                    for u in node.output().uses())):
            raise ValueError("지원하지 않는 배정밀도 가중치 또는 연산입니다.")
        changes.append((node, tensor.float()))
    for node, value in changes:
        node.t_("value", value)
    return len(changes)


def lower_weights(graph):
    """연산을 바꾸지 않고 자동 혼합 정밀도가 변환할 독립 합성곱·선형층 계수만 미리 반올림한다."""
    changes = []
    for node in graph.nodes():
        if node.kind() != "prim::Constant":
            continue
        value = node.output().toIValue()
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            continue
        uses = node.output().uses()
        if uses and all(u.user.kind() in {"aten::_convolution", "aten::linear"} and u.offset in (1, 2)
                        for u in uses):
            lo, hi = torch.aminmax(value)
            if not (-65504 <= lo.item() <= hi.item() <= 65504):
                raise ValueError("반정밀도로 나타낼 수 없는 가중치입니다.")
            changes.append((node, value.half()))
    for node, value in changes:
        node.t_("value", value)
    return sum(value.numel() * 2 for _, value in changes)


def load_metal(name, manifest, preconvert=False, scope=None):
    source = SOURCE / f"{name}.pt"
    if digest(source) != manifest[name]["source_sha256"]:
        raise ValueError(f"{name} 가중치가 로컬 내보내기 기록과 다릅니다.")
    if name == "det" and not (preconvert or scope):
        return torch.jit.load(str(source), map_location="mps").eval()
    if name not in ("pose", "det"):
        raise ValueError("알 수 없는 모델입니다.")
    module = torch.jit.load(str(source), map_location="cpu").eval()
    if name == "pose" and lower_scalars(module.graph) != 4:
        raise ValueError("공식 관절 모델의 상수 구성이 바뀌었습니다.")
    if preconvert and not lower_weights(module.graph):
        raise ValueError("바꿀 수 있는 합성곱이나 선형층이 없습니다.")
    if scope:
        if __package__:
            from .metal_layers import partition
        else:
            from metal_layers import partition
        partition(module.graph, name, scope)
    # 동결된 TorchScript의 상수도 장치로 이동시킨다. 원본 파일에는 쓰지 않는다.
    with io.BytesIO() as buffer:
        torch.jit.save(module, buffer)
        del module
        buffer.seek(0)
        return torch.jit.load(buffer, map_location="mps").eval()


class MetalModel(NativeCPU):
    def __init__(self, half=(), preconvert=False, scopes=None, *, share=None):
        if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("CPU로 연산을 넘기지 않는 MPS 환경이 필요합니다.")
        manifest = json.loads((TARGET / "manifest.json").read_text())
        config = SOURCE / "config.json"
        if digest(config) != manifest["config_sha256"]:
            raise ValueError("내보낸 가중치와 설정이 다릅니다.")
        self.cfg = json.loads(config.read_text())
        self.folded = self.cfg["folded"]
        self.half = frozenset(half)
        if not self.half.issubset({"det", "pose"}) or (preconvert and not self.half):
            raise ValueError("사전 변환할 혼합 정밀도 모델을 지정하세요.")
        scopes = scopes or {}
        if self.half.intersection(scopes) or set(scopes) - {"det", "pose"}:
            raise ValueError("하나의 모델에 자동 반정밀도와 부분 변환을 같이 설정할 수 없습니다.")
        self.layers = {}
        self.precisions = {}
        for key in ("det", "pose"):
            signature = (key in self.half, preconvert and key in self.half, scopes.get(key),
                         manifest[key]["source_sha256"], manifest["config_sha256"])
            self.precisions[key] = signature
            # 교차 비교용 두 경로가 같은 모델을 쓸 때만 동결한 가중치를 공유한다.
            # 요청의 입력과 추론 결과는 공유하지 않는다.
            if share is not None and signature == share.precisions[key]:
                self.layers[key] = share.layers[key]
            else:
                self.layers[key] = load_metal(key, manifest, signature[1], scopes.get(key))
        self.dtypes = {}
        cv2.setNumThreads(1)

    def forward(self, name, pixels):
        with torch.autocast(device_type="mps", dtype=torch.float16, enabled=name in self.half):
            return self.layers[name](pixels.to("mps"))

    def copy(self, name, values):
        if not all(t.device.type == "mps" for t in values):
            raise RuntimeError("모델이 내장 GPU에서 실행되지 않았습니다.")
        self.dtypes[name] = [str(t.dtype) for t in values]
        return [t.cpu().float() for t in values]

    def det(self, pixels):
        scores, distances = self.forward("det", pixels)
        values = self.copy("det", (*scores, *distances))
        return values[:len(scores)], values[len(scores):]

    def pose(self, pixels):
        return self.copy("pose", self.forward("pose", pixels))


class CompactMetal(MetalModel):
    """실제 서버와 동일한 검출·관절 축약을 MPS에서도 검증한다."""
    def __init__(self, *args, ranked=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.ranked = ranked
        self.release_stats()

    def release_stats(self):
        totals = getattr(self, "stats", {})
        self.stats = dict(detections=0, fallback=0, ties_above_threshold=0, close_above_threshold=0,
                          crowded=0, det_bytes=0, pose_bytes=0)
        return totals

    def det(self, pixels):
        return self.forward("det", pixels)

    def candidates(self, outputs):
        import person
        scores, distances = outputs
        return person.candidates((tuple(s.float() for s in scores), tuple(d.float() for d in distances)),
                                 ranked=self.ranked)

    def boxes(self, outputs, images, inverse):
        import person
        if not all(v.device.type == "mps" for group in outputs for v in group):
            raise RuntimeError("검출 요약에 MPS 출력이 필요합니다.")
        scores, distances = outputs
        self.dtypes["det"] = [str(v.dtype) for v in (*scores, *distances)]
        grids = [(s.shape[2], s.shape[3], (step, step))
                 for s, step in zip(scores, self.cfg["strides"], strict=True)]
        limit = min(self.cfg["nms_pre"], self.cfg["max_per_img"])
        info = self.candidates(outputs)
        self.stats["detections"] += len(images)
        self.stats["det_bytes"] += info.nbytes
        # 같은 점수로 인해 원본 NMS 정렬에 따라 선택이 달라질 수 있는 입력 수를 센다.
        first, second = info[:, 0], info[:, 1]
        eligible = first >= np.float32(.3)
        self.stats["ties_above_threshold"] += int((eligible & (first == second)).sum())
        self.stats["close_above_threshold"] += int((eligible & (first-second < 1e-5)).sum())
        self.stats["crowded"] += int((eligible & (info[:, 3] > limit)).sum())
        boxes = []
        for i, (row, image, inv) in enumerate(zip(info, images, inverse, strict=True)):
            meta = dict(ori_shape=image.shape[:2], img_shape=(640, 640),
                        scale_factor=(1 / float(inv[0]), 1 / float(inv[1])))
            value = person.decode(row, grids, meta, limit)
            if value is None:
                self.stats["fallback"] += 1
                original = tuple([v[i:i+1].cpu().float() for v in group] for group in outputs)
                self.stats["det_bytes"] += sum(v[i:i+1].nbytes for group in outputs for v in group)
                value, = super().boxes(original, [image], [inv])
            boxes.append(value)
        return boxes

    def pose(self, pixels):
        import simcc
        axes = self.forward("pose", pixels)
        self.dtypes["pose"] = [str(v.dtype) for v in axes]
        if not all(v.device.type == "mps" for v in axes):
            raise RuntimeError("관절 축약에 MPS 출력이 필요합니다.")
        packed = simcc.compact(axes)
        self.stats["pose_bytes"] += packed.nbytes
        return packed.cpu().float().numpy()

    def coordinates(self, axes, centers, scales, images):
        return [restore_pose(row[:, :3], center, scale, image.shape, self.cfg)
                for row, center, scale, image in zip(axes, centers, scales, images, strict=True)]


def main():
    from bench_model import benchmark
    from evaluate import evaluate
    from practice_loadtool_v1.loadtool import load_answers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--seed", type=int, default=233)
    parser.add_argument("--batch", type=int, nargs="+", default=[1])
    parser.add_argument("--half", choices=["det", "pose"], nargs="+", default=[])
    parser.add_argument("--preconvert", action="store_true")
    parser.add_argument("--compact", action="store_true", help="양쪽 모델 출력을 장치에서 먼저 축약")
    parser.add_argument("--det-fp16", help="features, head, all 또는 합성곱 번호 구간(예: 61-164)")
    parser.add_argument("--pose-fp16", help="features, head, all 또는 합성곱 번호 구간(예: 45-140)")
    parser.add_argument("--http-only", action="store_true", help="예열 후 개별 추론을 생략하고 HTTP 응답만 검증")
    parser.add_argument("--rps", type=float, nargs="+")
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--compare-stages", action="store_true", help="순차·병렬 배치를 앞뒤로 바꿔 가며 HTTP 검사")
    args = parser.parse_args()
    data = Path(__file__).parent / "data"
    items, tol = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if not 1 <= args.limit <= len(items) or any(not 1 <= n <= min(16, args.limit) for n in args.batch):
        parser.error("표본 수와 배치 크기를 확인하세요.")
    if args.rps and any(not math.isfinite(r) or r <= 0 or args.seconds * r < 1 for r in args.rps):
        parser.error("구간별 요청은 하나 이상이어야 합니다.")
    if (args.compare_stages or args.http_only) and not args.rps:
        parser.error("단계 비교에 사용할 --rps가 필요합니다.")
    if args.preconvert and not args.half:
        parser.error("가중치 사전 변환 시 혼합 정밀도를 적용할 단계를 지정하세요.")
    torch.set_num_threads(1)
    random.Random(args.seed).shuffle(items)
    items = items[:args.limit]
    start = perf_counter()
    scopes = {key: value for key, value in [("det", args.det_fp16), ("pose", args.pose_fp16)] if value}
    from metal_layers import bounds
    try:
        for name, scope in scopes.items():
            bounds(name, scope)
    except ValueError as exc:
        parser.error(str(exc))
    model = (CompactMetal if args.compact else MetalModel)(args.half, args.preconvert, scopes)
    sample = [decode_jpeg(p.read_bytes()) for p, _ in items[:max(args.batch)]]
    for _ in range(3):
        model(sample[:1])
    for n in (range(2, max(args.batch) + 1) if args.rps else sorted(set(args.batch) - {1})):
        model(sample[:n])
    info = dict(device="mps", torch=torch.__version__, seed=args.seed, startup_s=round(perf_counter()-start, 3),
                autocast=args.half, preconverted=args.preconvert, fp16_convs=scopes, output_dtypes=model.dtypes)
    if args.compact:
        model.release_stats()

    def metadata():
        if args.compact:
            return dict(info, compact=model.release_stats())
        return info

    passed = True
    for n in args.batch:
        if not args.http_only:
            stats = evaluate(model, items, tol, n, timings=True, decode_jpeg=decode_jpeg)
            print(json.dumps(dict(**metadata(), **stats), allow_nan=False), flush=True)
            passed &= not stats["wrong"] and not stats["images_over_model_deadline"]
        if args.rps:
            order = (False, True, True, False) if args.compare_stages else (False,)
            for trial, split in enumerate(order):
                extra = dict(detect=model.detect_people) if split else {}
                stages = asyncio.run(benchmark(model.estimate_poses if split else model, decode_jpeg,
                                               items, tol, args.rps, args.seconds, batch_size=n, **extra))
                report = dict(**metadata(), batch=n, trial=trial, separate_stages=split, stages=stages)
                print(json.dumps(report, allow_nan=False), flush=True)
                passed &= all(s["schedule_ok"] and s["counts"]["ok"] == s["planned"] for s in stages)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
