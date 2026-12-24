"""같은 MPS 모델 출력으로 서버 축약, ONNX 네 후처리와 원래 박스를 나란히 확인한다."""
import argparse
from collections import Counter
import json
import random
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

if __package__:
    from . import onnx_best, onnx_fixed
    from .evaluate import evaluate, load_answers
    from .metal_bench import CompactMetal, decode_jpeg
    from .native_cpu import NativeCPU
    from .onnx_compact import compact_graph
    from .onnx_cpu import OnnxModel
    from .onnx_export import MODELS
else:
    import onnx_best
    import onnx_fixed
    from evaluate import evaluate, load_answers
    from metal_bench import CompactMetal, decode_jpeg
    from native_cpu import NativeCPU
    from onnx_compact import compact_graph
    from onnx_cpu import OnnxModel
    from onnx_export import MODELS


def heads():
    session = ort.SessionOptions()
    session.intra_op_num_threads = session.inter_op_num_threads = 1
    session.add_session_config_entry("session.intra_op.allow_spinning", "0")
    result = {}
    for name, model in (("dynamic", compact_graph(onnx_best.raw_head(), "det")),
                        ("pairs", onnx_fixed.fixed_graph(onnx_best.raw_head(), pairs=True)),
                        ("best", onnx_best.best_graph(onnx_best.raw_head())),
                        ("ranked", onnx_best.best_graph(onnx_best.raw_head(), ranked=True))):
        result[name] = ort.InferenceSession(model.SerializeToString(), session, providers=["CPUExecutionProvider"])
    return result


class AuditHeads(CompactMetal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.heads = heads()
        self.reader = OnnxModel.__new__(OnnxModel)
        self.reader.cfg = self.cfg
        self.reader.compact = True
        self.clear()

    def clear(self):
        self.release_stats()
        self.results = {name: Counter() for name in (*self.heads, "direct")}
        self.bin_changes = 0

    def boxes(self, outputs, images, inverse):
        direct = super().boxes(outputs, images, inverse)
        raw = tuple([t.cpu().float() for t in group] for group in outputs)
        reference = NativeCPU.boxes(self, raw, images, inverse)
        feeds = dict(zip(MODELS["det"][1], (v.numpy() for group in raw for v in group), strict=True))
        self.count("direct", direct, reference)
        for name, session in self.heads.items():
            tracked = self.results[name]
            outs = session.run(None, feeds)
            if name == "dynamic":
                rows, = outs
                tracked["bytes"] += rows.nbytes
            else:
                ids, values, dense = outs
                tracked["bytes"] += ids.nbytes + values.nbytes
                tracked["per_image_bytes"] += ids.nbytes + values.nbytes
                def read():
                    tracked["fallback_batches"] += 1
                    tracked["bytes"] += dense.nbytes
                    return dense
                module = onnx_fixed if name == "pairs" else onnx_best
                rows = module.restore_cells(ids, values, read)
                # 이론상 한 장씩만 복사할 수 있다면 필요한 추가 전송량을 함께 센다.
                for i in range(len(images)):
                    def single():
                        tracked["fallback_images"] += 1
                        tracked["per_image_bytes"] += dense[i:i+1].nbytes
                        return dense[i:i+1]
                    module.restore_cells(ids[i:i+1], values[i:i+1], single)
            boxes = self.reader.boxes(torch.from_numpy(rows), images, inverse)
            self.count(name, boxes, reference)
        return direct

    def count(self, name, values, reference):
        pairs = list(zip(values, reference, strict=True))
        result = self.results[name]
        result["exact_boxes"] += sum(int(np.array_equal(a, b)) for a, b in pairs)
        result["max_abs_difference"] = max(result.get("max_abs_difference", 0.),
                                            max(float(np.abs(a-b).max()) for a, b in pairs))

    def pose(self, pixels):
        import simcc
        outputs = self.forward("pose", pixels)
        packed = simcc.compact(outputs)
        self.stats["pose_bytes"] += packed.nbytes
        actual = packed.cpu().float().numpy()
        x, y, z = (v.cpu().float().numpy() for v in outputs)
        bins = np.stack([v.argmax(-1) for v in (x, y, z)], axis=-1)
        bins[np.minimum(x.max(-1), y.max(-1)) <= 0] = -1
        self.bin_changes += int(np.count_nonzero((bins != actual[:, :, :3]).any(axis=(1, 2))))
        return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=541)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--half", action="store_true", help="검출 특징과 관절 FP16 경로도 대조한다.")
    parser.add_argument("--ranked", action="store_true", help="실제 검출 그래프의 순위 상계 연산을 호출한다.")
    args = parser.parse_args()
    data = Path(__file__).parent / "data"
    items, tolerance = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if not 1 <= args.batch <= args.limit <= len(items) or args.batch > 16:
        parser.error("표본 수와 배치 크기를 확인하세요.")
    random.Random(args.seed).shuffle(items)
    torch.set_num_threads(1)
    params = (["pose"], True, {"det": "features"}) if args.half else ()
    model = AuditHeads(*params, ranked=args.ranked)
    sample = [decode_jpeg(p.read_bytes()) for p, _ in items[:args.batch]]
    # 첫 실행 뒤 JIT 최적화로 다음 실행이 지연될 수 있다. 검사 전에 같은 배치를 세 번 돈다.
    for _ in range(3):
        model(sample)
    model.clear()
    summary = evaluate(model, items[:args.limit], tolerance, args.batch, decode_jpeg=decode_jpeg)
    report = dict(runtime=dict(model="mps", heads="cpu", torch=torch.__version__, ort=ort.__version__),
                  seed=args.seed, half=args.half, ranked=args.ranked, compact=model.stats, same_input=model.results,
                  bin_changes=model.bin_changes, **summary)
    # 비교를 위해 모든 출력까지 복사했으므로 실행 속도를 실제 배포 수치로 쓰지 않는다.
    print(json.dumps(report, allow_nan=False))
    return int(bool(summary["wrong"] or summary["images_over_model_deadline"] or model.bin_changes
                    or any(v["exact_boxes"] != args.limit for v in model.results.values())))


if __name__ == "__main__":
    sys.exit(main())
