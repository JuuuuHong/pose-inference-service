"""실제 기준 컨테이너의 합성곱 호출과 별도 ONNX 연산량 계산을 대조한다."""
from contextlib import ExitStack
import json
from pathlib import Path

import torch
import torch_math as policy
from model import Model


def inspect():
    torch.set_num_threads(2)
    model = Model("cpu", "fp32", "direct", batch_pixels=True)
    records = {stage: {} for stage in ("det", "pose")}

    def register(stage, path, layer):
        area = policy._area(stage, path)
        spatial = layer.kernel_size == (3, 3) and layer.stride == (1, 1)
        key = area + ("/3x3" if spatial else "/other")
        if (layer.training or layer.weight.dtype != torch.float32
                or not layer.weight.is_contiguous(memory_format=torch.channels_last)):
            raise ValueError("합성곱 모드, 가중치 정밀도, 메모리 배치를 확인하세요. " + path)

        def count(module, inputs, output):
            n, channels, height, width = output.shape
            if n != 1 or channels != layer.out_channels or output.dtype != torch.float32:
                raise ValueError("CPU 합성곱 출력이 다릅니다.")
            row = records[stage].setdefault(key, dict(calls=0, mac_per_image=0))
            row["calls"] += 1
            row["mac_per_image"] += height * width * layer.weight.numel()
        return layer.register_forward_hook(count)

    with ExitStack() as stack:
        for stage in records:
            for path, layer in getattr(model, stage).named_modules():
                if isinstance(layer, torch.nn.Conv2d):
                    stack.callback(register(stage, path, layer).remove)
        model.warmup((1,))
    reference = json.loads(Path("/expected-mac.json").read_text())["models"]
    totals = {}
    for stage, rows in records.items():
        ref = reference[stage]["counted"]["Conv"]
        totals[stage] = dict(count=sum(r["calls"] for r in rows.values()),
                             mac=sum(r["mac_per_image"] for r in rows.values()))
        if totals[stage] != ref:
            raise ValueError(f"다른 그래프의 합성곱 연산 수를 확인하세요. {stage} {totals[stage]} {ref}")
    profiles = {}
    for name in policy.profiles():
        grouped = {stage: {key: dict(row, tf32_allowed=policy._enabled(
            name, stage, key.split("/")[0], key.endswith("/3x3")))
            for key, row in rows.items()} for stage, rows in records.items()}
        policy._check_stats(name, grouped)
        profiles[name] = {stage: sum(r["mac_per_image"] for r in rows.values() if r["tf32_allowed"])
                          for stage, rows in grouped.items()}
    return dict(device="cpu", torch=str(torch.__version__), batch=1, folded=model.folded,
                convolutions=totals, groups=records, tf32_allowed_mac=profiles,
                note="입력 한 장의 합성곱 호출을 기록했다. TF32 허용 연산량은 설정상 범위이며 CPU에서는 TF32를 사용하지 않았다.")


if __name__ == "__main__":
    print(json.dumps(inspect(), ensure_ascii=False, allow_nan=False))
