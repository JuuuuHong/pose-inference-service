"""작은 연산의 Inductor 실행과 실제 모델의 FX 그래프 변환을 각각 확인한다."""
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, "/app")
from compile_features import install


class Features(torch.nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.register_buffer("offset", torch.tensor(offset))

    def extract_feat(self, x):
        return ((x + self.offset).relu() * 0.5,)


@torch.no_grad()
def check_inductor():
    det = Features(1.0).eval()
    pose = Features(-2.0).eval()
    x = torch.arange(-48, 48, dtype=torch.float32).reshape(2, 3, 4, 4)
    expected = [(det.extract_feat(t)[0], pose.extract_feat(t)[0]) for t in (x, -x)]
    compiled = install(det, pose)
    for t, pair in zip((x, -x), expected, strict=True):
        for network, reference in zip((det, pose), pair, strict=True):
            torch.testing.assert_close(network.extract_feat(t)[0], reference, rtol=0, atol=0)
    print(json.dumps(dict(torch=str(torch.__version__), device="cpu", compiled=compiled.stats())))


def check_features():
    from model import Model, decode_jpeg
    from practice_loadtool_v1.loadtool import check_answer, load_answers, with_random_comment

    data = Path(__file__).parent / "data"
    items, tolerance = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    image_path, expected = items[0]
    image = decode_jpeg(with_random_comment(image_path.read_bytes()))
    model = Model("cpu", "fp32", "direct", batch_pixels=True)
    reference = model([image])

    def interpreter(graph, inputs):
        return torch.fx.Interpreter(graph).run

    with patch("compile_features._inductor", return_value=interpreter):
        helper = install(model.det, model.pose)
        actual = model([image])
    xy, xyz = actual[0]
    status, _ = check_answer(dict(keypoints_2d=xy, keypoints_3d=xyz), expected, tolerance)
    if actual != reference or status != "ok":
        raise RuntimeError("공식 모델의 FX 변환 전후 좌표 또는 정답 기준을 확인하세요.")
    print(json.dumps(dict(torch=str(torch.__version__), device="cpu", backend="fx", trial="direct",
                          identical=1, passed=1, compiled=helper.stats())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", action="store_true")
    if parser.parse_args().features:
        check_features()
    else:
        check_inductor()
