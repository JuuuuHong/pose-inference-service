"""로컬 CPU 검사용으로 합성곱을 결합한 공식 두 모델의 텐서 연산만 내보낸다."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/app")
from model import Model, reference


class Forward(torch.nn.Module):
    def __init__(self, network, head):
        super().__init__()
        self.backbone = network.backbone
        self.neck = network.neck
        self.head = head
        pre = network.data_preprocessor
        self.register_buffer("mean", pre.mean)
        self.register_buffer("std", pre.std)

    def forward(self, pixels):
        x = (pixels.permute(0, 3, 1, 2).float() - self.mean) / self.std
        return self.head(self.neck(self.backbone(x)))


@torch.no_grad()
def main():
    output = Path("/export")
    model = Model("cpu", "fp32", "filtered")
    det, pose = model.det, model.pose
    head, decoder = det.bbox_head, pose.head.decoder
    # 새 기준 모델이 들어오면 변환 계약을 먼저 확인한다.
    if (head.prior_generator.offset != 0 or not head.bbox_coder.clip_border
            or not head.use_sigmoid_cls or decoder.use_dark or pose.test_cfg.get("flip_test", False)):
        raise ValueError("지원하지 않는 검출 또는 좌표 변환 설정입니다.")
    sample = np.zeros((421, 618, 3), dtype=np.uint8)
    meta = model.det_input(dict(img=sample, img_id=0))["data_samples"].metainfo
    print("검출 입력", meta)
    data = dict(img=sample, bbox=np.array([[11, 15, 108, 230]], dtype=np.float32),
                bbox_score=np.ones(1, dtype=np.float32))
    data.update(pose.dataset_meta)
    sample_pose = model.pose_input(data)["data_samples"]
    print("관절 입력", sample_pose.input_center, sample_pose.input_scale,
          sample_pose.ori_shape, sample_pose.gt_instances.root_z)
    config = dict(folded=model.folded, strides=[s[0] for s in head.prior_generator.strides],
                  threshold=reference.DET_SCORE_THR, nms_pre=head.test_cfg.nms_pre,
                  max_per_img=head.test_cfg.max_per_img, iou=head.test_cfg.nms.iou_threshold,
                  split=decoder.simcc_split_ratio, z_range=decoder.z_range, root_z=decoder.root_z[0],
                  input_size=list(decoder.input_size))
    print("변환 설정", config)
    for name, network, component, h, w in (
            ("det", det, head, 640, 640), ("pose", pose, pose.head, 384, 288)):
        module = Forward(network, component).eval()
        example = torch.zeros((1, h, w, 3), dtype=torch.uint8)
        graph = torch.jit.trace(module, example, check_trace=False)
        # 기기 전용 연산으로 바꾸지 않고 다른 CPU에서 불러올 수 있게 한다.
        torch.jit.freeze(graph).save(str(output / f"{name}.pt"))
        print(name, "변환 완료")
    (output / "config.json").write_text(json.dumps(config) + "\n")


if __name__ == "__main__":
    main()
