"""RTMW3D의 텐서 연산을 캡처하고 매번 현재 상자로 좌표를 복원한다."""
import torch

import simcc
from detector_graph import FixedBatchGraph


class PoseGraph(FixedBatchGraph):
    """일괄 전처리 설정과 SimCC 디코더를 검증한 direct 모델에 사용한다."""

    def __init__(self, pose, allowed_batches, half):
        if (pose.training or pose.test_cfg.get("flip_test", False)
                or pose.test_cfg.get("output_heatmaps", False)):
            raise ValueError("관절 그래프에는 반전 검사와 히트맵 출력이 꺼진 평가 모델이 필요합니다.")

        compact_simcc = simcc.is_installed(pose.head)

        def forward(pixels):
            axes = pose.head(pose.extract_feat(pixels))
            # 정해진 크기의 축별 최댓값과 인덱스까지 캡처한다. CPU 전송은 포함하지 않는다.
            return (simcc.compact(axes),) if compact_simcc else axes

        super().__init__(forward, allowed_batches, shape=(3, 384, 288), label="관절")
        self.pose = pose
        self.half = half
        self.compact_simcc = compact_simcc

    @torch.no_grad()
    def __call__(self, pixels, data_samples):
        if len(data_samples) != pixels.shape[0]:
            raise ValueError("관절 입력과 좌표 복원 대상의 수가 다릅니다.")
        # 외부 autocast가 활성화돼도 워밍업에서 임시 변환한 가중치의 주소를 캡처하지 않는다.
        with torch.autocast("cuda", enabled=self.half, dtype=torch.float16, cache_enabled=False):
            outputs = self._run(pixels)
            if self.compact_simcc:
                instances = simcc.decode_compact(self.pose.head, outputs[0])
            else:
                instances = self.pose.head.decode(outputs)
            return self.pose.add_pred_to_datasample(instances, None, data_samples)
