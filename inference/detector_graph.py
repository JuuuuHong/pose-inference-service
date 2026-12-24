"""검출과 관절 모델의 고정 크기 텐서 연산에 공통으로 사용하는 CUDA 그래프."""
import logging
from dataclasses import dataclass

import torch


@dataclass
class _Capture:
    graph: torch.cuda.CUDAGraph
    caller_stream: torch.cuda.Stream
    inputs: torch.Tensor
    outputs: tuple


class FixedBatchGraph:
    """고정된 평가 모드 모델을 한 스레드에서 순차 호출한다.

    출력 버퍼는 재실행마다 덮어쓴다. 같은 스트림에서 다음 호출 전에
    후처리를 마치고, 이후에도 필요한 결과는 따로 복사해야 한다.
    """

    def __init__(self, forward, allowed_batches, *, shape, label):
        sizes = tuple(allowed_batches)
        # 그래프마다 중간 텐서용 메모리 풀이 남는다. L4 실험 범위로 한정한다.
        if (len(sizes) > 6 or any(type(n) is not int or not 1 <= n <= 16 for n in sizes)
                or len(set(sizes)) != len(sizes)):
            raise ValueError(f"{label} 그래프 배치는 1~16의 서로 다른 정수 최대 6개여야 합니다.")
        self.forward = forward
        self._shape = shape
        self._label = label
        self.allowed_batches = tuple(sorted(sizes))
        self._graphs = {}
        self._failed = set()
        self.replays = dict.fromkeys(sizes, 0)

    @property
    def captured_batches(self):
        return tuple(sorted(self._graphs))

    @property
    def failed_batches(self):
        return tuple(sorted(self._failed))

    def _capture(self, inputs, caller):
        static = inputs.clone()
        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        side.wait_stream(caller)
        try:
            # 캡처 진입이나 종료가 실패해도 바깥 문맥이 호출 스트림을 복원한다.
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.forward(static)
                with torch.cuda.graph(graph, stream=side):
                    outputs = self.forward(static)
        finally:
            caller.wait_stream(side)
        return _Capture(graph, caller, static, outputs)

    def _run(self, inputs):
        if (not inputs.is_cuda or inputs.dtype != torch.float32 or inputs.shape[1:] != self._shape
                or not inputs.is_contiguous()):
            return self.forward(inputs)
        size = inputs.shape[0]
        if size not in self.allowed_batches or size in self._failed:
            return self.forward(inputs)
        with torch.cuda.device(inputs.device):
            caller = torch.cuda.current_stream()
            entry = self._graphs.get(size)
            if entry is None:
                try:
                    entry = self._capture(inputs, caller)
                except RuntimeError:
                    self._failed.add(size)
                    logging.warning("%s 그래프 캡처 실패, 배치 %d는 일반 추론으로 전환",
                                    self._label, size, exc_info=True)
                if entry is None:
                    return self.forward(inputs)
                self._graphs[size] = entry
            elif entry.inputs.device != inputs.device or entry.caller_stream != caller:
                return self.forward(inputs)
            else:
                entry.inputs.copy_(inputs)
            try:
                # 캡처 자체는 연산을 실행하지 않으므로 최초 입력도 반드시 재실행한다.
                entry.graph.replay()
            except RuntimeError:
                # 부분 실행된 출력은 폐기하고 서버의 기존 배치 오류 처리로 전달한다.
                del self._graphs[size]
                self._failed.add(size)
                raise
            self.replays[size] += 1
            return entry.outputs


class DetectorGraph(FixedBatchGraph):
    """검출기와 고정 길이 후보 계산을 캡처한다. CPU 전송 및 모호한 상자 판정은 재생 후 진행한다."""

    def __init__(self, forward, allowed_batches):
        super().__init__(forward, allowed_batches, shape=(3, 640, 640), label="검출")

    @torch.no_grad()
    def __call__(self, inputs):
        # 검출은 특징 추출만 FP16으로 전환하고 헤드는 FP32로 고정한다.
        if torch.is_autocast_enabled():
            return self.forward(inputs)
        return self._run(inputs)
