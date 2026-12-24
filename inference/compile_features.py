"""검출·관절의 특징 추출만 단일 그래프로 컴파일하고 실제 실행 횟수를 확인한다."""
import torch


def _inductor():
    # PyTorch 2.1의 등록된 백엔드를 그대로 호출한다. 전역 설정이나 캐시는 변경하지 않는다.
    from torch._dynamo.backends.registry import lookup_backend

    return lookup_backend("inductor")


class _Features:
    def __init__(self, name, extract, backend):
        self.name = name
        self.compiles = self.executions = self.calls = 0
        self.failed = False

        def compile_graph(graph, inputs):
            if not any(node.op.startswith("call_") for node in graph.graph.nodes):
                raise RuntimeError(f"{name} 특징 추출 그래프가 비어 있습니다.")
            executable = backend(graph, inputs)
            if (not callable(executable) or executable is graph
                    or getattr(executable, "__self__", None) is graph):
                raise RuntimeError(f"{name} 특징 추출 컴파일 결과가 유효하지 않습니다.")
            self.compiles += 1

            def run(*args, **kwargs):
                output = executable(*args, **kwargs)
                self.executions += 1
                return output

            return run

        # 기존 extract_feat의 내부 autocast 범위와 외부 호출자의 자료형 설정을 보존한다.
        self.compiled = torch.compile(extract, backend=compile_graph, fullgraph=True, dynamic=False)

    def __call__(self, *args, **kwargs):
        if self.failed:
            raise RuntimeError(f"{self.name} 특징 추출 컴파일 측정이 이미 무효입니다.")
        self.calls += 1
        try:
            output = self.compiled(*args, **kwargs)
            if not self.compiles or self.executions != self.calls:
                raise RuntimeError(f"{self.name} 특징 추출이 컴파일된 그래프를 한 번 실행하지 않았습니다.")
            return output
        except Exception:
            self.failed = True
            raise

    def stats(self):
        if self.failed or not self.compiles or not self.calls or self.calls != self.executions:
            raise RuntimeError(f"{self.name} 특징 추출 컴파일 실행을 확인하지 못했습니다.")
        return dict(compiles=self.compiles, executions=self.executions, calls=self.calls)


class _Measurement:
    def __init__(self, det, pose):
        self.det = det
        self.pose = pose

    def stats(self):
        """워밍업 이후에 호출한다. 양쪽 모두 실행된 경우에만 유효하다."""
        return dict(det=self.det.stats(), pose=self.pose.stats())


def install(det, pose):
    """직렬 추론 전용. FP16 준비 후에 설치하고, CUDA 그래프와는 함께 쓰지 않는다."""
    if det is pose or any(model.training or not callable(getattr(model, "extract_feat", None))
                          or isinstance(model.extract_feat, (_Features, torch.nn.Module))
                          for model in (det, pose)):
        raise ValueError("eval 상태의 서로 다른 두 모델에 한 번만 설치할 수 있습니다.")
    backend = _inductor()
    # 두 호출자 모두 준비한 뒤 교체한다. 전처리, 박스 선택, 좌표 복원은 기존 경로를 쓴다.
    helper = _Measurement(_Features("det", det.extract_feat, backend),
                          _Features("pose", pose.extract_feat, backend))
    det.extract_feat = helper.det
    pose.extract_feat = helper.pose
    return helper
