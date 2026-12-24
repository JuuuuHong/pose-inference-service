"""검출의 여섯 출력을 장치에 두고 FP32 요약만 읽는 ORT 실험 모듈.

onnx_best와 같은 호출 규약을 쓰되 TensorRT에는 원래 여섯 출력까지만 전달한다.
모호한 사진에서만 세 레벨 전체를 합쳐 기존 동점 복구기로 넘긴다.
"""
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from math import prod
from threading import Lock

import numpy as np
import onnx
import onnxruntime as ort
import torch

if __package__:
    from .onnx_best import SHAPES, raw_head, restore_images
    from .onnx_compact import compact_graph
    from .onnx_export import MODELS, OPSET
else:
    from onnx_best import SHAPES, raw_head, restore_images
    from onnx_compact import compact_graph
    from onnx_export import MODELS, OPSET


PIXELS, OUTPUTS = MODELS["det"]
SUMMARY_BYTES = 36
RAW_BYTES = sum(prod(shape) for shape in SHAPES) * 4


def from_compact(model):
    """축약 검출기의 후처리만 제거한다. 앞선 층의 가중치와 산술은 수정하지 않는다."""
    graph = model.graph
    tail = compact_graph(raw_head(), "det").graph
    if (not any(op.domain == "" and op.version == OPSET for op in model.opset_import)
            or list(graph.node[-len(tail.node):]) != list(tail.node)
            or list(graph.initializer[-len(tail.initializer):]) != list(tail.initializer)
            or list(graph.output) != list(tail.output)):
        raise ValueError("기준 축약 검출기의 후처리가 필요합니다.")
    del graph.node[-len(tail.node):]
    del graph.initializer[-len(tail.initializer):]
    del graph.output[:]
    graph.output.extend(tail.input)
    return model


def make_graph(source, target):
    model = from_compact(onnx.load(source))
    onnx.save(model, target)
    del model
    onnx.checker.check_model(str(target))


def summary(fields, storage=None):
    """고정 형태의 장치 연산만 사용한다. 크기 검증은 바인딩을 만들 때 한 번 수행한다."""
    # 전체 80개 클래스를 합치는 대신 사람 채널과 박스 거리만 이어 붙인다.
    people = torch.cat([field[:, 0].flatten(1) for field in fields[:3]], dim=1)
    scores, ids = people.topk(2, dim=1)
    cutoff = torch.minimum(scores[:, 0] - 1, scores[:, 1]).clamp(-1, 8)[:, None, None, None]
    counts = [(level >= cutoff).sum(dim=(1, 2, 3), dtype=torch.int32) for level in fields[:3]]
    count = counts[0] + counts[1] + counts[2]
    # 원본 출력 중 하나라도 비유한 값이면 기존 판정은 배치 전체에 예외를 낸다.
    # 여섯 출력을 연속된 한 버퍼에 바인딩했으므로 한 번의 축약으로 전부 검사한다.
    if storage is None:
        # 별개의 배열을 받는 독립 대조용 경로다.
        bounds = [v for field in fields for v in torch.aminmax(field)]
        valid = torch.isfinite(torch.stack(bounds)).all()
    else:
        low, high = torch.aminmax(storage)
        valid = (low > -torch.inf) & (high < torch.inf)
    count = torch.where(valid, count, -1)
    distances = torch.cat([field.flatten(2) for field in fields[3:]], dim=2)
    chosen = ids[:, None, :1].expand(-1, 4, -1)
    edges = distances.gather(2, chosen).squeeze(2)
    # 정수 부분은 최대 672,000이라 FP32로 정확히 표현한다. 한 번의 복사로 36바이트만 읽는다.
    return torch.cat((ids.float(), count[:, None].float(), scores, edges), dim=1)


def _one_image(fields, index):
    # 바인딩과 분리된 현재 사진 전용 배열이다. 다음 호출로 덮어쓰지 않는다.
    raw = fields[0].new_empty((84, sum(level.shape[-1] ** 2 for level in fields[:3])))
    torch.cat([v[index].flatten(1) for v in fields[:3]], dim=1, out=raw[:80])
    torch.cat([v[index].flatten(1) for v in fields[3:]], dim=1, out=raw[80:])
    return raw.cpu().numpy()


@dataclass
class _Slot:
    binding: object
    source: object
    storage: object
    fields: tuple
    graph: object = None
    packed: object = None

    def reduce(self):
        if self.graph is None:
            return summary(self.fields, self.storage)
        self.graph.replay()
        return self.packed


class BestBinding:
    """배치별 주소를 고정한다. ORT 실행이 끝난 뒤에만 장치의 요약 연산을 시작한다."""
    per_image = True
    summary_bytes = SUMMARY_BYTES
    raw_bytes = RAW_BYTES

    def __init__(self, session, maximum, device="cuda", *, cfg=None, per_image=True):
        if (type(maximum) is not int or not 1 <= maximum <= 32 or device not in ("cpu", "cuda")
                or per_image is not True):
            raise ValueError("사진 단위 복구와 최대 배치 1~32만 지원합니다.")
        if cfg is not None and (cfg["threshold"] != .3 or cfg["strides"] != [8, 16, 32]):
            raise ValueError("기준 검출기의 임계치와 격자를 확인하세요.")
        self.limits = {} if cfg is None else dict(max_per_img=cfg["max_per_img"], nms_pre=cfg["nms_pre"])
        source, = session.get_inputs()
        outputs = session.get_outputs()
        if (source.name != "pixels" or source.shape != ["batch", *PIXELS] or source.type != "tensor(uint8)"
                or tuple(o.name for o in outputs) != OUTPUTS
                or any(o.type != "tensor(float)" or o.shape != ["batch", *shape]
                       for o, shape in zip(outputs, SHAPES, strict=True))):
            raise ValueError("세 레벨의 점수와 거리를 모두 출력하는 FP32 검출기가 필요합니다.")
        if (session.get_providers()[0] == "CPUExecutionProvider") != (device == "cpu"):
            raise ValueError("실행 공급자와 출력 버퍼의 장치가 다릅니다.")
        self.session, self.maximum, self.device = session, maximum, device
        self.stream = None
        self.buffers, self.lock = {}, Lock()
        self.unsafe_buffer = None
        self.captured = False
        self.capture_failed = False
        self.reset_counters()

    def reset_counters(self):
        with self.lock:
            self.read_bytes = self.dense_reads = 0
            self.calls, self.replays = Counter(), Counter()

    def execution(self, batches):
        """실제 완료한 호출, 요약 바이트, 사진별 복원량을 요청한 측정 순서의 배치 분포와 대조한다."""
        counts = Counter(batches)
        total = sum(size * n for size, n in counts.items())
        with self.lock:
            if (not counts or self.calls != counts or self.unsafe_buffer is not None or self.capture_failed
                    or self.replays != (counts if self.captured else Counter())
                    or not 0 <= self.dense_reads <= total
                    or self.read_bytes != total * SUMMARY_BYTES + self.dense_reads * RAW_BYTES):
                raise RuntimeError("검출 요약의 실행 횟수 또는 읽은 원본 출력량이 측정 조건과 다릅니다.")
            return dict(summary_calls=dict(self.calls), summary_replays=dict(self.replays),
                        detector_bytes=self.read_bytes, dense_images=self.dense_reads)

    def _context(self):
        return torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()

    def bind_compute_stream(self, stream):
        """prepare에서 예열 전에 호출하면 ORT 검출기와 같은 전용 스트림에 요약을 올린다."""
        with self.lock:
            if (self.device != "cuda" or self.buffers or self.unsafe_buffer is not None
                    or stream.device != torch.device("cuda:0") or not stream.cuda_stream):
                raise ValueError("예열 전에 CUDA 장치 0의 전용 스트림을 지정하세요.")
            settings = self.session.get_provider_options()
            providers = [name for name in self.session.get_providers()
                         if name in ("CUDAExecutionProvider", "TensorrtExecutionProvider")]
            if not providers or any(str(settings.get(p, {}).get("user_compute_stream")) != str(stream.cuda_stream)
                                    for p in providers):
                raise ValueError("ORT 공급자별 검출 스트림과 지정한 스트림이 다릅니다.")
            self.stream = stream

    def _allocate(self, size):
        binding = self.session.io_binding()
        source = ort.OrtValue.ortvalue_from_shape_and_type([size, *PIXELS], np.uint8, self.device, 0)
        binding.bind_ortvalue_input("pixels", source)
        device = "cuda:0" if self.stream is not None else "cpu"
        lengths = [size * prod(shape) for shape in SHAPES]
        storage = torch.empty(sum(lengths), device=device, dtype=torch.float32)
        # 각 출력 크기가 256바이트의 배수라 장치 포인터의 정렬도 보존한다.
        fields = tuple(part.view(size, *shape) for part, shape in zip(storage.split(lengths), SHAPES, strict=True))
        if self.stream is not None:
            # 출력 텐서의 할당 스트림과 ORT의 실행 스트림은 다를 수 있다.
            self.stream.synchronize()
        for name, field in zip(OUTPUTS, fields, strict=True):
            binding.bind_output(name, self.device, 0, np.float32, list(field.shape), field.data_ptr())
        return _Slot(binding, source, storage, fields)

    def _discard(self, size):
        slot = self.buffers.pop(size)
        if self.stream is not None:
            try:
                torch.cuda.synchronize(device=0)
            except Exception as exc:
                self.unsafe_buffer = slot
                raise RuntimeError("실패한 추론에서 장치 버퍼의 사용 종료를 확인할 수 없습니다.") from exc

    @torch.inference_mode()
    def capture_warmed(self):
        """선택 사항이다. 서비스 시작 전 예열이 끝난 배치에 한해 요약만 CUDA 그래프로 기록한다."""
        with self.lock, self._context():
            if self.stream is None or not self.buffers or self.unsafe_buffer is not None or self.capture_failed:
                raise RuntimeError("정상적으로 예열된 CUDA 바인딩이 필요합니다.")
            for size, slot in list(self.buffers.items()):
                if slot.graph is not None:
                    continue
                try:
                    expected = summary(slot.fields, slot.storage).cpu().numpy()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=self.stream):
                        output = summary(slot.fields, slot.storage)
                    graph.replay()
                    if not np.array_equal(output.cpu().numpy(), expected):
                        raise RuntimeError("요약 CUDA 그래프의 예열 결과가 다릅니다.")
                    slot.graph, slot.packed = graph, output
                except Exception:
                    self.capture_failed = True
                    self._discard(size)
                    raise
            self.captured = True
            return tuple(sorted(self.buffers))

    @torch.inference_mode()
    def run(self, pixels, *, on_dense=None):
        if (pixels.dtype != np.uint8 or pixels.ndim != 4 or pixels.shape[1:] != PIXELS
                or not 1 <= len(pixels) <= self.maximum or on_dense is not None and not callable(on_dense)):
            raise ValueError("입력 배치 또는 원시 출력 수신 함수를 확인하세요.")
        size = len(pixels)
        with self.lock, self._context():
            if self.unsafe_buffer is not None:
                raise RuntimeError("동기화 실패 후에는 새 검출 바인딩이 필요합니다.")
            if self.capture_failed:
                raise RuntimeError("일부 배치의 캡처가 실패한 검출 바인딩은 사용할 수 없습니다.")
            if self.device == "cuda" and self.stream is None:
                raise RuntimeError("검출 요약에 사용할 전용 스트림을 먼저 등록하세요.")
            if self.captured and (size not in self.buffers or self.buffers[size].graph is None):
                raise RuntimeError("이 배치의 요약 그래프를 새로 예열하고 캡처해야 합니다.")
            if size not in self.buffers:
                self.buffers[size] = self._allocate(size)
            slot = self.buffers[size]

            def read(index):
                raw = _one_image(slot.fields, index)
                self.dense_reads += 1
                self.read_bytes += raw.nbytes
                if on_dense is not None:
                    on_dense(index, raw)
                return raw[None]

            try:
                slot.source.update_inplace(np.ascontiguousarray(pixels))
                slot.binding.synchronize_inputs()
                self.session.run_with_iobinding(slot.binding)
                slot.binding.synchronize_outputs()
                packed = slot.reduce()
                if (packed.device.type != self.device or packed.shape != (size, 9)
                        or packed.dtype != torch.float32):
                    raise RuntimeError("검출 요약 장치 또는 출력 형식이 다릅니다.")
                data = packed.cpu().numpy()
                self.read_bytes += data.nbytes
                if (data[:, 2] < 0).any():
                    raise ValueError("원본 검출 출력에 비유한 값이 있습니다.")
                rows = restore_images(data[:, :3].astype(np.int32), data[:, 3:], read, **self.limits)
                self.calls[size] += 1
                if slot.graph is not None:
                    self.replays[size] += 1
                return [rows]
            except Exception:
                self._discard(size)
                raise
