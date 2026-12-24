"""네이티브 전처리와 좌표 복원을 공유하는 ONNX Runtime 어댑터."""
import json
import re
import tempfile
from pathlib import Path
from threading import Lock
from typing import NamedTuple

import cv2
import numpy as np
import onnxruntime as ort
import torch

if __package__:
    from .native_cpu import NativeCPU, person_box, restore_pose
    from .onnx_compact import COMPACT, OUTPUTS
    from .onnx_export import MODELS, SOURCE, TARGET, digest
else:
    from native_cpu import NativeCPU, person_box, restore_pose
    from onnx_compact import COMPACT, OUTPUTS
    from onnx_export import MODELS, SOURCE, TARGET, digest


def verify_manifest(compact=False, *, packaged=False):
    if type(packaged) is not bool or (packaged and compact is not True):
        raise ValueError("패키지 검증은 축약 그래프를 명시했을 때만 가능합니다.")
    manifest = json.loads((TARGET / "manifest.json").read_text())
    if manifest["config_sha256"] != digest(SOURCE / "config.json"):
        raise ValueError("현재 설정으로 ONNX를 다시 변환하세요.")
    for name in MODELS:
        if packaged:
            # 패키지에는 원본 가중치가 없다. 원본 변환 기록과 아래 축약 기록의 연결을 검사한다.
            if not re.fullmatch(r"[0-9a-f]{64}", str(manifest[name]["sha256"])):
                raise ValueError(f"{name} 원본 그래프의 해시를 확인하세요.")
        elif (manifest[name]["source_sha256"] != digest(SOURCE / f"{name}.pt")
                or manifest[name]["sha256"] != digest(TARGET / f"{name}.onnx")):
            raise ValueError(f"{name} 그래프가 변환 기록과 다릅니다.")
    if compact:
        packed = json.loads((COMPACT / "manifest.json").read_text())
        for name in MODELS:
            if (packed[name]["source_sha256"] != manifest[name]["sha256"]
                    or packed[name]["sha256"] != digest(COMPACT / f"{name}.onnx")):
                raise ValueError(f"{name} 축약 그래프를 다시 생성하세요.")


class _CompactBinding:
    """단일 세션의 GPU 입력과 고정 크기 출력 메모리를 배치 크기별로 재사용한다."""
    def __init__(self, session, name, maximum):
        self.session = session
        self.name = name
        self.maximum = maximum
        self.slots = {}
        self.lock = Lock()

    def _allocate(self, size):
        shape = [size, *MODELS[self.name][0]]
        pixels = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.uint8, "cuda", 0)
        binding = self.session.io_binding()
        binding.bind_ortvalue_input("pixels", pixels)
        indices = None
        if self.name == "pose":
            indices = ort.OrtValue.ortvalue_from_shape_and_type([size, 133, 3], np.float32, "cuda", 0)
            binding.bind_ortvalue_output(OUTPUTS[self.name][0], indices)
        # 세션과 함께 해제될 때까지 바인딩에서 참조하는 메모리의 소유권을 유지한다.
        return binding, pixels, indices

    def run(self, pixels):
        if (pixels.dtype != np.uint8 or pixels.ndim != 4 or pixels.shape[1:] != MODELS[self.name][0]
                or not 1 <= pixels.shape[0] <= self.maximum):
            raise ValueError(f"{self.name}의 배치 크기 또는 입력 형식이 다릅니다.")
        size = pixels.shape[0]
        # 복사가 끝나기 전에 다음 실행이 같은 버퍼를 갱신하지 않도록 한다.
        with self.lock:
            if size not in self.slots:
                self.slots[size] = self._allocate(size)
            binding, source, indices = self.slots[size]
            try:
                source.update_inplace(np.ascontiguousarray(pixels))
                if indices is None:
                    # 검출 후보는 같은 배치에서도 매번 개수가 다르며 0개일 수도 있다.
                    binding.bind_output(OUTPUTS[self.name][0], "cuda", 0)
                binding.synchronize_inputs()
                self.session.run_with_iobinding(binding)
                binding.synchronize_outputs()
                return binding.copy_outputs_to_cpu()
            except Exception:
                # 오류가 난 바인딩에는 이전 실행의 출력이나 상태가 남아 있을 수 있다.
                del self.slots[size]
                raise
            finally:
                if indices is None:
                    binding.clear_binding_outputs()


class RankedOutput(NamedTuple):
    cells: torch.Tensor
    raw: dict


class OnnxModel(NativeCPU):
    """모델 연산만 ONNX Runtime에 맡기고 후처리는 TorchScript 경로와 동일하게 유지한다."""
    bindings = None
    fixed_batch = None
    fixed_detector = None
    ranked = False
    levels = False

    def __init__(self, threads, session_factory, *, compact=False, packaged=False, fixed_batch=None,
                 ranked_batch=None, levels_batch=None):
        if threads < 1:
            raise ValueError("스레드 수는 양수여야 합니다.")
        if levels_batch is not None:
            if ranked_batch is not None:
                raise ValueError("그래프 내 요약과 레벨별 출력은 동시에 지정할 수 없습니다.")
            self.levels = True
            ranked_batch = levels_batch
        if ranked_batch is not None:
            if (fixed_batch is not None or not compact or type(ranked_batch) is not int
                    or not 1 <= ranked_batch <= 32):
                raise ValueError("최고점 요약은 고정 패딩 없이 축약 모델과 최대 배치 1~32에서 지원합니다.")
            if self.levels:
                # 선택적 실험 모듈이 없는 기존 배포 이미지도 그대로 실행할 수 있어야 한다.
                if __package__:
                    from . import ort_fastpath
                else:
                    import ort_fastpath
                self._fixed = ort_fastpath
            else:
                if __package__:
                    from . import onnx_best
                else:
                    import onnx_best
                self._fixed = onnx_best
            self.ranked = True
        if fixed_batch is not None:
            if not compact or type(fixed_batch) is not int or not 1 <= fixed_batch <= 32:
                raise ValueError("고정 배치는 축약 모델과 배치 1~32에서 지원합니다.")
            if __package__:
                from . import onnx_fixed
            else:
                import onnx_fixed
            self.fixed_batch = fixed_batch
            self._fixed = onnx_fixed
        verify_manifest(compact, packaged=packaged)
        self.compact = compact
        root = COMPACT if compact else TARGET
        self.cfg = json.loads((SOURCE / "config.json").read_text())
        if self.ranked and (self.cfg["iou"], self.cfg["nms_pre"], self.cfg["max_per_img"]) != (.65, 30000, 300):
            raise ValueError("최고점 후보 복구용 NMS 설정과 다릅니다.")
        self.folded = self.cfg["folded"]
        if compact and (self.cfg["threshold"] != .3 or self.cfg["strides"] != [8, 16, 32]
                        or self.cfg["input_size"] != [288, 384, 288]):
            raise ValueError("축약 그래프와 기준 설정이 다릅니다.")
        cv2.setNumThreads(1)
        self.sessions = {}
        for name, (shape, outputs) in MODELS.items():
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            path = root / f"{name}.onnx"
            expected = OUTPUTS[name] if compact else outputs
            if (fixed_batch or ranked_batch) and name == "det":
                with tempfile.TemporaryDirectory() as tmp:
                    target = Path(tmp) / path.name
                    self._fixed.make_graph(path, target)
                    self.fixed_sha256 = digest(target)
                    session = session_factory(name, str(target), options)
                expected = self._fixed.OUTPUTS
                device = "cpu" if session.get_providers()[0] == "CPUExecutionProvider" else "cuda"
                if ranked_batch is not None:
                    # 사진당 36바이트만 읽되, 불명확한 사진만 같은 실행의 원시 출력으로 복원한다.
                    self.fixed_detector = self._fixed.BestBinding(session, ranked_batch, device,
                                                                  cfg=self.cfg, per_image=True)
                else:
                    self.fixed_detector = self._fixed.FixedBinding(session, fixed_batch, device)
            else:
                session = session_factory(name, str(path), options)
            entry, = session.get_inputs()
            if (entry.name != "pixels" or entry.shape != ["batch", *shape]
                    or entry.type != "tensor(uint8)"
                    or tuple(v.name for v in session.get_outputs()) != expected):
                raise ValueError(f"{name}의 입력 크기 또는 출력 순서가 다릅니다.")
            self.sessions[name] = session
        self.output_bytes = dict.fromkeys(MODELS, 0)

    def enable_cuda_io(self, maximum):
        if not self.compact or type(maximum) is not int or not 1 <= maximum <= 32:
            raise ValueError("GPU 입출력 바인딩은 축약 모델과 1~32 배치에서 지원합니다.")
        if self.fixed_batch and self.fixed_batch != maximum:
            raise ValueError("고정 실행 크기와 GPU 버퍼 크기가 다릅니다.")
        if self.fixed_detector is not None and getattr(self.fixed_detector, "maximum", maximum) != maximum:
            raise ValueError("검출 요약과 GPU 버퍼 크기가 다릅니다.")
        self.bindings = {name: _CompactBinding(session, name, maximum)
                         for name, session in self.sessions.items() if name != "det" or self.fixed_detector is None}

    def _run(self, name, pixels, *, on_dense=None):
        data = pixels.numpy()
        if self.fixed_batch:
            data = self._fixed.pad_batch(data, self.fixed_batch)
        if name == "det" and self.fixed_detector is not None:
            outputs = (self.fixed_detector.run(data, on_dense=on_dense) if on_dense is not None
                       else self.fixed_detector.run(data))
        elif self.bindings is None:
            outputs = self.sessions[name].run(None, {"pixels": data})
        else:
            outputs = self.bindings[name].run(data)
        if self.compact:
            value, = outputs
            valid_shape = (value.ndim == 2 and value.shape[1] == 86 if name == "det"
                           else value.shape == (data.shape[0], 133, 3))
            if not valid_shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"{name}의 축약 출력이 올바르지 않습니다.")
            if len(data) > len(pixels):
                outputs = (value[value[:, 0] < len(pixels)] if name == "det" else value[:len(pixels)],)
        elif any(v.shape[0] != pixels.shape[0] or v.dtype != np.float32 for v in outputs):
            raise ValueError(f"{name}의 배치 크기나 결과 자료형이 다릅니다.")
        self.output_bytes[name] += sum(v.nbytes for v in outputs)
        return tuple(torch.from_numpy(v) for v in outputs)

    def det(self, pixels):
        if self.ranked:
            raw = {}
            cells, = self._run("det", pixels, on_dense=raw.__setitem__)
            return RankedOutput(cells, raw)
        values = self._run("det", pixels)
        if self.compact:
            return values[0]
        return values[:3], values[3:]

    def pose(self, pixels):
        return self._run("pose", pixels)

    def boxes(self, outputs, images, inverse, *, grid=(640, 640)):
        if len(grid) != 2 or any(d < 32 or d > 640 or d % 32 for d in grid):
            raise ValueError("격자의 높이와 너비는 32의 배수여야 합니다.")
        if not self.compact:
            if grid != (640, 640):
                raise ValueError("가변 해상도 실험은 축약 그래프에만 적용합니다.")
            return super().boxes(outputs, images, inverse)
        raw = {}
        if isinstance(outputs, RankedOutput):
            outputs, raw = outputs
            if (not self.ranked or grid != (640, 640)
                    or any(type(i) is not int or not 0 <= i < len(images) for i in raw)):
                raise ValueError("복구 대상과 검출 입력의 범위가 다릅니다.")
        # 인덱스는 사진 안의 원래 격자 순서다.
        rows = outputs.numpy()
        locations = rows[:, :2].astype(np.int64)
        strides = self.cfg["strides"]
        ends = np.cumsum([(grid[0] // s) * (grid[1] // s) for s in strides])
        if (np.any(locations != rows[:, :2]) or np.any(locations < 0)
                or np.any(locations >= [len(images), ends[-1]])):
            raise ValueError("검출 후보의 사진 또는 격자 위치가 잘못됐습니다.")
        if np.any(np.diff(locations[:, 0] * ends[-1] + locations[:, 1]) <= 0):
            raise ValueError("검출 후보의 순서 또는 중복을 확인하세요.")
        scores = outputs[:, 2:82].sigmoid().numpy()
        result = []
        for i, (image, inv) in enumerate(zip(images, inverse, strict=True)):
            if i in raw:
                # 같은 사진의 검출 원시 출력으로 낮은 배경 후보까지 포함한 정렬을 복원한다.
                if __package__:
                    from . import tie_order
                else:
                    import tie_order
                factors = (1/float(inv[0]), 1/float(inv[1]))
                result.append(tie_order.person_box(*tie_order.unpack_dense(raw[i]), image.shape, factors))
                continue
            selected = locations[:, 0] == i
            cells = locations[selected, 1]
            cuts = np.searchsorted(cells, ends[:-1])
            ids = [level - start for level, start in zip(np.split(cells, cuts), [0, *ends[:-1]], strict=True)]
            result.append(person_box(np.split(scores[selected], cuts), np.split(rows[selected, 82:], cuts),
                                     strides, inv, image.shape, self.cfg, cell_ids=ids, grid=grid))
        return result

    def coordinates(self, axes, centers, scales, images):
        if not self.compact:
            return super().coordinates(axes, centers, scales, images)
        indices, = axes
        return [restore_pose(a, center, scale, image.shape, self.cfg)
                for a, center, scale, image in zip(indices.numpy(), centers, scales, images, strict=True)]


class OnnxCPU(OnnxModel):
    def __init__(self, threads=2, *, compact=False, packaged=False, fixed_batch=None, ranked_batch=None,
                 levels_batch=None):
        def cpu_session(name, path, options):
            return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

        super().__init__(threads, cpu_session, compact=compact, packaged=packaged, fixed_batch=fixed_batch,
                         ranked_batch=ranked_batch, levels_batch=levels_batch)
