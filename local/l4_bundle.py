"""원격 L4 실험용 파일만 묶고, 같은 순서의 정답은 로컬에서 따로 읽는다."""
import hashlib
import inspect
import io
import json
import random
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from zipfile import ZipFile

import modal_pilot as pilot
from stage_files import copy_input


COUNT = 1000
SEED = 233
INFERENCE = ("batch_pixels.py", "compile_features.py", "detector_graph.py", "half_weights.py",
             "model.py", "person.py", "pipeline.py", "pose_graph.py", "server.py", "simcc.py")
RUNNER = ("gcp_setup.sh", "l4_http.py", "l4_plan.py", "l4_sweep.py")
BASE = INFERENCE + RUNNER + ("make_answers.py", "verify_bundle.py")
ONNX = ("gcp_ort_setup.sh", "l4_ort.py", "native_cpu.py", "onnx_cpu.py", "onnx_compact.py", "onnx_export.py", "onnx_fixed.py",
        "onnx_bench.py", "onnx_best.py", "tie_order.py", "results/onnx-compact/det.onnx", "results/onnx-compact/pose.onnx",
        "results/onnx-compact/manifest.json", "results/onnx-graphs/manifest.json",
        "results/native-graphs/config.json")
FOCUS = ("l4_focus.py", "precision_fallback.py", "confidence_rules.py", "direct_trt.py", "ort_fastpath.py")
REFINE = FOCUS + ("l4_refine.py", "fast_jpeg.py", "trt_precision.py", "trt_selective.py", "trt_pipeline.py")
FINISH = REFINE + ("l4_finish.py", "finish_runtime.py", "trt_stream.py")
MIXED = FINISH + ("trt_accuracy.py", "torch_math.py", "mixed_runtime.py", "l4_mixed.py")
KERNELS = MIXED + ("kernel_runtime.py", "l4_kernels.py")
FLOW = KERNELS + ("flow_runtime.py", "flow_stats.py", "l4_flow.py")
WARP = FLOW + ("warp_review.py", "gpu_pose.py", "gpu_pose_evidence.py", "gpu_pose_kernel.py",
               "warp_runtime.py", "l4_warp.py", "nvjpeg_decode.py", "gcp_nvjpeg.sh")
PEAKS = ("l4_focus.py", "precision_fallback.py", "confidence_rules.py", "peak_policy.py", "peak_graph.py",
         "peak_runtime.py", "l4_peaks.py")
ROUTED = tuple(dict.fromkeys(FLOW + PEAKS)) + ("request_rate.py", "peak_adaptive.py", "blend_engine.py",
                                                "routed_runtime.py", "l4_routed.py")
DUAL = ROUTED + ("dual_engine.py", "dual_runtime.py", "l4_dual.py")
TENSOR = DUAL + ("tensor_runtime.py", "l4_tensor.py")
BRANCHES = TENSOR + ("trt_branches.py", "branch_runtime.py", "l4_branches.py")
SURGE = BRANCHES + ("surge_runtime.py", "l4_surge.py")
RESERVE = SURGE + ("reserve_runtime.py", "l4_reserve.py")
TACTICS = TENSOR + ("tactic_runtime.py", "l4_tactics.py")
CONTINUOUS = ("sustained_http.py", "l4_continuous.py", "l4_endurance.py")
ENDURANCE_V1 = TENSOR + CONTINUOUS
ENDURANCE_V2 = SURGE + CONTINUOUS
ENDURANCE = RESERVE + CONTINUOUS
ENDURANCE_V2_SHA = "dbd3d241de2262f1e0a8050519505dc0a5ece395b3bbd369b911cf6452537ae1"
ENDURANCE_V1_SHA = "5dcb1434fe8f36edae77bccf11259be324ed8c847a02c7bbeb3414b7713b6357"
SUBSETS = ("dynamic", "fixed", "ranked", "focus", "refine", "finish", "mixed", "kernels", "peaks", "flow",
           "routed", "dual", "tensor", "branches", "surge", "reserve", "tactics", "warp", "endurance")
REFERENCE_PY = "5a97235d89ebb6a2dfd76ea0e35257cd48c1751607d2899c6f74a8cdfa81d7ec"


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(folder: Path):
    """원격에서도 표준 라이브러리만으로 파일 목록과 각 파일의 내용을 검증한다."""
    index = folder / "manifest.json"
    if folder.is_symlink() or index.is_symlink() or not index.is_file():
        raise ValueError("측정 파일 목록을 확인하세요.")
    manifest = json.loads(index.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or set(manifest) - {"suite"} != {"count", "seed", "onnx", "files"}
            or ("suite" in manifest and (manifest["suite"] not in SUBSETS
                                         or manifest["onnx"] is not (manifest["suite"] != "peaks")))
            or manifest["count"] != COUNT or manifest["seed"] != SEED
            or type(manifest["onnx"]) is not bool or not isinstance(manifest["files"], dict)):
        raise ValueError("측정 패키지 설정이 다릅니다.")
    names = set(BASE + (ONNX if manifest["onnx"] else ()))
    if manifest.get("suite") == "focus":
        names.update(FOCUS)
    if manifest.get("suite") == "refine":
        names.update(REFINE)
    if manifest.get("suite") == "finish":
        names.update(FINISH)
    if manifest.get("suite") == "mixed":
        names.update(MIXED)
    if manifest.get("suite") == "kernels":
        names.update(KERNELS)
    if manifest.get("suite") == "peaks":
        names.update(PEAKS)
    if manifest.get("suite") == "flow":
        names.update(FLOW)
    if manifest.get("suite") == "warp":
        names.update(WARP)
    if manifest.get("suite") == "routed":
        names.update(ROUTED)
    if manifest.get("suite") == "dual":
        names.update(DUAL)
    if manifest.get("suite") == "tensor":
        names.update(TENSOR)
    if manifest.get("suite") == "branches":
        names.update(BRANCHES)
    if manifest.get("suite") == "surge":
        names.update(SURGE)
    if manifest.get("suite") == "reserve":
        names.update(RESERVE)
    if manifest.get("suite") == "tactics":
        names.update(TACTICS)
    if manifest.get("suite") == "endurance":
        # 최초 연속 실행은 두 전환 모듈이 없었다. 신규 묶음의 일부 누락과 구별한다.
        version = manifest["files"].get("l4_endurance.py")
        if version == ENDURANCE_V1_SHA and "l4_surge.py" not in manifest["files"]:
            names.update(ENDURANCE_V1)
        elif version == ENDURANCE_V2_SHA and "l4_reserve.py" not in manifest["files"]:
            names.update(ENDURANCE_V2)
        else:
            names.update(ENDURANCE)
    names.update(f"sample/{i:04d}.jpg" for i in range(COUNT))
    if names != set(manifest["files"]):
        raise ValueError("측정 파일 목록이 허용된 구성과 다릅니다.")
    directories = {parent.as_posix() for name in names for parent in Path(name).parents}
    for directory in sorted(directories):
        location = folder / directory
        if location.is_symlink() or not location.is_dir():
            raise ValueError(f"디렉터리 누락 또는 연결 파일 {directory}")
        for item in location.iterdir():
            name = item.relative_to(folder).as_posix()
            if item.is_symlink():
                raise ValueError(f"연결 파일은 허용하지 않습니다. {name}")
            if item.is_dir() and (name in directories or name == "out"):
                continue
            if not item.is_file() or (name not in names and name != "manifest.json"):
                raise ValueError(f"예상 외 파일 {name}")
    for name, expected in manifest["files"].items():
        path = folder / name
        if not path.is_file() or _digest(path) != expected:
            raise ValueError(f"누락 또는 해시 불일치 {name}")
    if manifest["files"]["make_answers.py"] != REFERENCE_PY:
        raise ValueError("기준 코드가 다릅니다.")
    if manifest["onnx"]:
        files = manifest["files"]
        source = json.loads((folder / "results/onnx-graphs/manifest.json").read_text())
        packed = json.loads((folder / "results/onnx-compact/manifest.json").read_text())
        if source["config_sha256"] != files["results/native-graphs/config.json"]:
            raise ValueError("원본 ONNX 설정 해시가 다릅니다.")
        for model in ("det", "pose"):
            if (source[model]["sha256"] != packed[model]["source_sha256"]
                    or packed[model]["sha256"] != files[f"results/onnx-compact/{model}.onnx"]):
                raise ValueError(f"축약 ONNX 해시가 다릅니다. {model}")
    return manifest


def _verifier():
    # 로컬 정답 로더와 빌드 의존성은 제외하고 동일한 검증 함수만 원격에 넣는다.
    constants = dict(COUNT=COUNT, SEED=SEED, BASE=BASE, ONNX=ONNX,
                     FOCUS=FOCUS, REFINE=REFINE, FINISH=FINISH, MIXED=MIXED,
                     KERNELS=KERNELS, PEAKS=PEAKS, FLOW=FLOW, WARP=WARP, ROUTED=ROUTED, DUAL=DUAL,
                     ENDURANCE=ENDURANCE, TENSOR=TENSOR, BRANCHES=BRANCHES, SURGE=SURGE, SUBSETS=SUBSETS,
                     RESERVE=RESERVE, TACTICS=TACTICS,
                     ENDURANCE_V1=ENDURANCE_V1, ENDURANCE_V1_SHA=ENDURANCE_V1_SHA,
                     ENDURANCE_V2=ENDURANCE_V2, ENDURANCE_V2_SHA=ENDURANCE_V2_SHA,
                     REFERENCE_PY=REFERENCE_PY)
    return ("import hashlib\nimport json\nfrom pathlib import Path\n\n"
            + "".join(f"{name} = {value!r}\n" for name, value in constants.items())
            + "\n" + inspect.getsource(_digest) + "\n" + inspect.getsource(verify)
            + '\nif __name__ == "__main__":\n    verify(Path(__file__).resolve().parent)\n')


def _items():
    # 검증 성공 문구가 호출자의 JSON 출력을 섞지 않도록 한다.
    with redirect_stdout(io.StringIO()):
        pilot.verify()
    items, tolerance = pilot.loadtool.load_answers(pilot.HERE / "data/practice_answers_v1.jsonl",
                                                   pilot.HERE / "data/coco_practice_v1/images")
    if len(items) != COUNT:
        raise ValueError("연습 사진과 정답 수가 맞지 않습니다.")
    random.Random(SEED).shuffle(items)
    return items, tolerance


def answers():
    items, tolerance = _items()
    return [expected for _, expected in items], tolerance


def build(folder: Path, *, onnx=False, suite="full"):
    """누락·변경 검사를 마친 패키지만 비어 있는 또는 새 디렉터리에 공개한다."""
    if suite != "full" and (suite not in SUBSETS or onnx is not (suite != "peaks")):
        raise ValueError("선택 측정과 모델 패키지 유형이 다릅니다.")
    if folder.is_symlink() or (folder.exists() and (not folder.is_dir() or any(folder.iterdir()))):
        raise ValueError("새 경로 또는 비어 있는 디렉터리를 지정하세요.")
    sources = {name: pilot.ROOT / "inference" / name for name in INFERENCE}
    sources.update({name: pilot.HERE / name for name in RUNNER + (ONNX if onnx else ())})
    if suite == "focus":
        sources.update({name: pilot.HERE / name for name in FOCUS})
    if suite == "refine":
        sources.update({name: pilot.HERE / name for name in REFINE})
    if suite == "finish":
        sources.update({name: pilot.HERE / name for name in FINISH})
    if suite == "mixed":
        sources.update({name: pilot.HERE / name for name in MIXED})
    if suite == "kernels":
        sources.update({name: pilot.HERE / name for name in KERNELS})
    if suite == "peaks":
        sources.update({name: pilot.HERE / name for name in PEAKS})
    if suite == "flow":
        sources.update({name: pilot.HERE / name for name in FLOW})
    if suite == "warp":
        sources.update({name: pilot.HERE / name for name in WARP})
    if suite == "routed":
        sources.update({name: pilot.HERE / name for name in ROUTED})
    if suite == "dual":
        sources.update({name: pilot.HERE / name for name in DUAL})
    if suite == "tensor":
        sources.update({name: pilot.HERE / name for name in TENSOR})
    if suite == "branches":
        sources.update({name: pilot.HERE / name for name in BRANCHES})
    if suite == "surge":
        sources.update({name: pilot.HERE / name for name in SURGE})
    if suite == "reserve":
        sources.update({name: pilot.HERE / name for name in RESERVE})
    if suite == "tactics":
        sources.update({name: pilot.HERE / name for name in TACTICS})
    if suite == "endurance":
        sources.update({name: pilot.HERE / name for name in ENDURANCE})
    for name, path in sources.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"패키지 원본 누락 또는 연결 파일 {name}")
    archive = pilot.ROOT / "docs/assets/reference_v1.zip"
    if _digest(archive) != pilot.REFERENCE_SHA:
        raise ValueError("기준 코드 압축 파일이 다릅니다.")
    with ZipFile(archive) as z:
        reference = z.read("reference_v1/make_answers.py")
    if hashlib.sha256(reference).hexdigest() != REFERENCE_PY:
        raise ValueError("기준 코드 해시가 다릅니다.")
    items, _ = _items()
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        target = Path(temp) / "pilot"
        target.mkdir(mode=0o700)
        for name, path in sources.items():
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            copy_input(path, dest)
        (target / "make_answers.py").write_bytes(reference)
        (target / "verify_bundle.py").write_text(_verifier(), encoding="utf-8")
        (target / "sample").mkdir()
        for i, (path, _) in enumerate(items):
            blob = pilot.loadtool.with_random_comment(path.read_bytes())
            if not blob.startswith(b"\xff\xd8\xff\xfe\x00\x12"):
                raise ValueError(f"JPEG 주석 형식 오류 {i}")
            (target / "sample" / f"{i:04d}.jpg").write_bytes(blob)
        files = {p.relative_to(target).as_posix(): _digest(p) for p in target.rglob("*") if p.is_file()}
        manifest = dict(count=COUNT, seed=SEED, onnx=onnx, files=files)
        if suite != "full":
            manifest["suite"] = suite
        (target / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        verify(target)
        target.rename(folder)
    return manifest
