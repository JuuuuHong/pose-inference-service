"""우리가 같은 이미지에서 만든 TensorRT 계획만 확인하고 평시·혼잡 경로를 예열한다."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import baked_plans as plans
from baked_plans import canonical, require


APP = Path(__file__).absolute().parent
EXPORT = Path("/export")
SIZES = (1, 2, 3, 4)
MODELS = ("det", "pose")
MODES = ("normal", "busy")


def _files():
    files = sorted(APP.glob("*.py"))
    for key in ("native-graphs/config.json", "onnx-graphs/manifest.json", "onnx-compact/manifest.json",
                "onnx-compact/det.onnx", "onnx-compact/pose.onnx"):
        files.append(APP / "results" / key)
    return {p.relative_to(APP).as_posix(): plans.sha_file(p) for p in files}


def _machine(torch, *, strict=True):
    # 같은 L4에서도 드라이버나 장치 환경이 다르면 별도 빌드와 검증이 필요하다.
    try:
        line = subprocess.check_output(["/usr/bin/nvidia-smi", "--query-gpu=name,driver_version",
                                        "--format=csv,noheader"], text=True, timeout=12).strip()
    except (OSError, subprocess.SubprocessError):
        if strict:
            raise
        # 서비스 기동은 이 명령이 없어도 된다. 엔진 호환은 GPU 종류와 SM 수로 판단하고(_portable) 드라이버 세부
        # 버전은 경고에만 쓴다. 명령 하나가 실패했다고 약 5분짜리 새 빌드로 넘어가지 않도록 장치 정보로 대신한다.
        gpu = torch.cuda.get_device_properties(0)
        logging.warning("nvidia-smi를 실행하지 못해 GPU 이름을 장치 정보에서 읽습니다. %s", gpu.name, exc_info=True)
        return dict(driver=f"{gpu.name}, 0.0", sm=gpu.multi_processor_count, memory=gpu.total_memory)
    require(re.fullmatch(r"NVIDIA L4, [0-9]+\.[0-9]+(?:\.[0-9]+)?", line), "L4 한 대와 드라이버 정보가 필요합니다.")
    gpu = torch.cuda.get_device_properties(0)
    if line.rsplit(", ", 1)[0] != gpu.name:
        # 위 대체 경로는 두 이름이 같다는 가정에 기댄다. 다르면 L4 실행 기록에 남겨 알 수 있게 한다.
        logging.warning("nvidia-smi와 장치 정보의 GPU 이름이 다릅니다. %s, %s", line, gpu.name)
    return dict(driver=line, sm=gpu.multi_processor_count, memory=gpu.total_memory)


def _stage_spec(direct, runtime, config, stage, graph):
    options = direct.Options(maximum=config["maximum"], optimum=config["optimum"],
                             precision=config.get(stage + "_precision", "fp16"),
                             optimization_level=config["optimization_level"])
    scope = config[stage + "_scope"]
    sha = None
    if scope is not None:
        module = direct._selective(scope)
        require(options.precision == "fp16" and scope in module.SCOPES[stage], "지원하지 않는 정밀도 정책입니다.")
        sha = (module.policy_sha256(scope) if hasattr(module, "policy_sha256")
               else plans.sha_file(Path(module.__file__)))
    key = direct._key(stage, graph, options, runtime, scope=scope, policy_sha256=sha)
    return dict(key=key, options=asdict(options), profile=options.profile(stage), scope=scope,
                policy_sha256=sha, graph_sha256=graph, outputs=list(direct.MODELS[stage][1]))


def _identity(dual, direct, name, suffix, config, policy, runtime, machine):
    import trt_selective
    require(tuple(dual.MODES) == MODES and config["maximum"] == 4 and config["group"] == "trt-dual",
            "배치 4의 두 경로가 필요합니다.")
    files = _files()
    expected = dict(tensorrt="10.4.0", cuda="12.4", torch="2.5.1+cu124", onnx="1.17.0",
                    adapter_sha256=files["direct_trt.py"], gpu="NVIDIA L4", capability=[8, 9],
                    architecture="x86_64", tf32_override="0")
    require(canonical(runtime) == canonical(expected), "L4의 TensorRT·CUDA 환경과 실행 코드를 확인하세요.")
    for stage, sha in trt_selective.SOURCE.items():
        require(files[f"results/onnx-compact/{stage}.onnx"] == sha, "검증한 모델 계수가 아닙니다.")
    stages = {}
    for mode in MODES:
        cfg = config[mode]
        require(cfg["capture"] is True and cfg["pinned"] is True and cfg["rule"] == "off"
                and not cfg.get("peak_features") and cfg["maximum"] == 4, "지원하지 않는 실행 경로입니다.")
        for stage in MODELS:
            stages[f"{mode}-{stage}"] = _stage_spec(direct, runtime, cfg, stage, trt_selective.SOURCE[stage])
    require(len({x["key"] for x in stages.values()}) == 4, "독립된 엔진 4개가 필요합니다.")
    return dict(profile=name, policy=suffix, config=config, settings=policy, files=files,
                runtime=runtime, machine=machine, stages=stages)


def _checked_engines(placement, spec, *, loaded):
    """직접 실행기의 엔진 계약·계층 검사에 더해 준비 경로와 선택적 FP32 기록을 대조한다."""
    require(set(placement) == set(MODES), "평시와 혼잡 경로의 기록이 모두 필요합니다.")
    engines = {}
    pixels = {"det": 640 * 640 * 3, "pose": 384 * 288 * 3}
    feed = dict(maximum=4, pinned=True, detector_bytes=4*pixels["det"], pose_bytes=4*pixels["pose"],
                scratch_bytes=pixels["pose"])
    for mode in MODES:
        entry = placement[mode]
        require(set(entry["fast"]) == set(MODELS) and canonical(entry["input"]) == canonical(feed)
                and entry["reference"] is None
                and entry["reference_reused"] is False, "독립된 검출 및 관절 엔진 준비 기록이 다릅니다.")
        for stage in MODELS:
            slot = f"{mode}-{stage}"
            expected, actual = spec["stages"][slot], entry["fast"][stage]
            fields = dict(cache_key=expected["key"], graph_sha256=expected["graph_sha256"],
                          runtime=spec["runtime"], options=expected["options"], profile=expected["profile"],
                          output_names=expected["outputs"], device="cuda:0", dedicated_stream=True, tf32=False,
                          int8=False, input_dtype="uint8", output_dtype="float32", captured_batches=list(SIZES),
                          inspected_batch=expected["options"]["optimum"], context_count=5,
                          summary_bytes=36 if stage == "det" else 133 * 3 * 4,
                          raw_bytes_per_image=2_822_400 if stage == "det" else 133 * (576 + 768 + 576) * 4,
                          cache_hit=loaded, engine_reused=False)
            # 원격 일회 측정에서 원인을 바로 알 수 있도록 어긋난 항목 이름을 함께 남긴다.
            differs = sorted(k for k in fields if canonical(actual[k]) != canonical(fields[k]))
            require(not ({"confidence", "confidence_values", "peak_bins"} & actual.keys()) and not differs,
                    "계획·엔진 원본·정밀도 또는 배치가 다릅니다. " + slot + " " + ",".join(differs))
            counts = dict.fromkeys(SIZES, 1)
            warm = actual["warmup"]
            dense = warm["dense_images"]
            require(type(dense) is int and 0 <= dense <= (sum(SIZES) if stage == "det" else 0),
                    "동점 복구를 위해 다시 읽은 출력 수가 다릅니다.")
            traffic = dict(batches=counts, graph_replays=counts, images=sum(SIZES),
                           input_bytes=sum(SIZES)*pixels[stage], dense_images=dense,
                           read_bytes=sum(SIZES)*fields["summary_bytes"] + dense*fields["raw_bytes_per_image"])
            require(canonical(warm) == canonical(traffic),
                    "CUDA 그래프 1~4장 예열 기록이 다릅니다. " + slot + " " + canonical(warm).decode())
            io = actual["formats"]
            kind = expected["options"]["precision"]
            require(kind in ("fp16", "fp32") and type(io[kind + "_conv_io"]) is int
                    and io[kind + "_conv_io"] > 0 and (kind != "fp32" or io["fp16_conv_io"] == 0),
                    "합성곱 정밀도 기록이 다릅니다.")
            if expected["scope"] is None:
                require("selective" not in actual, "단일 정밀도 엔진에 혼합 제약이 있습니다.")
            else:
                selection = actual["selective"]
                entry_check = dict(scope=expected["scope"], model=stage, source_sha256=expected["graph_sha256"],
                                   optimization_level=expected["options"]["optimization_level"],
                                   fp16=True, tf32=False, precision_constraints="obey")
                require(canonical({k: selection["receipt"][k] for k in entry_check}) == canonical(entry_check)
                        and selection["strict"] is False and not selection["inspection"]["conflicting_io"]
                        and selection["policy_sha256"] == expected["policy_sha256"],
                        "선택한 FP32 연산 기록이 다릅니다.")
            engines[slot] = dict(key=actual["cache_key"], sha256=actual["engine_sha256"],
                                 bytes=actual["engine_bytes"])
    plans._filenames(engines)
    return engines


def _portable(identity):
    """엔진 호환과 무관한 드라이버 세부 버전·메모리 표기를 뺀 비교 기준을 만든다.

    TensorRT 계획은 GPU 모델과 TensorRT 버전에 묶인다. 같은 L4라도 클라우드마다 드라이버 세부 버전이
    달라서, 그 차이까지 요구하면 빌드한 곳이 아닌 환경에서는 항상 기동을 거부한다. 모델·코드·정책·런타임과
    GPU 종류, SM 수는 그대로 비교한다.
    """
    machine = identity["machine"]
    return dict(identity, machine=dict(gpu=machine["driver"].rsplit(", ", 1)[0], sm=machine["sm"]))


def _restore(factory, folder, spec, receipt):
    # 동일한 읽기 전용 경로에서 모든 키·바이트를 대조한 뒤에만 TensorRT가 계획을 받는다.
    require(canonical(_portable(receipt["identity"])) == canonical(_portable(spec)),
            "컴파일 때와 장치·모델·정책 또는 코드가 다릅니다.")
    if receipt["identity"]["machine"] != spec["machine"]:
        logging.warning("엔진을 빌드한 L4와 드라이버 또는 메모리 표기가 다릅니다. 빌드 %s, 현재 %s",
                        receipt["identity"]["machine"], spec["machine"])
    model, placement = factory(folder)
    used = _checked_engines(placement, spec, loaded=True)
    require(canonical(used) == canonical(receipt["plans"]), "실제로 연 엔진이 이미지 고정본과 다릅니다.")
    return model


def _workers(dual, model, name, policy):
    args = dual.worker_warmup(model, 4, policy["two_stage"])
    if dual.experiment(name) is dual.reserve_runtime:
        model.configure(policy["strategy"], policy["busy_wait_ms"], trace=False)
        args = dict(args, track_backlog=True)
    elif "busy_wait_ms" in policy:
        model.set_admission(policy["busy_wait_ms"])
    return args


def _warm(workers):
    # 서비스와 동일하게 각 경로를 실제로 담당할 두 스레드에서 예열한다.
    with ThreadPoolExecutor(max_workers=1) as first, ThreadPoolExecutor(max_workers=1) as second:
        batches = first.submit(workers["warmup"]).result()
        if "pose_warmup" in workers:
            second.submit(workers["pose_warmup"], batches).result()


def _app(dual, model, policy, workers):
    from fast_jpeg import decode_jpeg
    forward = model.estimate_poses if policy["two_stage"] else model
    return dual.create_app(forward, decode_jpeg, on_arrival=model.on_arrival, broken=model.broken,
                           batch_size=policy["batch"],
                           pending_batches=policy["queue"], admission_ms=policy["admission_ms"],
                           adaptive_wait=True, wait_ms=2, overload_wait_ms=policy["overload_wait_ms"],
                           overload_window_ms=100, **workers)


def _run(action):
    start = time.monotonic()
    plans.image_root(APP, readonly=action != "inspect")
    require(sys.platform == "linux" and sys.flags.no_user_site and "torch" not in sys.modules,
            "이미지에서 python -s -B로 시작하세요.")
    folder = APP / "baked"
    if action != "compile":
        require(os.getuid() == os.getgid() == 10001, "이미지 사용자와 그룹을 확인하세요.")
        pin = plans.pinned(APP)
        receipt = plans.verify(folder, pin)
        if action == "inspect":
            require(_files() == receipt["identity"]["files"], "이미지의 모델 또는 서비스 코드가 달라졌습니다.")
            return dict(action=action, sha256=pin, count=4,
                        plan_bytes=sum(p["bytes"] for p in receipt["plans"].values()))
    else:
        require(not folder.exists() and not (APP / "baked.sha256").exists() and
                not folder.is_symlink() and not (APP / "baked.sha256").is_symlink(), "깨끗한 컴파일 이미지가 필요합니다.")
        require(EXPORT.is_dir() and not any(EXPORT.iterdir()), "빈 출력 경로가 필요합니다.")

    import dual_service as dual
    name, config, policy = dual.configure(os.environ)
    require(os.environ["NVIDIA_TF32_OVERRIDE"] == "0" and "torch" not in sys.modules,
            "TF32가 꺼진 새 프로세스가 필요합니다.")
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "NVIDIA L4 한 대가 필요합니다.")
    torch.set_num_threads(2)
    import numpy as np
    import direct_trt as direct
    _, runtime = direct._runtime()
    spec = _identity(dual, direct, name, os.environ["DUAL_POLICY"], config, policy, runtime,
                     _machine(torch, strict=action != "serve"))
    samples = [np.full((480, 640, 3), 114, dtype=np.uint8) for _ in SIZES]

    def factory(path):
        # 기존 진입점의 새 빌드 요구 조건은 변경하지 않는다. 경로별 엔진 풀은 매번 비어 있다.
        return dual.experiment(name).Factory(samples, cache=path, threads=2).prepare(name)

    if action == "compile":
        # 컴파일 결과 디렉터리를 외부 입력 또는 다음 빌드의 엔진 저장소로 사용하지 않는다.
        with tempfile.TemporaryDirectory(dir="/tmp") as work:
            model, placement = factory(Path(work))
            engines = _checked_engines(placement, spec, loaded=False)
            _warm(_workers(dual, model, name, policy))
            pin = plans.export(Path(work), EXPORT, spec, engines)
    else:
        model = _restore(factory, folder, spec, receipt)
        workers = _workers(dual, model, name, policy)
        if action == "serve":
            logging.info("이미지 고정 엔진 4개 로드, 빌드 영수증 %s, 작업자 예열 시작", pin)
            return _app(dual, model, policy, workers)
        _warm(workers)
        engines = receipt["plans"]
    count = len(engines)
    return dict(action=action, sha256=pin, count=count, plan_bytes=sum(p["bytes"] for p in engines.values()),
                fresh_builds=count if action == "compile" else 0, disk_hits=0 if action == "compile" else count,
                elapsed_s=round(time.monotonic() - start, 3), profile=name, policy=os.environ["DUAL_POLICY"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for action in ("compile", "inspect", "warmup", "serve"):
        modes.add_argument("--" + action, action="store_const", dest="action", const=action)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    result = _run(args.action)
    if args.action == "serve":
        import dual_service as dual
        dual.serve(result)
    else:
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
