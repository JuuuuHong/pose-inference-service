"""기존 pilot과 독립된 엔진 빌드 코드 6개를 준비하고 회수한 L4 결과를 오프라인으로 검증한다."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile


HERE = Path(__file__).resolve().parent
LOCAL = next(p for p in (HERE, *HERE.parents) if (p / "live_bundle.py").is_file())
sys.path.insert(0, str(HERE))
sys.path.append(str(LOCAL))
import baked_plans as plans
from baked_plans import canonical, require
import live_bundle as bundle
import live_validation as live
import trt_accuracy
import trt_branches
import trt_selective
import verify_bake as gate


def inputs(pilot, bake, *, create=False):
    pilot, bake = pilot.absolute(), bake.absolute()
    require(pilot.name == "pilot" and pilot.resolve() == pilot and bake == pilot.with_name("bake"),
            "같은 실제 디렉터리 안의 pilot과 bake를 지정하세요.")
    manifest = bundle.verify(pilot)
    code = {name: gate.payload(HERE / name) for name in gate.FILES}
    hashes = {name: gate.digest(blob) for name, blob in code.items()}
    if create:
        require(not bake.exists() and not bake.is_symlink(), "새 bake 디렉터리가 필요합니다.")
        with tempfile.TemporaryDirectory(dir=pilot.parent) as tmp:
            folder = Path(tmp) / "bake"
            folder.mkdir(mode=0o700)
            for name, blob in code.items():
                path = folder / name
                path.write_bytes(blob)
                path.chmod(0o600)
            require(gate.sources(folder) == hashes, "빌드 입력 복사본이 원본과 다릅니다.")
            folder.rename(bake)
    confirmed, _ = gate.verify(bake, gate.fingerprint(hashes), gate.fingerprint(manifest))
    return confirmed


def _stage(config, runtime, stage):
    # GPU 모듈을 불러오지 않고 현재 direct_trt.Options의 기본 작업 공간과 _key 계약을 대조한다.
    scope = config[stage + "_scope"]
    options = dict(maximum=config["maximum"], optimum=config["optimum"],
                   precision=config.get(stage + "_precision", "fp16"), workspace_mib=1024,
                   optimization_level=config["optimization_level"])
    graph = trt_selective.SOURCE[stage]
    profile = [[n, *trt_selective.INPUT[stage]] for n in (1, options["optimum"], options["maximum"])]
    identity = dict(schema=1, name=stage, graph=graph, options=options, runtime=runtime)
    sha = None
    if scope is not None:
        module = trt_branches if scope in trt_branches.BRANCHES else trt_accuracy
        require(scope in module.SCOPES[stage], "정밀도 정책이 다릅니다.")
        sha = module.policy_sha256(scope)
        identity["selective"] = dict(scope=scope, policy_sha256=sha)
    return dict(key=gate.fingerprint(identity), options=options, profile=profile, scope=scope,
                policy_sha256=sha, graph_sha256=graph, outputs=list(trt_selective.OUTPUT[stage]))


def _identity(code, spec, machine, state):
    name, suffix = code["profile"], code["policy"]
    (_, _, config, policy), = [r for r in spec["cases"] if list(r[:2]) == [name, suffix]]
    files = {**spec["files"], **spec["models"]}
    for key in ("baked_service.py", "baked_plans.py", "baked_launch.py"):
        files[key] = code["files"][key]
    require(set(machine) == {"driver", "sm", "memory"} and machine["driver"] == state["device"]
            and all(type(machine[k]) is int and machine[k] > 0 for k in ("sm", "memory")),
            "엔진을 빌드한 장치와 실제 기동 장치의 기록이 다릅니다.")
    runtime = dict(tensorrt="10.4.0", cuda="12.4", torch="2.5.1+cu124", onnx="1.17.0",
                   adapter_sha256=files["direct_trt.py"], gpu="NVIDIA L4", capability=[8, 9],
                   architecture="x86_64", tf32_override="0")
    stages = {slot: _stage(config[mode], runtime, stage)
              for slot in plans.STAGES for mode, stage in [slot.split("-")]}
    return dict(profile=name, policy=suffix, config=config, settings=policy, files=files,
                runtime=runtime, machine=machine, stages=stages)


def _images(evidence, state, total):
    layers, size, ids = [], 0, set()
    for role in ("base", "compiler", "service"):
        row = evidence[role]
        children = row["layers"]
        require(set(row) == {"image", "bytes", "layers"} and type(row["bytes"]) is int
                and size < row["bytes"] <= plans.LIMIT and isinstance(children, list)
                and children[:len(layers)] == layers and len(children) > len(layers)
                and row["image"] not in ids
                and all(re.fullmatch("sha256:[a-f0-9]{64}", v) for v in [row["image"], *children]),
                "이미지 계층·식별자·용량 검사가 실패했습니다.")
        layers, size = children, row["bytes"]
        ids.add(row["image"])
    before, final = evidence["compiler"]["bytes"], evidence["service"]
    # 이미지 저장소는 계층을 압축한 크기를 보고한다. 계획 1,540,667,144바이트를 더한 이미지가
    # 1,418,437,999바이트만 늘었으므로 원본 크기만큼 늘었는지는 확인하지 않는다. 엔진이 실제로 들어 있는지는
    # 이미지 안의 해시 검사와 독립 예열 기록이 따로 증명한다.
    require(before + total + 2**20 <= plans.LIMIT and before < final["bytes"]
            and final["image"] == state["image"] and final["bytes"] == state["bytes"],
            "엔진 추가 이후 용량이나 실제 기동한 이미지가 다릅니다.")


def _evidence(code, spec, state, evidence):
    require(set(evidence) == {"base", "compiler", "service", "compile", "inspect", "warmup", "manifest"},
            "이미지 또는 컴파일 확인 기록이 누락됐습니다.")
    manifest = evidence["manifest"]
    records = manifest["plans"]
    plans._filenames(records)
    expected = _identity(code, spec, manifest["identity"]["machine"], state)
    require(canonical(manifest) == canonical(dict(schema=1, identity=expected, plans=records))
            and all(records[s]["key"] == expected["stages"][s]["key"] for s in plans.STAGES),
            "엔진 4개의 모델·환경·옵션·빌드 키를 대조할 수 없습니다.")
    pin = gate.digest(canonical(manifest))
    total = sum(p["bytes"] for p in records.values())
    _images(evidence, state, total)
    for action in ("compile", "inspect", "warmup"):
        data = evidence[action]
        fields = dict(action=action, sha256=pin, count=4, plan_bytes=total)
        if action != "inspect":
            sec = data["elapsed_s"]
            require(type(sec) in (float, int) and math.isfinite(sec)
                    and 0 < sec <= (500 if action == "compile" else 135), "준비 시간이 허용 범위를 벗어납니다.")
            fields.update(elapsed_s=sec, profile=code["profile"], policy=code["policy"],
                          fresh_builds=4 if action == "compile" else 0, disk_hits=4 if action == "warmup" else 0)
        require(canonical(fields) == canonical(data), "같은 엔진 4개를 빌드·검사·예열한 증거가 필요합니다.")
    # files_sha256은 영수증에 든 서비스 파일·모델 전체의 지문이다. 위에서 현재 소스와 같다고 확인한 값이라
    # 나중에 코드만 고치고 이미지를 그대로 둔 상태를 이 기록만으로 찾아낼 수 있다.
    return dict(code_sha256=code["code_sha256"], manifest_sha256=pin, plan_bytes=total,
                files_sha256=gate.fingerprint(expected["files"]),
                generated=4, preflight_loads=4, compile_s=evidence["compile"]["elapsed_s"],
                preflight_s=evidence["warmup"]["elapsed_s"], image=evidence["service"]["image"],
                base_bytes=evidence["base"]["bytes"], engine_keys={s: r["key"] for s, r in records.items()})


def _loaded(code, state, evidence):
    """다른 곳에서 만든 최종 이미지를 받아 검사한 기록이다. 빌드·컴파일 증거는 없고 이미지 안 영수증과 독립 예열만 본다."""
    require(set(evidence) == {"service", "inspect", "warmup", "pin"} and plans._sha(evidence["pin"])
            and set(evidence["service"]) == {"image", "bytes", "layers"}, "전달받은 이미지의 검사 기록이 누락됐습니다.")
    service, pin = evidence["service"], evidence["pin"]
    layers, total = service["layers"], evidence["inspect"].get("plan_bytes")
    require(type(service["bytes"]) is int and 0 < service["bytes"] <= plans.LIMIT and isinstance(layers, list) and layers
            and all(isinstance(v, str) and re.fullmatch("sha256:[a-f0-9]{64}", v) for v in [service["image"], *layers])
            and service["image"] == state["image"] and service["bytes"] == state["bytes"]
            and type(total) is int and 0 < total <= plans.MAX_TOTAL, "검사한 이미지와 실제 기동한 이미지가 다릅니다.")
    for action in ("inspect", "warmup"):
        data = evidence[action]
        fields = dict(action=action, sha256=pin, count=4, plan_bytes=total)
        if action == "warmup":
            sec = data["elapsed_s"]
            require(type(sec) in (float, int) and math.isfinite(sec) and 0 < sec <= 135, "준비 시간이 허용 범위를 벗어납니다.")
            fields.update(elapsed_s=sec, profile=code["profile"], policy=code["policy"], fresh_builds=0, disk_hits=4)
        require(canonical(fields) == canonical(data), "같은 엔진 4개를 검사·예열한 증거가 필요합니다.")
    return dict(code_sha256=code["code_sha256"], manifest_sha256=pin, plan_bytes=total, generated=0,
                preflight_loads=4, preflight_s=evidence["warmup"]["elapsed_s"], image=service["image"], layers=layers)


def _read(folder, code, name="baked.gz"):
    plans._dir(folder)
    receipt = folder / name
    require(0 < plans._regular(receipt, protected=False).st_size < plans.MAX_METADATA,
            "엔진 검증 기록 크기가 잘못되었습니다.")
    with gzip.open(receipt, "rb") as fp:
        raw = fp.read(plans.MAX_METADATA + 1)
    require(0 < len(raw) <= plans.MAX_METADATA, "엔진 검증 기록이 너무 큽니다.")
    data = json.loads(raw, object_pairs_hook=plans._unique)
    require(set(data) == {"schema", "status", "input", "files", "evidence"}
            and type(data["schema"]) is int and data["schema"] == 1 and type(data["status"]) is int
            and data["status"] in (0, 2) and canonical(data["input"]) == canonical(code),
            "빌드 소스 또는 측정 입력과 결과가 다릅니다.")
    minimum = {"startup.gz", "summary.gz", "state.gz", "host.gz"}
    complete = minimum | {stage[0] + ".json.gz" for stage in live.client.live.stages()}
    files = data["files"]
    require(isinstance(files, dict) and set(files) in (minimum, complete)
            and {p.name for p in folder.iterdir()} == set(files) | {name}
            and all(plans._sha(sha) and plans.sha_file(folder / name) == sha for name, sha in files.items()),
            "회수한 원본의 이름·개수 또는 해시가 다릅니다.")
    return data


def collect(pilot, bake, results):
    pilot, bake, results = pilot.absolute(), bake.absolute(), results.absolute()
    code = inputs(pilot, bake)
    # loaded.gz는 다른 곳에서 만든 최종 이미지를 받아 검사한 기록, baked.gz는 이 호스트에서 컴파일해 만든 기록이다.
    loaded = (results / "loaded.gz").exists()
    data = _read(results, code, "loaded.gz" if loaded else "baked.gz")
    state = live.client._read(results, "state.gz")
    host = live.client._read(results, "host.gz")
    require(data["status"] == host["client_code"] and 820 <= state["deadline_s"] <= 900,
            "검증기 종료 코드 또는 측정 제한 시간이 다릅니다.")
    if loaded:
        build = _loaded(code, state, data["evidence"])
    else:
        build = _evidence(code, bundle._read(pilot / "image.json"), state, data["evidence"])
    # 원본에 별도 파일을 추가하거나 삭제하지 않고 기존 11개 검사 계약을 그대로 사용한다.
    with tempfile.TemporaryDirectory(dir=results.parent) as tmp:
        folder = Path(tmp)
        for name in data["files"]:
            os.link(results / name, folder / name)
        report = live.review(pilot, folder)
    report.update(mode="local_loaded_image_verification" if loaded else "local_baked_container_verification",
                  build=build, checked_files=len(data["files"]) + 1)
    report["notes"].extend([
        "다른 곳에서 만든 최종 이미지를 그대로 받아 독립 예열을 마치고 새 컨테이너를 실행했다. 기동 시간에는 엔진 검사·로드·예열을 포함한다."
        if loaded else
        "컴파일과 독립 예열을 마치고 새 컨테이너를 실행했다. 기동 시간에는 해당 컨테이너의 엔진 검사·로드·예열을 포함한다.",
        "GPU 종류·SM 수·TensorRT·모델·코드가 다르면 고정 엔진을 열지 않는다. 드라이버 세부 버전 차이는 경고만 남긴다.",
        "고정 엔진 서비스가 준비 전에 끝나거나 멈추면 기동 관리 프로그램이 같은 이미지의 새 빌드 서비스를 한 번 시작한다.",
    ])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for mode in ("prepare", "check", "collect"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("pilot", type=Path)
        cmd.add_argument("bake", type=Path)
        if mode == "collect":
            cmd.add_argument("results", type=Path)
    args = parser.parse_args()
    if args.action == "collect":
        output = collect(args.pilot, args.bake, args.results)
    else:
        output = inputs(args.pilot, args.bake, create=args.action == "prepare")
    print(json.dumps(output, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0 if output.get("clean", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
