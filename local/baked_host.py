"""직접 준비한 로컬 이미지에서 새 계획을 만든 뒤 동일한 호스트에서 별도 기동을 확인한다."""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

import baked_plans as plans
from baked_plans import require
import verify_bake as gate


HERE = Path(__file__).absolute().parent
PILOT = HERE.parent / "pilot"
COMMAND = ["python", "-s", "-B", "baked_service.py"]
COMPILER = COMMAND + ["--compile"]
# 최종 이미지는 기동 관리 프로그램으로 시작한다. 준비 전 실패 시 새 빌드 서비스로 넘어간다.
SERVICE = ["python", "-s", "-B", "baked_launch.py"]
IMAGE_FILES = ("baked_service.py", "baked_plans.py", "baked_launch.py")


def _trial():
    spec = importlib.util.spec_from_file_location("isolated_live_trial", PILOT / "live_trial.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.LIMIT == plans.LIMIT and module.COMMAND == ["python", "-B", "dual_service.py"]
            and module.IMAGE == "motiphysio-trt-dual:local", "기본 이미지 또는 검사 계약이 변경됐습니다.")
    return module


def _inspect(trial, tag, command, *, layers=()):
    record, = json.loads(trial.docker("image", "inspect", tag))
    cfg = record["Config"]
    actual = record["RootFS"]["Layers"]
    require(record["Os"] == "linux" and record["Architecture"] == "amd64"
            and re.fullmatch("sha256:[a-f0-9]{64}", record["Id"])
            and cfg["User"] == "10001:10001" and cfg["WorkingDir"] == "/app"
            and cfg["Cmd"] == command and not cfg.get("Entrypoint")
            and 0 < record["Size"] <= plans.LIMIT and len(actual) > len(layers)
            and actual[:len(layers)] == list(layers), "이미지 용량·실행 명령 또는 상속 계층이 다릅니다.")
    return dict(image=record["Id"], bytes=record["Size"], layers=actual)


def _build(trial, folder, stage, tag, deadline, *, pin=None):
    require(stage in ("compiler", "baked") and (stage == "compiler") == (pin is None),
            "중간 이미지와 최종 이미지의 빌드 조건을 확인하세요.")
    args = ["build", "--network", "none", "--platform", "linux/amd64", "--pull=false",
            "--target", stage, "-t", tag]
    if pin is not None:
        require(plans._sha(pin), "빌더 출력에 올바른 영수증 해시가 없습니다.")
        args.extend(["--build-arg", "COMPILER_SHA256=" + pin])
    # 계획 1.5GB를 담는 최종 단계는 계층을 압축해 저장하는 데만 2분 넘게 걸린다(120초 제한에서 실패한 적이 있다).
    trial.docker(*args, str(folder), timeout=deadline(240 if pin is None else 600))


def _measure(trial, image, code, action, deadline, dest=None):
    args = ["run", "--rm", "--network=none", *trial.COMMON, "--init", "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=4096m" if action == "compile" else trial.MOUNT]
    if action != "inspect":
        args.extend(["--gpus=all", "--cpus", str(trial.CPUS), "--memory", str(trial.MEMORY),
                     "--memory-swap", str(trial.MEMORY), "--shm-size", "1024m",
                     "-e", "DUAL_PROFILE=" + code["profile"], "-e", "DUAL_POLICY=" + code["policy"]])
    if action == "compile":
        require(dest and not any(dest.iterdir()), "컴파일 출력 공간이 비어 있어야 합니다.")
        args.extend(["--user", f"{os.getuid()}:{os.getgid()}", "--mount", f"type=bind,src={dest},dst=/export"])
    else:
        require(dest is None, "런타임은 계획 디렉터리를 연결하지 않습니다.")
        args.extend(["--user", "10001:10001"])
    cmd = [*args, image, *COMMAND, "--" + action]
    text = trial.docker(*cmd, timeout=deadline({"compile": 500, "inspect": 45, "warmup": 135}[action]))
    # 결과는 마지막 한 줄이다. GPU 라이브러리가 표준 출력에 남긴 안내 줄이 있어도 결과만 읽는다.
    require(text, "컨테이너 결과가 없습니다.")
    data = json.loads(text.splitlines()[-1], object_pairs_hook=plans._unique)
    require(data["action"] == action and data["count"] == 4 and plans._sha(data["sha256"])
            and 0 < data["plan_bytes"] <= plans.MAX_TOTAL, "계획 생성·검증·예열 작업을 확인하세요.")
    return data


def _match_export(dest, data, code, image_spec):
    require({p.name for p in dest.iterdir()} == {"baked"}, "허용하지 않은 컴파일 출력이 있습니다.")
    receipt = plans.verify(dest / "baked", data["sha256"], protected=False)
    identity = receipt["identity"]
    files = dict(image_spec["files"], **image_spec["models"])
    for name in IMAGE_FILES:
        files[name] = code["files"][name]
    require(identity["files"] == files and identity["profile"] == data["profile"] == code["profile"]
            and identity["policy"] == data["policy"] == code["policy"]
            and data["fresh_builds"] == 4 and data["disk_hits"] == 0
            and data["plan_bytes"] == sum(p["bytes"] for p in receipt["plans"].values()),
            "이미지 입력과 엔진 컴파일 기록이 다릅니다.")
    return receipt


def _keep(folder, pin):
    """컴파일한 계획 4개와 영수증을 이미지 빌드 전에 호스트에 복사해 둔다.

    뒤 단계(최종 이미지 빌드·기동 확인·부하)가 실패해도 이 사본만으로 게시용 이미지를 만들 수 있다.
    계획 검사는 단독 파일만 받으므로 하드 링크가 아니라 사본을 만든다.
    """
    target = HERE.parent / "export/baked"
    target.mkdir(mode=0o700)
    for path in sorted(folder.iterdir()):
        shutil.copyfile(path, target / path.name)
    (HERE.parent / "export/baked.sha256").write_text(pin, encoding="ascii")
    plans.verify(target, pin, protected=False)


def _packages(trial, image, deadline):
    """다른 곳에서 만든 같은 소스의 기본 이미지와 패키지 단위로 대조할 수 있도록 설치 목록을 남긴다."""
    commands = dict(python=["python", "-VV"], pip=["python", "-s", "-B", "-m", "pip", "freeze", "--all"],
                    dpkg=["dpkg-query", "-W", "-f", "${Package}=${Version}\\n"])
    listing = {name: trial.docker("run", "--rm", "--network=none", *trial.COMMON, "--tmpfs", trial.MOUNT,
                                  image, *command, timeout=deadline(60)) for name, command in commands.items()}
    require(all(listing.values()), "설치 목록을 읽지 못했습니다.")
    (HERE.parent / "export/packages.json").write_text(json.dumps(listing, sort_keys=True), encoding="utf-8")


def _started(trial, service, code, spec, deadline, pin, total):
    """최종 이미지를 실제 확인한 ID로만 실행해 이미지 안의 계획 해시 검사와 새 프로세스 예열을 한다."""
    # 태그가 바뀌더라도 이 시점부터는 실제 확인한 이미지 ID로만 실행한다.
    trial.IMAGE, trial.COMMAND = service["image"], SERVICE
    checked = trial.inspect_image(spec)
    require(checked["image"] == service["image"] and checked["bytes"] == service["bytes"],
            "최종 이미지 대조 기록이 다릅니다.")
    inspected = _measure(trial, checked["image"], code, "inspect", deadline)
    warm = _measure(trial, checked["image"], code, "warmup", deadline)
    require(all(v["sha256"] == pin and v["plan_bytes"] == (inspected["plan_bytes"] if total is None else total)
                for v in (inspected, warm)) and warm["disk_hits"] == 4 and warm["fresh_builds"] == 0
            and (warm["profile"], warm["policy"]) == (code["profile"], code["policy"]),
            "실제 읽은 계획이 컴파일한 계획과 다릅니다.")
    print("독립 프로세스에서 엔진 4개 예열 완료", warm["elapsed_s"], flush=True)
    return checked, inspected, warm


def _package(trial, code, spec, base, deadline):
    suffix = code["bundle"][:15]
    compiler_tag = "motiphysio-trt-build:" + suffix
    service_tag = "motiphysio-trt-baked:" + suffix
    previous = _inspect(trial, trial.IMAGE, trial.COMMAND)
    require(previous["image"] == base["image"], "검증한 이미지가 교체됐습니다.")
    (HERE.parent / "export").mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=HERE.parent) as tmp:
        root = Path(tmp)
        context, dest = root / "context", root / "output"
        context.mkdir()
        dest.mkdir(mode=0o700)
        for name in (*IMAGE_FILES, "Dockerfile.bake"):
            raw = gate.payload(HERE / name)
            require(gate.digest(raw) == code["files"][name], "검증한 빌더 입력이 변경됐습니다.")
            path = context / ("Dockerfile" if name == "Dockerfile.bake" else name)
            path.write_bytes(raw)
            path.chmod(0o644)
        _build(trial, context, "compiler", compiler_tag, deadline)
        compiler = _inspect(trial, compiler_tag, COMPILER, layers=previous["layers"])
        # 최종 이미지는 여기에 계획과 해시 파일만 더하므로 설치 목록은 이 단계에서 이미 같다.
        _packages(trial, compiler["image"], deadline)
        print("기본 이미지 대조 및 컴파일러 준비 완료", flush=True)
        compiled = _measure(trial, compiler["image"], code, "compile", deadline, dest)
        contents = _match_export(dest, compiled, code, spec)
        require(compiler["bytes"] + compiled["plan_bytes"] + 2**20 <= plans.LIMIT,
                "엔진을 추가하면 이미지 크기가 한도를 넘을 수 있습니다.")
        _keep(dest / "baked", compiled["sha256"])
        print("새 계획 4개 검사·보존 완료", compiled["plan_bytes"], compiled["elapsed_s"], flush=True)
        (dest / "baked").rename(context / "baked")
        started = time.monotonic()
        _build(trial, context, "baked", service_tag, deadline, pin=compiled["sha256"])
        service = _inspect(trial, service_tag, SERVICE, layers=compiler["layers"])
        print("최종 이미지 빌드 완료", round(time.monotonic() - started, 1), service["bytes"], flush=True)
    checked, inspected, warm = _started(trial, service, code, spec, deadline, compiled["sha256"],
                                        compiled["plan_bytes"])
    evidence = dict(base=previous, compiler=compiler, service=service, compile=compiled, inspect=inspected,
                    warmup=warm, manifest=contents)
    return checked, evidence


def _loaded(trial, code, spec, deadline, image, pin):
    """다른 곳에서 만들어 이 호스트에 넣어 둔 최종 이미지를 그대로 검사한다. 이미지를 만들거나 고치지 않는다."""
    require(isinstance(image, str) and re.fullmatch("sha256:[a-f0-9]{64}", image) and plans._sha(pin),
            "검증할 이미지 식별자와 계획 영수증 해시가 필요합니다.")
    service = _inspect(trial, image, SERVICE)
    require(service["image"] == image, "전달받은 이미지와 식별자가 다릅니다.")
    print("전달받은 최종 이미지 확인", service["bytes"], len(service["layers"]), flush=True)
    checked, inspected, warm = _started(trial, service, code, spec, deadline, pin, None)
    return checked, dict(service=service, inspect=inspected, warmup=warm, pin=pin)


def measure(code, manifest, seconds, *, image=None, pin=None):
    require(os.getuid() != 0 and 820 <= seconds <= 900 and not (PILOT / "out/L4").exists()
            and not (PILOT / "out/probe").exists(), "빈 일회용 측정 호스트에서만 실행합니다.")
    require((image is None) == (pin is None), "이미지 식별자와 계획 영수증 해시는 함께 지정합니다.")
    end = time.monotonic() + (2100 if image is None else 1300)

    def deadline(maximum):
        limit = min(maximum, int(end - time.monotonic() - seconds - 40))
        require(limit > 10, "측정과 원본 회수 시간을 확보하지 못했습니다.")
        return limit

    require(gate.sources(HERE) == code["files"] and gate.fingerprint(manifest) == code["bundle"],
            "실행할 원본과 사전 검증 조건이 다릅니다.")
    spec = json.loads(gate.payload(PILOT / "image.json"), object_pairs_hook=plans._unique)
    trial = _trial()
    if image is None:
        base = trial.inspect_image(spec)
        checked, evidence = _package(trial, code, spec, base, deadline)
    else:
        checked, evidence = _loaded(trial, code, spec, deadline, image, pin)
    deadline(30)
    status = trial.run(manifest, checked, seconds)
    folder = PILOT / "out/L4"
    files = {p.name: plans.sha_file(p) for p in folder.glob("*.gz") if p.stat().st_nlink == 1}
    # 기존 실험은 out/probe에서 gzip을 하드 링크한다. 링크 대상과 inode가 동일한 파일만 추가한다.
    for p in folder.glob("*.gz"):
        if p.name not in files:
            copy = PILOT / "out/probe" / p.name
            require(p.stat().st_nlink == 2 and not p.is_symlink() and not copy.is_symlink()
                    and p.is_file() and p.samefile(copy), "프로브가 생성한 원본과 연결이 다릅니다.")
            files[p.name] = gate.digest(p.read_bytes())
    trial.record(folder, "baked.gz" if image is None else "loaded.gz",
                 dict(schema=1, input=code, evidence=evidence, status=status, files=files))
    print("빌드·엔진 기록 및 전체 원본 보존", len(files) + 1, flush=True)
    return status
