"""새 실행기 서비스(fused_service)의 이미지를 로컬에서 만들고, 그 안의 파일이 지금 소스와 같은지 확인한다.

빌드:  python -B local/fused_image.py <태그>
확인:  python -B local/fused_image.py <태그> --check
기록:  python -B local/fused_image.py <태그> --check --record local/measurements/<이름>.json

네트워크를 쓰지 않고, 이미지를 올리거나 제출하지 않는다. --kernels와 --inside는 이미지를 만드는 동안 그 안에서 부른다.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
RUNTIME = "motiphysio-ort-cuda-runtime:local"
CODE = ("fused_service.py", "fused_engine.py", "fused_graph.py", "fused_kernels.py", "fused_conv.py", "fused_heads.py",
        "fused_tiles.json", "fused_image.py", "joint_stability.py", "fast_jpeg.py", "native_cpu.py", "onnx_best.py",
        "onnx_export.py", "onnx_fixed.py", "tie_order.py")
SHARED = ("server.py", "batch_pixels.py")
MODELS = ("results/native-graphs/config.json", "results/onnx-compact/manifest.json",
          "results/onnx-compact/det.onnx", "results/onnx-compact/pose.onnx")
RECIPES = ("Dockerfile.fused", "Dockerfile.ort")               # 이미지와 기반 런타임(RUNTIME)을 만드는 파일
KERNELS = "fused_kernels.zip"                                  # 이미지 안에서 만드는 커널 묶음(fused_kernels.pack)


def digest(path):
    value = sha256()
    with open(path, "rb") as source:
        while part := source.read(2**20):
            value.update(part)
    return value.hexdigest()


def sources():
    """이미지의 /app에 들어가는 파일과 그 원본."""
    return {**{name: HERE / name for name in (*CODE, *MODELS)},
            **{name: HERE.parent / "inference" / name for name in SHARED}}


def fingerprints():
    return {name: digest(path) for name, path in sorted(sources().items())}


def recipes():
    return {name: digest(HERE.parent / "inference" / name) for name in RECIPES}


def pins():
    """기반 런타임에 고정한 패키지 버전."""
    text = (HERE.parent / "inference/Dockerfile.ort").read_text(encoding="utf-8")
    return dict(re.findall(r"([\w-]+)==([\w.]+)", text[:text.index(" AS ort-runtime")]))


def stage(folder):
    from stage_files import copy_input

    for name, source in {**sources(), "Dockerfile": HERE.parent / "inference/Dockerfile.fused"}.items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_input(source.resolve(strict=True), target)
        target.chmod(0o644)


def models(root=HERE):
    """두 모델을 읽는다. 변환 기록과 다르면 거부한다."""
    import onnx

    folder = root / "results/onnx-compact"
    record = json.loads((folder / "manifest.json").read_text())
    for name in ("det", "pose"):
        if digest(folder / f"{name}.onnx") != record[name]["sha256"]:
            raise ValueError(f"{name} 모델이 변환 기록과 다릅니다.")
    return [onnx.load(folder / f"{name}.onnx") for name in ("det", "pose")]


def kernels(root=HERE):
    """엔진이 쓸 커널을 모두 L4용으로 컴파일해 둔다. 기동할 때 컴파일하면 수십 초가 걸린다. GPU는 필요 없다."""
    import fused_engine
    import fused_kernels

    return fused_kernels.pack(fused_engine.wanted(*models(root)))


def inside(root=HERE):
    """모델 파일이 변환 기록과 같고 서비스가 쓰는 단계로 바뀌는지, 엔진이 찾을 커널이 묶음에 모두 있는지 본다. GPU는 필요 없다."""
    import zipfile

    import fused_engine
    import fused_kernels
    import fused_service                                     # noqa: F401  불러오기만 해도 빠진 파일을 알 수 있다

    wanted = {fused_kernels._written(*kernel)[1] for kernel in fused_engine.wanted(*models(root))}
    with zipfile.ZipFile(fused_kernels.PACK) as packed:
        if set(packed.namelist()) != wanted or packed.testzip():
            raise ValueError("미리 컴파일한 커널이 엔진이 찾는 것과 다릅니다.")
    return dict(kernels=len(wanted))


def build(tag):
    subprocess.run(["docker", "image", "inspect", RUNTIME], stdout=subprocess.DEVNULL, check=True)
    with tempfile.TemporaryDirectory(dir=HERE / "results") as folder:
        stage(Path(folder))
        subprocess.run(["docker", "build", "--platform", "linux/amd64", "--network", "none", "--pull=false",
                        "--build-arg", "RUNTIME=" + RUNTIME, "-t", tag, folder], check=True)


def check(tag):
    """이미지 안의 파일 목록과 해시가 지금 소스와 같고, 기반 런타임과 실행 설정이 빌드 파일·배포 계약과 맞는지 본다."""
    image, base = json.loads(subprocess.run(["docker", "image", "inspect", tag, RUNTIME], stdout=subprocess.PIPE,
                                            check=True).stdout)
    config, layers, under = image["Config"], image["RootFS"]["Layers"], base["RootFS"]["Layers"]
    if layers[:len(under)] != under:
        raise ValueError("이미지를 만든 뒤 기반 런타임이 바뀌었습니다. 이미지를 다시 만들어야 합니다.")
    listing = ("import hashlib, importlib.metadata as m, json, pathlib; r = pathlib.Path('/app'); print(json.dumps(["
               "{str(p.relative_to(r)): hashlib.sha256(p.read_bytes()).hexdigest() for p in r.rglob('*') if p.is_file()}, "
               f"{{name: m.version(name) for name in {sorted(pins())}}}]))")
    found, versions = json.loads(subprocess.run(
        ["docker", "run", "--rm", "--platform", "linux/amd64", "--pull", "never", "--network", "none", "--read-only",
         "--cap-drop", "ALL", "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m", tag, "python", "-s", "-B", "-c", listing],
        stdout=subprocess.PIPE, check=True).stdout)
    expected, made = fingerprints(), found.pop(KERNELS, None)
    if not made:
        raise ValueError("이미지에 미리 컴파일한 커널이 없습니다.")
    if found != expected:
        raise ValueError(f"이미지의 파일이 지금 소스와 다릅니다. {sorted(k for k in {*found, *expected} if found.get(k) != expected.get(k))}")
    if versions != pins():
        raise ValueError(f"기반 런타임의 패키지가 고정한 버전과 다릅니다. {sorted(versions.items() ^ pins().items())}")
    env = dict(entry.split("=", 1) for entry in config["Env"])
    if (config["User"] != "10001:10001" or config["Cmd"] != ["python", "-s", "-B", "fused_service.py"]
            or config.get("Entrypoint") or (image["Os"], image["Architecture"]) != ("linux", "amd64")
            or (env["HOST"], env["PORT"], env["NVIDIA_TF32_OVERRIDE"]) != ("0.0.0.0", "8080", "0")):
        raise ValueError("이미지의 사용자, 명령 또는 환경이 배포 설정과 다릅니다.")
    return dict(image_id=image["Id"], layers=layers, recipes=recipes(), files=found, kernels=made)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tag", nargs="?")
    parser.add_argument("--check", action="store_true", help="만들지 않고 이미 있는 이미지를 확인")
    parser.add_argument("--record", type=Path, help="확인한 이미지의 번호와 파일 해시를 새 파일에 남김")
    for step in (kernels, inside):
        parser.add_argument("--" + step.__name__, dest="step", action="store_const", const=step, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.step:
        print(json.dumps(args.step()))
        return
    if not args.tag or args.record and not args.check:
        parser.error("이미지 태그가 필요합니다. --record는 --check와 함께 씁니다.")
    if not args.check:
        build(args.tag)
    result = check(args.tag)
    if args.record:
        with open(args.record, "x", encoding="utf-8") as out:
            out.write(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(dict(image_id=result["image_id"], layers=len(result["layers"]), files=len(result["files"]))))


if __name__ == "__main__":
    sys.exit(main())
