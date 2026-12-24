"""Docker 실행 확인용 소스·모델·클라이언트를 분리한다. 정답과 시험 접속 정보는 전송하지 않는다."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import re
import tempfile

import l4_bundle as bundle
import l4_sweep as sweep
import ort_context
import routed_image_check as images
from stage_files import copy_input


ROOT = Path(__file__).resolve().parents[1]
PROBE = ("live_http.py", "l4_http.py", "l4_sweep.py", "l4_plan.py")
RUN = ("live_trial.py", "live_install.sh")
GENERATED = ("check_image.py", "image.json", "verify_bundle.py")


def mapping():
    """빌드 문맥 둘과 클라이언트의 파일 목록은 서로 다른 디렉터리로 고정한다."""
    paths = {"base/Dockerfile": "inference/Dockerfile.ort", "overlay/Dockerfile": "inference/Dockerfile.dual"}
    for name in ort_context.FILES:
        paths["base/" + name] = "local/" + name
    for name in ("batch_pixels.py", "server.py"):
        paths["base/" + name] = "inference/" + name
    for src in images.FILES["trt-dual"]:
        if src not in paths.values():
            if not re.fullmatch(r"local/[a-z0-9_]+\.py", src):
                raise ValueError("서비스 이미지 파일의 상대 경로가 잘못되었습니다.")
            paths["overlay/" + src] = src
    for name in PROBE:
        paths["client/" + name] = "local/" + name
    for name in ("server.py", "pipeline.py"):
        paths["client/" + name] = "inference/" + name
    for name in RUN:
        paths[name] = "local/" + name
    return paths


def _digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _read(path):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("저장한 자료에 중복된 필드가 있습니다.")
        return result
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def _verify(folder, names):
    """원격에서도 외부 패키지 없이 실행한다. 첫 실행 전에는 out 폴더도 비어 있어야 한다."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("컨테이너 검증 폴더가 필요합니다.")
    permitted = {parent.as_posix() for name in names for parent in Path(name).parents}
    seen = set()
    for sub in sorted(permitted):
        base = folder / sub
        if base.is_symlink() or not base.is_dir():
            raise ValueError("원본 디렉터리 누락 또는 연결입니다.")
        for path in base.iterdir():
            name = path.relative_to(folder).as_posix()
            if path.is_symlink():
                raise ValueError("연결 파일을 허용하지 않습니다.")
            if path.is_dir() and (name in permitted or name == "out"):
                continue
            if not path.is_file() or name not in names | {"manifest.json"}:
                raise ValueError("계획에 없는 입력 파일입니다.")
            seen.add(name)
    if seen != names | {"manifest.json"}:
        raise ValueError("필수 파일이 누락되었습니다.")
    manifest = _read(folder / "manifest.json")
    if (set(manifest) != {"suite", "count", "seed", "profile", "policy", "files"}
            or manifest["suite"] != "live" or manifest["count"] != 1000 or manifest["seed"] != 233
            or any(type(manifest[k]) is not int for k in ("count", "seed"))
            or set(manifest["files"]) != names
            or any(not re.fullmatch("[a-z0-9-]{1,40}", manifest[k]) for k in ("profile", "policy"))):
        raise ValueError("GPU 검증 계획이 다릅니다.")
    for key, sha in manifest["files"].items():
        if not re.fullmatch("[a-f0-9]{64}", sha) or _digest(folder / key) != sha:
            raise ValueError("입력 파일 내용이 변경되었습니다. " + key)
    spec = _read(folder / "image.json")
    selected = [row for row in spec["cases"] if row[:2] == [manifest["profile"], manifest["policy"]]]
    if (len(selected) != 1 or spec["group"] != "trt-dual" or spec["dual"] is not True
            or selected[0][2]["service"] != manifest["profile"]):
        raise ValueError("실험 이미지에서 검사한 서비스와 대기 정책이 필요합니다.")
    sources = {Path(k).name: v for k, v in manifest["files"].items()
               if k.startswith(("base/", "overlay/")) and k.endswith(".py")}
    models = {k[5:]: v for k, v in manifest["files"].items() if k.startswith("base/results/")}
    if spec["files"] != sources or spec["models"] != models:
        raise ValueError("컨테이너 내부 소스·모델과 빌드 입력이 다릅니다.")
    return manifest


def _names():
    return set(mapping()) | set(GENERATED) | {f"client/sample/{n:04d}.jpg" for n in range(bundle.COUNT)}


def _verifier():
    return ("import hashlib, json, re\nfrom pathlib import Path\n"
            + "\n".join(inspect.getsource(f) for f in (_digest, _read, _verify))
            + "\nNAMES = set(" + repr(sorted(_names())) + ")\n"
            + 'if __name__ == "__main__":\n    _verify(Path(__file__).resolve().parent, NAMES)\n')


def verify(folder, *, current=True):
    manifest = _verify(folder, _names())
    if (folder / "verify_bundle.py").read_text() != _verifier():
        raise ValueError("검증기 원본이 다릅니다.")
    if current:
        spec = images.expected("trt-dual")
        for name, relative in mapping().items():
            if _digest(ROOT / relative) != manifest["files"][name]:
                raise ValueError("현재 실행 원본이 변경되었습니다. " + name)
        if (images._digest(_read(folder / "image.json")) != images._digest(spec)
                or (folder / "check_image.py").read_text() != images.COMMAND):
            raise ValueError("이미지 내부 검증 계획이 변경되었습니다.")
    return manifest


def build(folder, profile, policy):
    if folder.exists() or folder.is_symlink() or folder.name != "pilot":
        raise ValueError("신규 pilot 디렉터리를 지정하세요.")
    spec = images.expected("trt-dual")
    if not any(tuple(row[:2]) == (profile, policy) for row in spec["cases"]):
        raise ValueError("검증 계획에 있는 실행 구성만 사용할 수 있습니다.")
    folder.parent.mkdir(parents=True, exist_ok=True)
    items, _ = bundle._items()
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        p = Path(tmp) / "pilot"
        p.mkdir(mode=0o700)
        for key, source in mapping().items():
            dst = p / key
            src = ROOT / source
            if not src.is_file() or src.resolve() != src:
                raise ValueError("빌드 원본 누락 또는 연결 파일입니다.")
            dst.parent.mkdir(exist_ok=True, parents=True)
            copy_input(src, dst)
            # 서비스 이미지는 UID 10001로 실행하므로 복사한 모델도 읽을 수 있어야 한다.
            if key.startswith(("base/", "overlay/")):
                dst.chmod(0o644)
        (p / "client/sample").mkdir(parents=True)
        for i, (path, _) in enumerate(items):
            raw = bundle.pilot.loadtool.with_random_comment(path.read_bytes())
            (p / f"client/sample/{i:04d}.jpg").write_bytes(raw)
        (p / "check_image.py").write_text(images.COMMAND, encoding="utf-8")
        (p / "image.json").write_text(json.dumps(spec, sort_keys=True, allow_nan=False))
        (p / "verify_bundle.py").write_text(_verifier(), encoding="utf-8")
        manifest = dict(count=bundle.COUNT, seed=bundle.SEED, suite="live", profile=profile, policy=policy,
                        files={k: _digest(p / k) for k in sorted(_names())})
        (p / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, allow_nan=False))
        verify(p)
        p.rename(folder)
    return manifest


def identity(manifest):
    return {k: manifest[k] for k in ("suite", "profile", "policy")} | {
        "files": len(manifest["files"]), "bundle": sweep.fingerprint(manifest)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--profile")
    parser.add_argument("--policy")
    args = parser.parse_args()
    if (args.profile is None) != (args.policy is None):
        parser.error("프로필과 정책을 함께 사용하세요.")
    data = verify(args.folder) if args.profile is None else build(args.folder, args.profile, args.policy)
    print(json.dumps(identity(data), ensure_ascii=False))
