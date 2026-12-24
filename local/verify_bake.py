"""사전에 별도로 확인한 해시와 원격 측정 입력 6개, 기존 pilot 묶음을 대조한다."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import runpy
import sys


FILES = ("verify_bake.py", "baked_host.py", "baked_plans.py", "baked_service.py", "baked_launch.py", "Dockerfile.bake")
HERE = Path(__file__).absolute().parent


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def fingerprint(data):
    return digest(json.dumps(data, sort_keys=True, allow_nan=False).encode())


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("중복 필드가 있습니다.")
    return result


def payload(path):
    if (not path.is_absolute() or path.resolve() != path or not path.is_file()
            or path.stat().st_nlink != 1 or not 0 < path.stat().st_size < 2**20):
        raise ValueError("경로·크기·연결 상태가 잘못된 코드 파일입니다.")
    return path.read_bytes()


def sources(folder):
    if folder.resolve() != folder or not folder.is_dir() or {p.name for p in folder.iterdir()} != set(FILES):
        raise ValueError("허용한 빌드 코드 6개가 필요합니다.")
    return {name: digest(payload(folder / name)) for name in FILES}


def verify(folder, expected_code, expected_pilot):
    if folder.name != "bake" or not all(re.fullmatch(r"[a-f0-9]{64}", s) for s in (expected_code, expected_pilot)):
        raise ValueError("검증할 경로와 사전에 고정한 해시가 필요합니다.")
    code = sources(folder)
    if fingerprint(code) != expected_code:
        raise ValueError("빌드 코드 묶음의 해시가 다릅니다.")
    pilot = folder.parent / "pilot"
    manifest = json.loads(payload(pilot / "manifest.json"), object_pairs_hook=_unique)
    if fingerprint(manifest) != expected_pilot or manifest["suite"] != "live":
        raise ValueError("실행 계획이 다른 pilot 묶음입니다.")
    verifier = pilot / "verify_bundle.py"
    if digest(payload(verifier)) != manifest["files"]["verify_bundle.py"]:
        raise ValueError("pilot 검증기 원본이 바뀌었습니다.")
    gate = runpy.run_path(str(verifier))
    checked = gate["_verify"](pilot, gate["NAMES"])
    if fingerprint(checked) != expected_pilot:
        raise ValueError("pilot 검사 중 입력이 바뀌었습니다.")
    return dict(files=code, code_sha256=expected_code, verifier_sha256=code["verify_bake.py"],
                bundle=expected_pilot, profile=manifest["profile"], policy=manifest["policy"]), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code_sha256")
    parser.add_argument("bundle")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--seconds", type=int, choices=range(820, 901), default=850, metavar="820~900")
    # 다른 곳에서 만든 최종 이미지를 받아 둔 호스트에서는 빌드 없이 그 이미지와 계획 영수증만 대조한다.
    parser.add_argument("--image", help="이 호스트에 넣어 둔 최종 이미지 ID")
    parser.add_argument("--pin", help="그 이미지에 들어 있어야 하는 계획 영수증 해시")
    args = parser.parse_args()
    receipt, manifest = verify(HERE, args.code_sha256, args.bundle)
    if not args.run:
        print(json.dumps(receipt, sort_keys=True, allow_nan=False))
        return 0
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        parser.error("평가 호스트에서는 python3 -I -B로 실행하세요.")
    # 이 단계 전에는 전달받은 빌드 모듈을 불러오지 않는다.
    sys.path.insert(0, str(HERE))
    import baked_host
    return baked_host.measure(receipt, manifest, args.seconds, image=args.image, pin=args.pin)


if __name__ == "__main__":
    raise SystemExit(main())
