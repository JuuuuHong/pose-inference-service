"""TensorRT 계획 4개와 빌더 영수증의 동일성을 검사한다. GPU 모듈은 불러오지 않는다."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile


STAGES = tuple(f"{mode}-{name}" for mode in ("normal", "busy") for name in ("det", "pose"))
MAX_PLAN = 768 * 2**20
MAX_TOTAL = 2_000_000_000
MAX_METADATA = 256 * 1024
LIMIT = 20_000_000_000
MANIFEST = "build.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(item):
    return json.dumps(item, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def _unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "빌드 자료에 중복 필드가 있습니다.")
    return obj


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _regular(path, *, protected):
    info = path.lstat()
    require(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
            "단독 일반 파일만 읽습니다.")
    if protected:
        require(info.st_uid == 0 and info.st_gid == 0 and stat.S_IMODE(info.st_mode) == 0o444,
                "계획과 영수증은 이미지 안의 루트 소유 읽기 전용 파일이어야 합니다.")
    return info


def _dir(path, *, protected=False):
    info = path.lstat()
    require(path.is_absolute() and path.resolve() == path and stat.S_ISDIR(info.st_mode),
            "실제 절대 디렉터리만 사용할 수 있습니다.")
    if protected:
        require(info.st_uid == 0 and not info.st_mode & 0o022, "앱 설정 경로의 소유자나 권한이 다릅니다.")


def sha_file(path, *, protected=False, size=None):
    info = _regular(path, protected=protected)
    require(size is None or info.st_size == size, "엔진 크기가 빌드 자료와 다릅니다.")
    digest = hashlib.sha256()
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as fp:
        require(os.path.samestat(info, os.fstat(fp.fileno())), "검사 중 파일이 변경되었습니다.")
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _filenames(records):
    require(isinstance(records, dict) and set(records) == set(STAGES), "평시와 혼잡 시의 엔진 4개가 필요합니다.")
    keys, contents, total = set(), set(), 0
    names = {}
    for slot in STAGES:
        row = records[slot]
        require(isinstance(row, dict) and set(row) == {"key", "sha256", "bytes"}, "엔진 기록 형식이 다릅니다.")
        key, sha, size = row["key"], row["sha256"], row["bytes"]
        require(_sha(key) and _sha(sha) and key not in keys and sha not in contents,
                "엔진 키나 내용의 중복 또는 잘못된 해시입니다.")
        require(type(size) is int and 0 < size <= MAX_PLAN, "엔진 파일 크기 한도를 확인하세요.")
        keys.add(key)
        contents.add(sha)
        total += size
        names[slot] = f"{key}.{sha}.plan"
    require(total <= MAX_TOTAL, "엔진 전체의 크기 한도를 넘었습니다.")
    return names


def _verify_plans(folder, records, *, protected=False, manifest=True):
    _dir(folder, protected=protected)
    names = _filenames(records)
    expected = set(names.values()) | ({MANIFEST} if manifest else set())
    require({p.name for p in folder.iterdir()} == expected, "누락되거나 허용되지 않은 파일이 있습니다.")
    for slot, name in names.items():
        record = records[slot]
        require(sha_file(folder / name, protected=protected, size=record["bytes"]) == record["sha256"],
                "빌드한 엔진과 이미지에 들어간 엔진의 내용이 다릅니다.")
    return names


def verify(folder, pin, *, protected=True):
    """역직렬화를 하지 않는다. pin은 별도 위치에 고정한 동일 컴파일 프로세스의 출력이다."""
    _dir(folder, protected=protected)
    path = folder / MANIFEST
    require(_sha(pin) and 0 < _regular(path, protected=protected).st_size <= MAX_METADATA,
            "빌드 영수증 크기 또는 고정한 해시를 확인하세요.")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "원본 빌드 영수증과 일치하지 않습니다.")
    data = json.loads(raw, object_pairs_hook=_unique)
    require(isinstance(data, dict) and set(data) == {"identity", "plans", "schema"} and
            type(data["schema"]) is int and data["schema"] == 1 and raw == canonical(data),
            "빌드 영수증 구조가 다릅니다.")
    names = _verify_plans(folder, data["plans"], protected=protected)
    spec = data["identity"]
    require(isinstance(spec, dict) and isinstance(spec.get("stages"), dict) and set(spec["stages"]) == set(names)
            and all(spec["stages"][s]["key"] == data["plans"][s]["key"] for s in names),
            "빌드 조건과 엔진 키가 서로 다릅니다.")
    return data


def image_root(app, *, readonly):
    """런타임은 읽기 전용 이미지 경로만 사용한다. 바인드 마운트와 임의 사용자 경로를 거부한다."""
    require(app == Path("/app") and app == Path.cwd() and os.getuid() != 0,
            "이미지 안의 일반 사용자로 실행하세요.")
    _dir(app, protected=True)
    if readonly:
        require(os.statvfs(app).f_flag & os.ST_RDONLY, "읽기 전용 루트 파일 시스템이 필요합니다.")
        # /app 및 그 밑의 파일·디렉터리 어느 곳도 호스트 입력으로 교체하지 않는다.
        mounts = [line.split()[4] for line in Path("/proc/self/mountinfo").read_text().splitlines()]
        require("/" in mounts and not any(p == "/app" or p.startswith("/app/") for p in mounts),
                "앱 경로가 추가 마운트로 덮였습니다.")


def pinned(app):
    pin = app / "baked.sha256"
    require(_regular(pin, protected=True).st_size == 64, "이미지에 고정된 해시 길이가 다릅니다.")
    value = pin.read_text(encoding="ascii")
    require(_sha(value), "이미지에 고정된 빌더 해시가 잘못되었습니다.")
    return value


def export(work, dest, identity, records):
    """빈 컴파일 작업장에 직접 생성한 계획만 새 디렉터리로 공개한다. 기존 결과를 덮지 않는다."""
    _dir(dest)
    require(dest.stat().st_uid == os.getuid() and not dest.stat().st_mode & 0o077 and not any(dest.iterdir()),
            "빌드 출력은 비어 있는 전용 디렉터리여야 합니다.")
    names = _verify_plans(work, records, manifest=False)
    data = dict(schema=1, identity=identity, plans=records)
    raw = canonical(data)
    pin = hashlib.sha256(raw).hexdigest()
    # 해시는 빌더가 확인한 바이트로 먼저 계산한다. 출력 디렉터리에는 신뢰의 기준을 두지 않는다.
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp) / "baked"
        folder.mkdir()
        for name in names.values():
            out = folder / name
            with (work / name).open("rb") as src, out.open("xb") as fp:
                shutil.copyfileobj(src, fp, 1024 * 1024)
            out.chmod(0o444)
        (folder / MANIFEST).write_bytes(raw)
        (folder / MANIFEST).chmod(0o444)
        folder.chmod(0o755)
        verify(folder, pin, protected=False)
        require({p.name for p in dest.iterdir()} == {Path(tmp).name}, "빌드 도중 출력 디렉터리가 변경됐습니다.")
        folder.rename(dest / "baked")
    return pin
