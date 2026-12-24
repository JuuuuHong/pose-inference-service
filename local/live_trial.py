"""격리된 1대의 L4에서 실제 서비스와 HTTP 부하 도구를 서로 다른 컨테이너로 실행한다."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess as sp
import tempfile
import time


HERE = Path(__file__).resolve().parent
IMAGE = "motiphysio-trt-dual:local"
DOCKER = ("sudo", "-n", "docker")
MEMORY = 12 * 2**30
CPUS = 3
LIMIT = 20_000_000_000
COMMAND = ["python", "-B", "dual_service.py"]
COMMON = ("--pull=never", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges")
MOUNT = "/tmp:rw,nosuid,nodev,size=2048m"
CONTAINER = "pose-l4-local"


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def docker(*args, stdin=None, timeout=40):
    result = sp.run([*DOCKER, *args], check=True, text=True, input=stdin,
                    stdout=sp.PIPE, timeout=timeout)
    return result.stdout.strip()


def inspect_image(data):
    raw, = json.loads(docker("image", "inspect", IMAGE))
    image = raw["Id"]
    cfg = raw["Config"]
    check(re.fullmatch("sha256:[a-f0-9]{64}", image)
          and raw["Os"] == "linux" and raw["Architecture"] == "amd64"
          and 0 < raw["Size"] <= LIMIT and cfg["User"] == "10001:10001"
          and cfg["WorkingDir"] == "/app" and not cfg.get("Entrypoint") and cfg["Cmd"] == COMMAND,
          "서버 이미지 크기·구조·기본 명령 불일치")
    # 태그의 내용이 바뀌어도 실제로 확인한 ID로만 컨테이너를 만든다.
    receipt = json.loads(docker("run", "--rm", "-i", "--network=none", *COMMON, "--tmpfs", MOUNT,
                                image, "python", "-B", "-c", (HERE / "check_image.py").read_text(),
                                stdin=json.dumps(data), timeout=110))
    check(receipt == dict(group="trt-dual", files=len(data["files"]), cases=len(data["cases"]),
                          checked_sha256=fingerprint(data)), "이미지 내부 파일이나 구성 검사 실패")
    return dict(image=image, bytes=raw["Size"], receipt=receipt)


def service_args(image, profile, policy):
    return ["run", "--detach", "--name", CONTAINER, "--network=none", *COMMON,
            "--gpus=all", "--init", "--user", "10001:10001", "--cpus", str(CPUS),
            "--memory", str(MEMORY), "--memory-swap", str(MEMORY), "--shm-size", "1024m",
            "--tmpfs", MOUNT, "-e", "DUAL_PROFILE=" + profile, "-e", "DUAL_POLICY=" + policy, image]


def probe_args(image, container_id, client, out, start, seconds):
    # 네트워크는 추론 컨테이너와 루프백만 공유한다. 입력은 읽기 전용, 측정 결과만 별도 디렉터리에 쓴다.
    return ["run", "--rm", "--network", "container:" + container_id, *COMMON,
            "--user", f"{os.getuid()}:{os.getgid()}", "--memory", "2g", "--workdir", "/probe",
            "--mount", f"type=bind,src={client},dst=/probe,readonly",
            "--mount", f"type=bind,src={out},dst=/raw",
            "-e", "NVIDIA_VISIBLE_DEVICES=void", image, "python", "-B", "live_http.py",
            "--start-ns", str(start), "--sample", "sample", "--out", "/raw", "--deadline-s", str(seconds)]


def configured(raw, image, manifest):
    """실행 중인 인스턴스에 실제 적용된 값만 읽는다. 전체 환경 변수는 보관하지 않는다."""
    host, cfg = raw["HostConfig"], raw["Config"]
    env = dict(v.split("=", 1) for v in cfg["Env"] if "=" in v)
    devices = host.get("DeviceRequests") or []
    tmp = host.get("Tmpfs", {}).get("/tmp", "").split(",")
    check(raw["Image"] == image and cfg.get("User") == "10001:10001" and not cfg.get("Entrypoint")
          and cfg["Cmd"] == COMMAND and cfg["WorkingDir"] == "/app"
          and host["NetworkMode"] == "none" and not host["Privileged"]
          and host["ReadonlyRootfs"] is True and host["Init"] is True
          and [s.upper() for s in host["CapDrop"]] == ["ALL"]
          and host["NanoCpus"] == CPUS * 10**9 and host["Memory"] == MEMORY
          and host["MemorySwap"] == MEMORY and host["ShmSize"] == 2**30
          and set(tmp) == set(MOUNT.split(":")[1].split(","))
          and not host.get("Binds") and not host.get("PortBindings") and not host.get("CapAdd")
          and len(devices) == 1 and devices[0]["Count"] == -1
          and ["gpu"] in devices[0]["Capabilities"]
          and env.get("DUAL_PROFILE") == manifest["profile"] and env.get("DUAL_POLICY") == manifest["policy"]
          and env.get("NVIDIA_TF32_OVERRIDE") == "0", "컨테이너 실행 옵션이 실험 조건과 다릅니다.")
    state = raw["State"]
    return dict(running=state["Running"], oom=state["OOMKilled"], exit_code=state["ExitCode"],
                cpus=CPUS, memory_bytes=host["Memory"], shm_bytes=host["ShmSize"],
                tmpfs=sorted(tmp), network=host["NetworkMode"], user=cfg["User"],
                readonly=host["ReadonlyRootfs"], privileged=host["Privileged"], all_caps_dropped=True)


def record(out, name, data):
    path = out / name
    check(not path.exists() and not path.is_symlink(), "측정 근거가 이미 있습니다.")
    with tempfile.NamedTemporaryFile(dir=out) as f:
        f.write(gzip.compress(json.dumps(data, sort_keys=True, allow_nan=False).encode()))
        f.flush()
        os.link(f.name, path)


def finish(container_id):
    # 생성에 성공하고 식별자를 확인한 이번 컨테이너만 종료한다.
    sp.run([*DOCKER, "logs", "--tail", "15", container_id], timeout=15)
    began = time.monotonic()
    # 서버는 종료 신호 뒤 12초 동안 요청을 받고 끝난다. ECS의 기본 정지 제한과 같은 30초를 준다.
    docker("stop", "--time", "30", container_id, timeout=50)
    # 그렇게 끝났는지 볼 수 있게 걸린 시간과 종료 코드, 마지막 로그를 남긴다. 측정의 성패 판정에는 쓰지 않는다.
    # 참고용 기록이므로 조회가 멈추거나 실패해도 측정 결과를 바꾸지 않고 컨테이너 삭제로 넘어간다.
    print("컨테이너 정지", round(time.monotonic() - began, 1), "초", flush=True)
    for query in (("inspect", "--type=container", "--format", "컨테이너 종료 코드 {{.State.ExitCode}}"),
                  ("logs", "--tail", "4")):
        try:
            sp.run([*DOCKER, *query, container_id], timeout=15)
        except (sp.SubprocessError, OSError) as error:
            print("컨테이너 종료 기록 조회 실패", query[0], type(error).__name__, flush=True)
    docker("container", "rm", container_id)


def run(manifest, checked, seconds):
    check(os.getuid() != 0 and type(seconds) is int and 820 <= seconds <= 1200, "제한 시간 또는 실행 계정을 확인하세요.")
    device = sp.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             text=True, timeout=10).strip()
    check(re.fullmatch(r"NVIDIA L4, [0-9.]+", device), "독립 L4 한 대가 필요합니다.")
    out = HERE / "out/L4"
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    raw = HERE / "out/probe"
    raw.mkdir(mode=0o700)
    state = dict(mode="L4_container", bundle=fingerprint(manifest), profile=manifest["profile"],
                 policy=manifest["policy"], device=device, deadline_s=seconds, **checked)
    record(out, "state.gz", state)
    print("컨테이너 기동 준비 완료", state["profile"], state["policy"], flush=True)
    args = service_args(checked["image"], state["profile"], state["policy"])
    start = time.monotonic_ns()
    container_id = docker(*args, timeout=90)
    check(re.fullmatch("[a-f0-9]{64}", container_id), "컨테이너 식별자 오류")
    try:
        def status():
            value, = json.loads(docker("inspect", "--type=container", container_id))
            return configured(value, checked["image"], manifest)
        first = status()
        check(first["running"] and not first["oom"], "서버가 기동 중 종료됐습니다.")
        cmd = probe_args(checked["image"], container_id, HERE / "client", raw, start, seconds)
        result = sp.run([*DOCKER, *cmd], timeout=seconds+15)
        last = status()
        summary = raw / "summary.gz"
        check(summary.is_file() and not summary.is_symlink(), "부하 검사 결과가 없습니다.")
        files = {}
        for item in sorted(raw.glob("*.gz")):
            check(not item.is_symlink() and item.is_file() and re.fullmatch(r"(?:[a-z]+\.json|startup|summary)\.gz", item.name),
                  "부하 검사 결과 이름 오류")
            files[item.name] = hashlib.sha256(item.read_bytes()).hexdigest()
            os.link(item, out / item.name)
        record(out, "host.gz", dict(state=state, files=files, first=first, last=last, client_code=result.returncode))
        print("부하 검사 원본 저장", len(files), result.returncode, flush=True)
        return result.returncode or int(not last["running"] or last["oom"])
    finally:
        finish(container_id)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--run", action="store_true")
    p.add_argument("--seconds", type=int, default=900)
    args = p.parse_args()
    verifier = runpy.run_path(str(HERE / "verify_bundle.py"))
    manifest = verifier["_verify"](HERE, verifier["NAMES"])
    checked = inspect_image(verifier["_read"](HERE / "image.json"))
    if args.inspect:
        print("이미지 크기·모델·구성 확인", checked["bytes"], checked["receipt"]["cases"])
        return 0
    return run(manifest, checked, args.seconds)


if __name__ == "__main__":
    raise SystemExit(main())
