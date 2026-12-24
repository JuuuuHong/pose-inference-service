"""현재 로컬 서비스 이미지의 기본 실행 명령으로 연습 JPEG 한 장을 검증한다."""
import argparse
import json
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path


IMAGE = "motiphysio-service:local"
ORT_IMAGE = "motiphysio-ort:local"
ORT_CUDA_IMAGE = "motiphysio-ort-cuda:local"
SEED = 233
STARTUP_SECONDS = 180
ORT_ENV = ("ORT_BACKEND=cpu", "ORT_THREADS=6", "BATCH_SIZE=4", "OMP_WAIT_POLICY=PASSIVE", "KMP_BLOCKTIME=0")
ENV = ("DEVICE=cpu", "PRECISION=fp32", "MODEL_PROFILE=direct", "BATCH_PIXELS=1",
       "DETECTION_PREFETCH=1", "BATCH_SIZE=4", "OMP_NUM_THREADS=8", "MKL_NUM_THREADS=8",
       "OMP_WAIT_POLICY=PASSIVE", "KMP_BLOCKTIME=0")

# 컨테이너에는 정답이나 소스를 복사하지 않는다. 내부 루프백으로만 요청을 보낸다.
PROBE = """
import asyncio
import json
import sys
import time
import aiohttp

async def probe():
    rid, startup, limit = sys.argv[1:]
    body = sys.stdin.buffer.read()
    base = "http://127.0.0.1:8080"
    started = time.monotonic()
    status = 0
    async with aiohttp.ClientSession() as client:
        while time.monotonic() - started < float(startup):
            try:
                async with client.get(base + "/health", timeout=aiohttp.ClientTimeout(total=2),
                                      allow_redirects=False) as response:
                    status = response.status
                    await response.read()
                    if status == 200:
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(.25)
        else:
            return dict(health_status=status, error="준비 시간 초과")
        ready = time.monotonic()
        result = dict(health_status=status, health_seconds=round(ready - started, 3))
        timeout = aiohttp.ClientTimeout(total=float(limit), ceil_threshold=float(limit) + 1)
        headers = {"X-Request-Id": rid, "Content-Type": "image/jpeg"}
        try:
            async with client.post(base + "/infer", data=body, headers=headers, timeout=timeout,
                                   allow_redirects=False) as response:
                raw = await response.read()
                result.update(status=response.status, body=raw.decode("utf8", "replace"))
        except (asyncio.TimeoutError, aiohttp.ClientError) as exc:
            result.update(status=0, error=type(exc).__name__)
        result["latency_ms"] = (time.monotonic() - ready) * 1000
        return result

print(json.dumps(asyncio.run(probe())))
"""


def docker(*args, timeout, body=None):
    result = subprocess.run(["docker", *args], input=body, capture_output=True, timeout=timeout)
    if result.returncode:
        error = result.stderr.decode("utf8", "replace").strip()
        raise RuntimeError(error[-1000:] or f"docker {args[0]} 실패")
    return result.stdout.decode().strip()


def stop(container):
    # 생성 직후 중단된 컨테이너는 시작하지 않아 --rm 정리가 동작하지 않을 수 있다.
    def present():
        return docker("ps", "-aq", "--no-trunc", "--filter", f"id={container}", timeout=12) == container

    try:
        docker("stop", "-t", "3", container, timeout=12)
    except (RuntimeError, subprocess.TimeoutExpired):
        pass
    # --rm이 정리를 시작했으면 강제 삭제와 경합하지 않도록 먼저 확인한다.
    for _ in range(5):
        if not present():
            return
        time.sleep(.1)
    try:
        docker("rm", "-f", container, timeout=12)
    except RuntimeError as exc:
        if "No such container" not in str(exc) and "already in progress" not in str(exc):
            raise
    for _ in range(20):
        if not present():
            return
        time.sleep(.15)
    raise RuntimeError("임시 검사 컨테이너가 남아 있습니다.")


def probe_container(cidfile, label):
    # docker run이 ID 파일을 쓰기 전에 종료돼도 이번 검사에 붙인 고유 라벨로만 찾는다.
    value = cidfile.read_text().strip() if cidfile.exists() else ""
    if not re.fullmatch("[0-9a-f]{64}", value):
        value = docker("ps", "-aq", "--no-trunc", "--filter", f"label={label}", timeout=12)
    if value and not re.fullmatch("[0-9a-f]{64}", value):
        raise RuntimeError("임시 컨테이너를 하나로 특정할 수 없습니다.")
    return value


def check(report, *, ort=False, cuda_image=False, separate=False):
    from practice_loadtool_v1.loadtool import TIMEOUT_SEC, check_answer, load_answers, with_random_comment

    if (cuda_image or separate) and not ort:
        raise ValueError("CUDA 전용 이미지와 단계 분리 검사는 ONNX 서비스에서만 지원합니다.")
    image = (ORT_CUDA_IMAGE if cuda_image else ORT_IMAGE) if ort else IMAGE

    data = Path(__file__).resolve().parent / "data"
    items, tolerance = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if len(items) != 1000:
        raise ValueError("연습 사진과 정답 1,000쌍이 필요합니다.")
    random.Random(SEED).shuffle(items)
    path, expected = items[0]
    body = with_random_comment(path.read_bytes())
    rid = uuid.uuid4().hex
    label = f"motiphysio.probe={rid}"
    with tempfile.TemporaryDirectory() as tmp:
        cidfile = Path(tmp) / "service.cid"
        try:
            env = ORT_ENV if ort else ENV
            if separate:
                env = (*env, "ORT_PIPELINE=1")
            docker("run", "--rm", "--detach", "--cidfile", str(cidfile), "--label", label,
                   "--pull", "never", "--network", "none", "--platform", "linux/amd64",
                   "--read-only", "--cap-drop", "ALL", "--tmpfs", "/tmp:rw,nosuid,nodev,size=2g",
                   "--shm-size", "1g", *(v for item in env for v in ("-e", item)),
                   # 첫 실행에서는 Linux 이미지 계층을 풀고 나서야 컨테이너 ID가 발급된다.
                   image, timeout=180 if ort else 45)
            container = cidfile.read_text().strip()
            if not re.fullmatch("[0-9a-f]{64}", container):
                raise RuntimeError("임시 컨테이너 ID 확인 실패")
            result = docker("exec", "-i", container, "python", "-c", PROBE, rid,
                            str(STARTUP_SECONDS), str(TIMEOUT_SEC), timeout=STARTUP_SECONDS + TIMEOUT_SEC + 15,
                            body=body)
            result = json.loads(result)
            raw = result.pop("body", "")
            report.update(result)
            if result.get("status") != 200:
                return
            answer = json.loads(raw)
            report["request_id_ok"] = isinstance(answer, dict) and answer.get("request_id") == rid
            report["within_deadline"] = result["latency_ms"] <= TIMEOUT_SEC * 1000
            if report["request_id_ok"]:
                outcome, detail = check_answer(answer, expected, tolerance)
                report.update(answer=outcome, detail=detail, ok=outcome == "ok" and report["within_deadline"])
        finally:
            container = probe_container(cidfile, label)
            if container:
                report["cleaned"] = False
                stop(container)
                report["cleaned"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ort", action="store_true", help="ONNX 전용 이미지를 CPU 모드로 확인")
    parser.add_argument("--cuda-image", action="store_true", help="TensorRT 없는 ONNX 이미지에서 CPU로 검사")
    parser.add_argument("--separate", action="store_true", help="검출과 관절 워커 분리")
    args = parser.parse_args()
    ort = args.ort or args.cuda_image
    if args.separate and not ort:
        parser.error("--separate에는 --ort 또는 --cuda-image가 필요합니다.")
    image = (ORT_CUDA_IMAGE if args.cuda_image else ORT_IMAGE) if ort else IMAGE
    report = dict(image=image, seed=SEED, ok=False, separate_stages=args.separate)
    started = time.monotonic()
    try:
        check(report, ort=ort, cuda_image=args.cuda_image, separate=args.separate)
    except subprocess.TimeoutExpired as exc:
        report.update(ok=False, error=f"docker {exc.cmd[1]} 시간 초과")
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        report.update(ok=False, error=str(exc) or type(exc).__name__)
    report["elapsed_s"] = round(time.monotonic() - started, 3)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(main())
