"""이미지에 고정한 엔진으로 먼저 기동하고, 준비되기 전에 실패하면 새 빌드 서비스로 한 번만 넘어간다.

고정 엔진은 빌드한 L4와 같은 GPU, 같은 TensorRT에서만 열린다. 배포 환경에서 엔진을 열지 못해도
컨테이너가 재시작만 되풀이하지 않도록 같은 이미지의 새 빌드 경로를 별도 프로세스로 시작한다.
이 프로세스는 GPU 모듈을 불러오지 않는다. 실패한 프로세스가 완전히 끝난 뒤에만 다음 프로세스를 띄운다.
"""
import signal
import subprocess
import sys
import time
import urllib.request


BAKED = [sys.executable, "-s", "-B", "baked_service.py", "--serve"]
FRESH = [sys.executable, "-B", "dual_service.py"]
URL = "http://127.0.0.1:8080/health"
# 고정 엔진 4개의 대조·로드·예열에 허용하는 시간. 넘기면 멈춘 것으로 보고 새 빌드로 넘어간다.
# 정상인데 느린 기동을 끊으면 수 분짜리 새 빌드로 바뀌므로, 예상 기동 시간의 여러 배로 넉넉히 둔다.
READY_LIMIT_S = 300
STOP_WAIT_S = 20


def say(*words):
    print("기동 관리:", *words, flush=True)


def healthy(url=URL):
    """리스너는 예열이 끝난 뒤에만 열린다. 200을 한 번 받으면 고정 엔진 경로가 준비된 것이다."""
    try:
        with urllib.request.urlopen(url, timeout=2) as reply:
            return reply.status == 200
    except OSError:
        return False


def stop(child, wait=STOP_WAIT_S):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    return child.returncode


def status(code):
    # 신호로 끝난 프로세스는 셸과 같은 종료 코드로 알린다.
    return code if code >= 0 else 128 - code


def run(start=subprocess.Popen, probe=healthy, clock=time.monotonic, sleep=time.sleep, limit=READY_LIMIT_S):
    state = dict(child=None, stopping=False, missed=None)

    def forward(signum, _frame):
        # 종료 요청은 실제 서비스 프로세스가 처리한다. 종료 중에는 새 빌드로 넘어가지 않는다.
        state["stopping"] = True
        child = state["child"]
        if child is not None and child.poll() is None:
            child.send_signal(signum)
        else:
            # 넘길 프로세스가 없다. 지금 띄우는 중일 수 있으므로 기억해 두었다가 띄운 직후에 넘긴다.
            state["missed"] = signum

    def launch(command):
        child = state["child"] = start(command)
        signum, state["missed"] = state["missed"], None
        if signum is not None and child.poll() is None:
            child.send_signal(signum)
        return child

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, forward)

    began = clock()
    child = launch(BAKED)
    ready = False
    while child.poll() is None and not state["stopping"]:
        if probe():
            ready = True
            break
        if clock() - began >= limit:
            break
        sleep(1)
    if ready:
        say("고정 엔진으로 준비 완료,", round(clock() - began, 1), "초")
        return status(child.wait())
    if state["stopping"]:
        return status(child.wait())
    code = child.poll()
    if code is None:
        say("고정 엔진 경로가", limit, "초 안에 준비되지 않아 중지한다")
        code = stop(child)
    if state["stopping"]:
        return status(code)
    say("고정 엔진 경로 종료 코드", code, "- 같은 이미지의 새 빌드 서비스로 넘어간다")
    child = launch(FRESH)
    return status(child.wait())


if __name__ == "__main__":
    raise SystemExit(run())
