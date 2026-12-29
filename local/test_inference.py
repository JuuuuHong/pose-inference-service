"""실제 서버 코드에 결정적인 테스트 모델을 주입하여 요청 분리와 역압을 검증한다."""
import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import asynccontextmanager, nullcontext
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from inference.server import ABORT_DELAY_S, DRAIN_S, Batcher, Job, create_app, serve


def predict(values):
    return [([[v, 1]] * 133, [[2, v, 3]] * 133) for v in values]


# 서비스 실행 함수(serve)로 서버를 띄운다. 인자는 종료 신호 뒤 요청을 받는 시간, 예열 시간, 추론 한 번의 시간(초)이다.
DRAIN_SERVER = """
import os
import socket
import sys
import time
import inference.server
from inference.server import create_app, serve

drain, warm, work = (float(value) for value in sys.argv[1:4])
# 시험에서만 종료 신호 뒤 기록 간격을 줄인다.
inference.server.DRAIN_REPORT_S = float(os.environ.get("DRAIN_REPORT_S", inference.server.DRAIN_REPORT_S))

def answer(images):
    time.sleep(work)
    return [([[1, 1]] * 133, [[2, 1, 3]] * 133) for _ in images]

app = create_app(answer, lambda raw: raw, batch_size=1, warmup=lambda: time.sleep(warm))
sock = socket.socket()
sock.bind(("127.0.0.1", 0))
sock.listen()
print(sock.getsockname()[1], flush=True)
serve(app, drain, sock=sock, print=None)
"""

# 컨테이너의 실제 구성대로 기동 관리 프로그램 아래에 위 서버를 둔다. 종료 신호는 기동 관리 프로그램이 받는다.
DRAIN_LAUNCHER = """
import subprocess
import sys
import urllib.request
sys.path.insert(0, "local")
import baked_launch

seen = {}

def start(command):
    child = subprocess.Popen([sys.executable, "-B", "-c", sys.argv[1], sys.argv[2], "0", "0"], text=True,
                             stdout=subprocess.PIPE)
    seen["port"] = int(child.stdout.readline())
    return child

def probe():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{seen['port']}/health", timeout=2) as reply:
            ready = reply.status == 200
    except OSError:
        return False
    if ready:
        print(seen["port"], flush=True)
    return ready

raise SystemExit(baked_launch.run(start=start, probe=probe))
"""


class InferenceTest(unittest.IsolatedAsyncioTestCase):
    def job(self, value):
        now = time.monotonic()
        return Job(value, now, now + 5, asyncio.get_running_loop().create_future())

    async def test_no_timer_for_isolated_request(self):
        batcher = Batcher(predict, batch_size=4, wait_ms=50)
        first = self.job(7)
        batcher.queue.put_nowait(first)
        with patch("inference.server.asyncio.wait_for", side_effect=AssertionError("불필요한 대기")):
            self.assertEqual(await batcher.collect(), [first])

    async def test_stages_overlap_but_each_model_has_one_worker(self):
        first_pose, next_det, release = threading.Event(), threading.Event(), threading.Event()
        seen = {"det": [], "pose": []}

        def detect(values):
            seen["det"].append((values[0], threading.get_ident()))
            if values == [2]:
                next_det.set()
            return [v + 5 for v in values]

        def pose(values):
            seen["pose"].append((values[0], threading.get_ident()))
            if values == [6]:
                first_pose.set()
                release.wait(3)
            return predict(values)

        b = Batcher(pose, detect=detect, batch_size=1)
        a, c = self.job(1), self.job(2)
        c.timings = {}
        async with asynccontextmanager(b.lifespan)(None):
            try:
                b.enqueue(a)
                self.assertTrue(await asyncio.to_thread(first_pose.wait, 2))
                began = b.started
                b.enqueue(c)
                self.assertTrue(await asyncio.to_thread(next_det.wait, 2))
                self.assertEqual(b.running, {a.reply, c.reply})
                self.assertEqual(len(b.inflight), 2)
                self.assertEqual(b.started, began)
                self.assertEqual(len(seen["pose"]), 1)
                self.assertTrue(b.healthy())
            finally:
                release.set()
            self.assertEqual(await asyncio.wait_for(asyncio.gather(a.reply, c.reply), 2), predict([6, 7]))
            self.assertGreaterEqual(c.timings["detector_wait"], 0)
            self.assertFalse(b.running or b.inflight or b.started)
            self.assertNotEqual(seen["det"][0][1], seen["pose"][0][1])
            for logs in seen.values():
                self.assertEqual(len({thread for _, thread in logs}), 1)

    async def test_second_detection_worker_starts_the_next_batch_early_and_keeps_answers_apart(self):
        """앞 배치의 검출이 끝나기 전에 다음 검출을 시작한다. 나중 것이 먼저 끝나거나 하나가 실패해도 답이 섞이지 않는다."""
        for failing in (False, True):
            with self.subTest(failing=failing):
                both, second = threading.Barrier(2), threading.Event()

                def detect(values):
                    both.wait(3)                            # 두 검출이 함께 돌아야 지나간다
                    if values == [1]:
                        second.wait(3)
                        if failing:
                            raise RuntimeError("검출 실패")
                    else:
                        second.set()
                    return [v + 5 for v in values]

                b = Batcher(predict, detect=detect, batch_size=1, pending_batches=2, detect_workers=2)
                jobs = [self.job(1), self.job(2)]
                async with asynccontextmanager(b.lifespan)(None):
                    with self.assertLogs(level="ERROR") if failing else nullcontext():
                        for job in jobs:
                            b.enqueue(job)
                        answers = await asyncio.wait_for(asyncio.gather(*(j.reply for j in jobs), return_exceptions=True), 5)
                self.assertEqual(answers[1], predict([7])[0])
                if failing:
                    self.assertEqual(answers[0].status, 503)
                else:
                    self.assertEqual(answers[0], predict([6])[0])
                self.assertFalse(b.running or b.inflight or b.det.sizes or b.pose.sizes)

    async def test_split_expiration_does_not_transfer_inputs_to_next_batch(self):
        entered, release = threading.Event(), threading.Event()
        poses = []

        def detect(values):
            entered.set()
            release.wait(3)
            return values

        def pose(values):
            poses.append(values)
            return predict(values)

        b = Batcher(pose, detect=detect, batch_size=2)
        a, c, d = (self.job(i) for i in (1, 2, 3))
        async with asynccontextmanager(b.lifespan)(None):
            try:
                b.enqueue(a)
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                a.reply.cancel()
                b.enqueue(c)
                b.enqueue(d)
            finally:
                release.set()
            self.assertEqual(await asyncio.wait_for(asyncio.gather(c.reply, d.reply), 2), predict([2, 3]))
            self.assertEqual(poses, [[2, 3]])
            self.assertEqual(b.stats["expired_after_detection"], 1)
            self.assertEqual(b.stats["cancelled_inflight"], 1)

    async def test_split_bad_detection_fails_closed_and_subsequent_calls_recover(self):
        b = Batcher(predict, detect=lambda values: [] if values == [1] else values, batch_size=1)
        async with asynccontextmanager(b.lifespan)(None):
            with self.assertLogs(level="ERROR"):
                for _ in range(3):
                    job = self.job(1)
                    b.enqueue(job)
                    with self.assertRaises(Exception) as caught:
                        await asyncio.wait_for(job.reply, 1)
                    self.assertEqual(caught.exception.status, 503)
            self.assertFalse(b.healthy())
            job = self.job(2)
            b.enqueue(job)
            self.assertEqual(await asyncio.wait_for(job.reply, 1), predict([2])[0])
            self.assertTrue(b.healthy())

    async def test_broken_engine_answers_batch_then_exits_once(self):
        state = dict(broken=False)
        exits = []

        def pose(values):
            if values == [1]:
                raise ValueError("값 거부")
            if values == [2]:
                state["broken"] = True
                raise RuntimeError("실행 실패")
            if state["broken"]:
                raise RuntimeError("재사용 불가")
            return predict(values)

        b = Batcher(pose, detect=lambda values: values, batch_size=1,
                    broken=lambda: state["broken"], abort=exits.append)
        async with asynccontextmanager(b.lifespan)(None):
            with self.assertLogs(level="ERROR"):
                # 엔진이 살아 있으면 그 배치만 503이고 프로세스와 상태 확인은 그대로다.
                for value in (1, 2, 3):
                    job = self.job(value)
                    b.enqueue(job)
                    with self.assertRaises(Exception) as caught:
                        await asyncio.wait_for(job.reply, 1)
                    self.assertEqual(caught.exception.status, 503)
                    if value == 1:
                        self.assertTrue(b.healthy())
                        self.assertFalse(b.stopping or exits)
                        job = self.job(4)
                        b.enqueue(job)
                        self.assertEqual(await asyncio.wait_for(job.reply, 1), predict([4])[0])
                    else:
                        # 응답을 먼저 채운 뒤 종료를 예약한다. 예약은 한 번뿐이다.
                        self.assertTrue(b.stopping)
                        self.assertFalse(b.healthy())
                        if value == 2:
                            # 응답이 나갈 시간을 준다. 지연 없이 바로 끝내면 여기서 드러난다.
                            await asyncio.sleep(ABORT_DELAY_S / 5)
                            self.assertEqual(exits, [])
                await asyncio.sleep(ABORT_DELAY_S + .2)
        self.assertEqual(exits, [70])

    def drain_server(self, drain, warm=0.0, work=0.0, report=None):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ) if report is None else dict(os.environ, DRAIN_REPORT_S=str(report))
        proc = subprocess.Popen([sys.executable, "-B", "-c", DRAIN_SERVER, str(drain), str(warm), str(work)],
                                cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)

        def close():
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            proc.stderr.close()

        self.addCleanup(close)
        return proc, int(proc.stdout.readline())

    @staticmethod
    def health_code(port):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
                return reply.status
        except urllib.error.HTTPError as error:
            return error.code
        except OSError:
            return None

    def wait_health(self, port, code, seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if self.health_code(port) == code:
                return
            time.sleep(.02)
        self.fail(f"/health가 {seconds}초 안에 {code}이 되지 않았습니다.")

    def test_sigterm_serves_requests_until_drain_ends(self):
        # 호스트가 종료될 때의 동작이다. 종료 신호 뒤에도 요청에 답하고 /health만 503이며 정한 시간 뒤 스스로 끝난다.
        proc, port = self.drain_server(1.5)
        self.wait_health(port, 200, 10)
        proc.send_signal(signal.SIGTERM)
        sent = time.monotonic()
        self.wait_health(port, 503, 1)
        request = urllib.request.Request(f"http://127.0.0.1:{port}/infer", data=b"\xff\xd8\x01",
                                         headers={"X-Request-Id": "request-1"}, method="POST")
        with urllib.request.urlopen(request, timeout=2) as reply:
            self.assertEqual(reply.status, 200)
            self.assertEqual(json.loads(reply.read())["request_id"], "request-1")
        self.assertEqual(proc.wait(timeout=6), 0)
        elapsed = time.monotonic() - sent
        self.assertGreaterEqual(elapsed, 1.4)
        self.assertLess(elapsed, 5)

    def test_sigterm_through_launcher_drains_then_reports_clean_exit(self):
        # 컨테이너에서는 기동 관리 프로그램이 신호를 받아 서비스에 넘긴다. 그 경로에서도 요청을 계속 받아야 한다.
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.Popen([sys.executable, "-B", "-c", DRAIN_LAUNCHER, DRAIN_SERVER, "1.5"], cwd=root,
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

        def close():
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()

        self.addCleanup(close)
        port = int(proc.stdout.readline())
        self.assertEqual(self.health_code(port), 200)
        proc.send_signal(signal.SIGTERM)
        sent = time.monotonic()
        self.wait_health(port, 503, 1)
        request = urllib.request.Request(f"http://127.0.0.1:{port}/infer", data=b"\xff\xd8\x01",
                                         headers={"X-Request-Id": "request-2"}, method="POST")
        with urllib.request.urlopen(request, timeout=2) as reply:
            self.assertEqual(json.loads(reply.read())["request_id"], "request-2")
        self.assertEqual(proc.wait(timeout=6), 0)
        self.assertGreaterEqual(time.monotonic() - sent, 1.4)

    def test_repeated_sigterm_does_not_shorten_drain(self):
        # 호스트가 종료될 때는 같은 신호가 여러 번 온다. 뒤에 온 신호가 요청을 받는 시간을 줄이면 안 된다.
        proc, port = self.drain_server(1.5)
        self.wait_health(port, 200, 10)
        proc.send_signal(signal.SIGTERM)
        sent = time.monotonic()
        for pause in (.1, .3):
            time.sleep(pause)
            proc.send_signal(signal.SIGTERM)
        request = urllib.request.Request(f"http://127.0.0.1:{port}/infer", data=b"\xff\xd8\x01",
                                         headers={"X-Request-Id": "request-4"}, method="POST")
        with urllib.request.urlopen(request, timeout=2) as reply:
            self.assertEqual(reply.status, 200)
        self.assertEqual(proc.wait(timeout=6), 0)
        self.assertGreaterEqual(time.monotonic() - sent, 1.4)

    def test_drain_reports_requests_received_after_signal(self):
        # 로드밸런서가 이 대상을 언제 뺐는지 로그로 볼 수 있어야 한다. 신호 뒤 받은 요청 수와 마지막 요청 시각을
        # 일정 간격으로, 그리고 끝날 때 한 번 더 남긴다. 상태 확인 요청은 세지 않는다.
        proc, port = self.drain_server(1.5, report=.5)
        self.wait_health(port, 200, 10)
        proc.send_signal(signal.SIGTERM)
        self.wait_health(port, 503, 1)
        for index in range(2):
            request = urllib.request.Request(f"http://127.0.0.1:{port}/infer", data=b"\xff\xd8\x01",
                                             headers={"X-Request-Id": f"late-{index}"}, method="POST")
            with urllib.request.urlopen(request, timeout=2) as reply:
                self.assertEqual(reply.status, 200)
        self.assertEqual(proc.wait(timeout=6), 0)
        lines = [line for line in proc.stderr.read().splitlines() if "종료 신호 뒤" in line]
        # 0.5초 간격이면 1.5초 동안 중간 기록이 두 번 이상, 끝날 때 한 번 남는다.
        self.assertGreaterEqual(len(lines), 3, lines)
        for line in lines:
            self.assertRegex(line, r"종료 신호 뒤 \d+\.\d초, 그동안 받은 요청 [0-2]건, 마지막 요청은 신호 뒤 \d+\.\d초")
        self.assertIn("그동안 받은 요청 2건", lines[-1])
        # 끝날 때의 기록은 정한 시간이 지난 뒤에 남는다.
        self.assertGreaterEqual(float(lines[-1].split("종료 신호 뒤 ")[1].split("초")[0]), 1.4)

    def test_sigint_without_drain_leaves_no_drain_report(self):
        # 종료 신호 없이 바로 정리로 넘어가면 종료 신호 뒤 기록은 남지 않는다.
        proc, port = self.drain_server(1.5, report=.5)
        self.wait_health(port, 200, 10)
        proc.send_signal(signal.SIGINT)
        self.assertEqual(proc.wait(timeout=6), 0)
        self.assertNotIn("종료 신호 뒤", proc.stderr.read())

    def test_sigterm_to_whole_group_through_launcher_still_drains(self):
        # 시스템이 컨테이너의 모든 프로세스에 신호를 보내면 서비스는 직접 한 번, 기동 관리 프로그램을 거쳐 한 번 더 받는다.
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.Popen([sys.executable, "-B", "-c", DRAIN_LAUNCHER, DRAIN_SERVER, "1.5"], cwd=root,
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                start_new_session=True)

        def close():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            proc.stdout.close()

        self.addCleanup(close)
        port = int(proc.stdout.readline())
        os.killpg(proc.pid, signal.SIGTERM)
        sent = time.monotonic()
        self.wait_health(port, 503, 1)
        request = urllib.request.Request(f"http://127.0.0.1:{port}/infer", data=b"\xff\xd8\x01",
                                         headers={"X-Request-Id": "request-5"}, method="POST")
        with urllib.request.urlopen(request, timeout=2) as reply:
            self.assertEqual(reply.status, 200)
        self.assertEqual(proc.wait(timeout=6), 0)
        self.assertGreaterEqual(time.monotonic() - sent, 1.4)

    def running_request(self, port):
        """추론이 오래 걸리는 요청 하나를 다른 스레드에서 보내고, 응답 상태를 담을 목록과 스레드를 돌려준다."""
        seen = []

        def post():
            request = urllib.request.Request(f"http://127.0.0.1:{port}/infer", data=b"\xff\xd8\x01",
                                             headers={"X-Request-Id": "request-3"}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=8) as reply:
                    seen.append(reply.status)
            except OSError as error:
                seen.append(repr(error))

        thread = threading.Thread(target=post)
        thread.start()
        self.addCleanup(thread.join)
        return seen, thread

    def test_signals_during_cleanup_do_not_cut_running_request(self):
        # 종료 정리는 처리 중인 요청이 끝나기를 기다린다. 그 사이에 신호가 더 오거나 예약해 둔 종료 시각이 와도
        # 정리가 끊기지 않고 요청이 200으로 끝나야 한다. 각 줄은 (요청을 받는 시간, 첫 신호, 간격, 둘째 신호)다.
        cases = (
            (1.0, signal.SIGTERM, 0.2, signal.SIGTERM),  # 반복된 종료 신호
            (0.4, signal.SIGTERM, 1.0, signal.SIGTERM),  # 정해진 시간이 지나 정리가 시작된 뒤에 온 종료 신호
            (1.0, signal.SIGTERM, 0.2, signal.SIGINT),   # 요청을 받는 중에 SIGINT로 정리가 시작되고 예약한 종료가 뒤따름
            (0.4, signal.SIGTERM, 1.0, signal.SIGINT),   # 정해진 시간이 지나 정리가 시작된 뒤에 온 SIGINT
            (0.5, signal.SIGINT, 0.2, signal.SIGTERM),   # SIGINT로 정리가 시작된 뒤에 온 종료 신호
            (0.5, signal.SIGINT, 0.2, signal.SIGINT),    # 반복된 SIGINT
        )
        for drain, first, gap, second in cases:
            with self.subTest(drain=drain, first=first.name, gap=gap, second=second.name):
                proc, port = self.drain_server(drain, work=2.0)
                self.wait_health(port, 200, 10)
                seen, thread = self.running_request(port)
                time.sleep(.3)
                proc.send_signal(first)
                time.sleep(gap)
                proc.send_signal(second)
                self.assertEqual(proc.wait(timeout=8), 0)
                thread.join()
                self.assertEqual(seen, [200])
                # 요청을 계속 받는다는 알림은 종료 신호로 대기를 시작할 때만 남는다. 정리 중에 온 신호는 버린다.
                self.assertEqual("종료 신호를 받아" in proc.stderr.read(), first is signal.SIGTERM)

    def test_sigterm_before_ready_exits_without_drain(self):
        # 예열 중에는 받을 요청이 없다. 실행 중인 예열 호출이 끝나면 정한 시간을 기다리지 않고 끝나야 한다.
        proc, _ = self.drain_server(25, warm=1.0)
        time.sleep(.4)
        sent = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        self.assertIn(proc.wait(timeout=5), (0, -signal.SIGTERM))
        self.assertLess(time.monotonic() - sent, 4)

    def test_zero_drain_exits_at_once_and_bounds_are_checked(self):
        proc, port = self.drain_server(0)
        self.wait_health(port, 200, 10)
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=3), 0)
        app = create_app(predict, lambda raw: raw)
        for bad in (-1, 31, "12", True):
            with self.assertRaises(ValueError):
                serve(app, bad)
        # 기본값은 ALB가 이 대상을 빼기까지 실제로 걸린 시간보다 넉넉히 길어야 한다. 첫 실제 측정에서 11~13초가
        # 걸렸고, 상태 확인 설정(5초 간격, 연속 2회)으로 계산한 10초에 맞춘 12초로는 모자랐다. 확인 간격 한 번만큼 더 둔다.
        self.assertGreaterEqual(DRAIN_S, 13 + 5)

    async def test_create_app_leaves_process_signal_handling_alone(self):
        # 측정 도구와 시험은 앱을 자기 프로세스 안에서 띄운다. 앱을 만들고 시작하는 것만으로는 그 프로세스의
        # 종료 신호 처리가 바뀌지 않아야 한다. 신호 처리는 serve로 실행할 때만 건다.
        before = signal.getsignal(signal.SIGTERM)
        runner = web.AppRunner(create_app(predict, lambda raw: raw), handle_signals=False)
        await runner.setup()
        try:
            self.assertIs(signal.getsignal(signal.SIGTERM), before)
        finally:
            await runner.cleanup()
        self.assertIs(signal.getsignal(signal.SIGTERM), before)

    def test_service_entry_points_run_through_serve(self):
        # 제출 이미지가 실행하는 서비스(fused_service)와 예전 이미지의 두 서비스, 기본 서버는 모두 serve로 실행해야
        # 종료 신호 처리가 걸린다.
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for name, direct in (("inference/server.py", 1), ("local/fused_service.py", 0), ("local/dual_service.py", 0),
                             ("local/baked_service.py", 0)):
            with open(os.path.join(root, name), encoding="utf-8") as source:
                text = source.read()
            # web.run_app을 직접 부르는 곳은 serve 안의 한 곳뿐이어야 한다.
            self.assertEqual(text.count("run_app("), direct, name)
            self.assertRegex(text, r"\n    +(dual\.)?serve\(", name)

    def test_broken_engine_process_sends_503_before_exit_code(self):
        # 주입한 종료 함수가 아닌 기본 경로를 본다. 응답이 나간 뒤에 프로세스가 끝나야 한다.
        script = """
import asyncio
from aiohttp import web
from inference.server import create_app

def fail(images):
    raise RuntimeError("실행 실패")

async def main():
    app = create_app(fail, lambda raw: raw, broken=lambda: True, batch_size=1)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    print(site._server.sockets[0].getsockname()[1], flush=True)
    await asyncio.Event().wait()

asyncio.run(main())
"""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.Popen([sys.executable, "-B", "-c", script], cwd=root, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            port = int(proc.stdout.readline())
            request = urllib.request.Request(f"http://127.0.0.1:{port}/infer", data=b"\xff\xd8\x01",
                                             headers={"X-Request-Id": "request-1"}, method="POST")
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=5)
            self.assertEqual(caught.exception.code, 503)
            self.assertEqual(proc.wait(timeout=5), 70)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()

    def test_engine_checks_must_be_callable(self):
        for bad in (dict(broken=1), dict(abort="exit")):
            with self.assertRaises(ValueError):
                Batcher(predict, **bad)
        self.assertIs(Batcher(predict).abort, os._exit)

    def test_detection_workers_are_one_or_two(self):
        for bad in (dict(detect_workers=0), dict(detect_workers=3), dict(detect_workers=True)):
            with self.assertRaises(ValueError):
                Batcher(predict, detect=predict, **bad)
        with self.assertRaises(ValueError):
            Batcher(predict, detect_workers=2)

    def test_split_requires_two_batch_slots(self):
        with self.assertRaises(ValueError):
            Batcher(predict, detect=predict, pending_batches=0)
        with self.assertRaises(ValueError):
            Batcher(predict, detect=1)

    def test_overload_wait_config(self):
        for kw in (dict(overload_wait_ms=51), dict(overload_window_ms=0),
                   dict(overload_wait_ms=5, pending_batches=1), dict(overload_wait_ms=5, adaptive_wait=False)):
            with self.assertRaises(ValueError):
                Batcher(predict, **dict({"pending_batches": 0}, **kw))

    async def test_overload_wait_uses_free_time_and_respects_deadline_and_window(self):
        batcher = Batcher(predict, batch_size=2, pending_batches=0, overload_wait_ms=35)
        now = time.monotonic()
        batcher.last_overload = now
        old = self.job(1)
        old.queued -= .5
        old.deadline = now + .02
        batcher.enqueue(old)
        limits = []

        async def expire(coro, left):
            coro.close()
            limits.append(left)
            raise asyncio.TimeoutError

        with patch("inference.server.time", **{"monotonic.return_value": now}), \
                patch("inference.server.asyncio.wait_for", side_effect=expire):
            self.assertEqual(await batcher.collect(), [old])
            self.assertAlmostEqual(limits[0], .02)
            batcher.last_overload = now - .2
            single = self.job(2)
            batcher.enqueue(single)
            self.assertEqual(await batcher.collect(), [single])
            self.assertEqual(len(limits), 1)
        self.assertEqual(batcher.stats["overload_batches"], 1)

    async def test_http_overload_reopens_slots_for_next_batch_only(self):
        entered, release = threading.Event(), threading.Event()
        ready = asyncio.Event()
        groups = []
        enqueue = Batcher.enqueue

        def observe(batcher, job):
            enqueue(batcher, job)
            if job.image == 2:
                ready.set()

        def predict_block(values):
            groups.append(values)
            if len(groups) == 1:
                entered.set()
                release.wait(2)
            return predict(values)

        await self.serve(predict_block, batch_size=2, pending_batches=0, overload_wait_ms=50, wait_ms=0)
        first = asyncio.create_task(self.send(1))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            with patch.object(Batcher, "enqueue", observe):
                queued = asyncio.create_task(self.send(2))
                await asyncio.wait_for(ready.wait(), 1)
            self.assertEqual((await self.send(3)).status, 503)
        finally:
            release.set()
        self.assertEqual((await first).status, 200)
        self.assertEqual((await self.send(4)).status, 200)
        self.assertEqual((await queued).status, 200)
        self.assertEqual((await self.send(5)).status, 200)
        self.assertEqual(groups, [[1], [2, 4], [5]])

    async def test_pending_decode_joins_batch(self):
        batcher = Batcher(predict, batch_size=2, wait_ms=50)
        a, b = self.job(1), self.job(2)
        batcher.queue.put_nowait(a)
        batcher.preparing = 1
        asyncio.get_running_loop().call_soon(batcher.queue.put_nowait, b)
        self.assertEqual(await batcher.collect(), [a, b])

    async def test_burst_keeps_original_wait_window(self):
        batcher = Batcher(predict, batch_size=4, wait_ms=50)
        jobs = [self.job(i) for i in range(4)]
        for job in jobs[:3]:
            batcher.queue.put_nowait(job)
        asyncio.get_running_loop().call_soon(batcher.queue.put_nowait, jobs[-1])
        self.assertEqual(await batcher.collect(), jobs)

    async def test_stale_requests_do_not_consume_batch_slots(self):
        batcher = Batcher(predict, batch_size=2)
        old, a, gone, b = [self.job(i) for i in range(4)]
        old.deadline = time.monotonic() - 1
        gone.reply.cancel()
        for job in (old, a, gone, b):
            batcher.queue.put_nowait(job)
        self.assertEqual(await batcher.collect(), [a, b])
        self.assertEqual(batcher.stats["queue_expired"], 2)

    async def test_batch_metrics_include_queue_time_and_cancelled_slots(self):
        started, release = threading.Event(), threading.Event()

        def busy(values):
            started.set()
            release.wait(2)
            return predict(values)

        batcher = Batcher(busy, batch_size=2)
        a, b = self.job(1), self.job(2)
        a.queued -= .125
        b.queued -= .025
        async with asynccontextmanager(batcher.lifespan)(None):
            batcher.enqueue(a)
            batcher.enqueue(b)
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 1))
                a.reply.cancel()
                self.assertEqual(batcher.running, {a.reply, b.reply})
            finally:
                release.set()
            self.assertEqual(await asyncio.wait_for(b.reply, 1), predict([2])[0])
            self.assertFalse(batcher.running)
            self.assertEqual(batcher.stats["inference_inputs"], 2)
            self.assertEqual(batcher.stats["batch_2"], 1)
            self.assertEqual(batcher.stats["batch_2_ms"], batcher.stats["inference_ms"])
            self.assertGreaterEqual(batcher.stats["queue_us"], 150000)
            self.assertEqual(batcher.stats["cancelled_inflight"], 1)

    async def test_full_queue_reclaims_cancelled_and_expired_without_reordering(self):
        batcher = Batcher(predict, batch_size=4, pending_batches=0, wait_ms=0)
        a, old, b, gone, c, d = [self.job(i) for i in range(6)]
        for job in (a, old, b, gone):
            batcher.enqueue(job)
        old.deadline = time.monotonic() - 1
        gone.reply.cancel()
        batcher.enqueue(c)
        batcher.enqueue(d)
        self.assertEqual(batcher.stats["queue_expired"], 2)
        with self.assertRaises(asyncio.QueueFull):
            batcher.enqueue(self.job(7))
        self.assertEqual(await batcher.collect(), [a, b, c, d])

    async def serve(self, model=predict, **settings):
        app = create_app(model, lambda raw: raw[-1] if len(raw) > 2 else None, **settings)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def send(self, number):
        return await self.client.post("/infer", data=b"\xff\xd8" + bytes([number]),
                                      headers={"X-Request-Id": f"request-{number}"})

    async def test_batch_and_identity(self):
        batches = []

        def track(values):
            batches.append(len(values))
            return predict(values)

        await self.serve(track, batch_size=4, wait_ms=50)
        for _ in range(2):
            replies = await asyncio.gather(*(self.send(i) for i in range(4)))
            for i, response in enumerate(replies):
                self.assertEqual(response.status, 200)
                payload = await response.json()
                self.assertEqual(payload["request_id"], f"request-{i}")
                self.assertEqual(payload["keypoints_2d"], [[i, 1]] * 133)
                self.assertEqual(payload["keypoints_3d"], [[2, i, 3]] * 133)
        self.assertEqual(batches, [4, 4])

    async def test_reject_bad_input(self):
        await self.serve()
        self.assertEqual((await self.client.post("/infer", data=b"test")).status, 400)
        for raw in [b"test", b"\xff\xd8"]:
            resp = await self.client.post("/infer", headers={"X-Request-Id": "a"}, data=raw)
            self.assertEqual(resp.status, 400)
        self.assertEqual((await self.send(2)).status, 200)

    async def test_backpressure_keeps_health_responsive(self):
        blocked, release = threading.Event(), threading.Event()

        def slow(values):
            blocked.set()
            release.wait(2)
            return predict(values)

        await self.serve(slow, batch_size=1)
        calls = [asyncio.create_task(self.send(i)) for i in range(2)]
        try:
            self.assertTrue(await asyncio.to_thread(blocked.wait, 1))
            health = await asyncio.wait_for(self.client.get("/health"), 1)
            self.assertEqual(health.status, 200)
            rejected = await asyncio.wait_for(self.send(3), 1)
            self.assertEqual(rejected.status, 503)
            self.assertEqual(await rejected.read(), b"")
        finally:
            release.set()
        self.assertEqual([r.status for r in await asyncio.gather(*calls)], [200, 200])

    async def test_mismatched_output_does_not_cross_requests(self):
        await self.serve(lambda imgs: [] if imgs[0] == 1 else predict(imgs))
        with self.assertLogs(level="ERROR"):
            self.assertEqual((await self.send(1)).status, 503)
        self.assertEqual((await self.send(2)).status, 200)

    async def test_deadline_discards_expired_jobs(self):
        seen, release, entered = [], threading.Event(), threading.Event()

        def slow(values):
            seen.extend(values)
            entered.set()
            release.wait(5)
            return predict(values)

        await self.serve(slow, batch_size=1, timeout=.25)
        first = asyncio.create_task(self.send(1))
        try:
            # HTTP 제한은 본문을 읽기 전에, 건강 상태 제한은 추론을 시작한 뒤에 시작된다.
            # 두 번째 요청을 모델 진입 후에 보내서 응답 만료 때 두 제한이 모두 지나게 한다.
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            responses = await asyncio.gather(first, self.send(2))
            self.assertEqual([r.status for r in responses], [504, 504])
            self.assertEqual((await self.client.get("/health")).status, 503)
        finally:
            release.set()
        self.assertEqual((await self.send(3)).status, 200)
        self.assertEqual(seen, [1, 3])

    async def test_no_extra_batch_while_busy(self):
        entered, release = threading.Event(), threading.Event()

        def busy(values):
            entered.set()
            release.wait(2)
            return predict(values)

        await self.serve(busy, batch_size=1, pending_batches=0)
        active = asyncio.create_task(self.send(42))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            self.assertEqual((await self.send(7)).status, 503)
        finally:
            release.set()
        self.assertEqual((await active).status, 200)

    async def test_timeout_does_not_release_busy_model_slot(self):
        entered, release = threading.Event(), threading.Event()
        seen = []

        def busy(values):
            seen.extend(values)
            entered.set()
            release.wait(2)
            return predict(values)

        await self.serve(busy, batch_size=1, pending_batches=0, timeout=.1)
        first = asyncio.create_task(self.send(1))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            self.assertEqual((await first).status, 504)
            self.assertEqual((await self.send(2)).status, 503)
        finally:
            release.set()

        # 모델의 완료 통지가 이벤트 루프에 도착한 뒤 즉시 정상으로 돌아와야 한다.
        async def wait_healthy():
            while (await self.client.get("/health")).status != 200:
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_healthy(), 1)
        self.assertEqual((await self.send(3)).status, 200)
        self.assertEqual(seen, [1, 3])
