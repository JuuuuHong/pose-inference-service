"""GPU·컨테이너 없이 기동 관리 프로그램의 전환 조건을 검사한다."""
from pathlib import Path
import signal
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baked_launch as launch


class Child:
    """poll 결과를 순서대로 돌려주는 가짜 프로세스. None은 아직 실행 중이라는 뜻이다."""

    def __init__(self, polls=(), final=0):
        self.polls, self.final = list(polls), final
        self.returncode, self.signals, self.terminated = None, [], False

    def poll(self):
        if self.returncode is None and self.polls:
            self.returncode = self.polls.pop(0)
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = self.final
        return self.returncode

    def send_signal(self, signum):
        self.signals.append(signum)

    def terminate(self):
        self.terminated, self.final = True, -signal.SIGTERM

    def kill(self):
        self.final = -signal.SIGKILL


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.handlers = {}
        self.enterContext(patch.object(launch.signal, "signal", side_effect=self.handlers.__setitem__))
        self.enterContext(patch.object(launch, "say"))
        self.clock = Clock()
        self.started = []

    def run_with(self, children, probe):
        queue = list(children)

        def start(command):
            self.started.append(command)
            return queue.pop(0)

        return launch.run(start=start, probe=probe, clock=self.clock, sleep=self.clock.sleep, limit=30)

    def test_ready_plan_path_never_starts_fresh_build(self):
        probes = iter([False, False, True])
        baked = Child([None] * 5, final=0)
        self.assertEqual(self.run_with([baked], lambda: next(probes)), 0)
        self.assertEqual(self.started, [launch.BAKED])
        self.assertFalse(baked.terminated)

    def test_crash_after_ready_is_reported_without_fresh_build(self):
        baked = Child([None], final=-signal.SIGSEGV)
        self.assertEqual(self.run_with([baked], lambda: True), 128 + signal.SIGSEGV)
        self.assertEqual(self.started, [launch.BAKED])

    def test_exit_before_ready_starts_fresh_build_once(self):
        for code in (1, -signal.SIGSEGV, 0):
            with self.subTest(code=code):
                self.started.clear()
                fresh = Child(final=7)
                self.assertEqual(self.run_with([Child([None, code]), fresh], lambda: False), 7)
                self.assertEqual(self.started, [launch.BAKED, launch.FRESH])

    def test_stalled_plan_path_is_stopped_before_fresh_build(self):
        baked, fresh = Child([None] * 100), Child(final=0)
        self.assertEqual(self.run_with([baked, fresh], lambda: False), 0)
        self.assertTrue(baked.terminated)
        self.assertEqual(baked.returncode, -signal.SIGTERM)
        self.assertEqual(self.started, [launch.BAKED, launch.FRESH])
        self.assertGreaterEqual(self.clock.now, 30)

    def test_stop_request_before_ready_is_forwarded_and_not_replaced(self):
        baked = Child([None] * 100, final=0)

        def probe():
            self.handlers[signal.SIGTERM](signal.SIGTERM, None)
            return False

        self.assertEqual(self.run_with([baked], probe), 0)
        self.assertEqual(baked.signals, [signal.SIGTERM])
        self.assertEqual(self.started, [launch.BAKED])

    def test_stop_request_reaches_fresh_build(self):
        fresh = Child(final=0)
        original = fresh.wait

        def wait(timeout=None):
            self.handlers[signal.SIGTERM](signal.SIGTERM, None)
            return original(timeout)

        fresh.wait = wait
        self.assertEqual(self.run_with([Child([1]), fresh], lambda: False), 0)
        self.assertEqual(fresh.signals, [signal.SIGTERM])

    def test_stop_request_while_spawning_reaches_the_new_process(self):
        # 프로세스를 띄우는 도중에 온 종료 신호는 아직 넘길 대상이 없다. 띄운 직후에 넘기지 않으면
        # 서비스는 신호를 모른 채 계속 돌고 기동 관리 프로그램은 그 종료를 기다리기만 한다.
        for crashed in (False, True):
            with self.subTest(fresh=crashed):
                self.started.clear()
                target = Child([None] * 5, final=0)
                queue = [Child([1]), target] if crashed else [target]

                def start(command):
                    self.started.append(command)
                    if len(queue) == 1:
                        self.handlers[signal.SIGTERM](signal.SIGTERM, None)
                    return queue.pop(0)

                code = launch.run(start=start, probe=lambda: False, clock=self.clock, sleep=self.clock.sleep, limit=30)
                self.assertEqual(code, 0)
                self.assertEqual(target.signals, [signal.SIGTERM])
                self.assertEqual(self.started, [launch.BAKED, launch.FRESH] if crashed else [launch.BAKED])

    def test_commands_match_image_entrypoints(self):
        self.assertEqual(launch.BAKED[1:], ["-s", "-B", "baked_service.py", "--serve"])
        self.assertEqual(launch.FRESH[1:], ["-B", "dual_service.py"])
        self.assertIn('CMD ["python", "-s", "-B", "baked_launch.py"]', (HERE / "Dockerfile.bake").read_text())
        self.assertNotIn("torch", launch.__dict__)

    def test_health_probe_treats_refused_connection_as_not_ready(self):
        self.assertFalse(launch.healthy("http://127.0.0.1:9/health"))


if __name__ == "__main__":
    unittest.main()
