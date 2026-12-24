"""정답이나 GPU 없이 연속 발송의 시간표, 실제 루프백 응답과 원본 보존을 검사한다."""
import asyncio
from contextlib import redirect_stdout
import gzip
import io
import json
from pathlib import Path
import tempfile
from threading import Event, get_ident
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

if __package__:
    from . import l4_continuous as client
else:
    import l4_continuous as client


def points(n):
    return [[n, 1]] * 133, [[2, 3, n]] * 133


class Model:
    def det_input(self, data):
        return dict(inputs=data["img"], data_samples=SimpleNamespace(set_metainfo=lambda v: None))

    def __call__(self, images, *, prepared=None):
        if prepared is not None:
            images = [item["inputs"] for item in prepared]
        return [points(x) for x in images]

    def detect_people(self, images):
        return images

    def estimate_poses(self, images):
        return self(images)


class WindowTest(unittest.TestCase):
    def test_exact_schedule(self):
        stages = client.sustained_http.FULL
        for worker in (0, 7):
            summary = client.sustained_http.describe(worker, stages)
            groups = list((meta, len(list(delays))) for meta, delays in client._windows(worker, stages, 10))
            self.assertEqual([m["start_s"] for m, _ in groups], list(range(0, 2220, 10)))
            self.assertEqual(sum(n for _, n in groups), summary["planned"])
            self.assertEqual(sum(n for m, n in groups if m["stage"] not in ("warmup", "idle")),
                             294938 if worker == 0 else 294937)
            self.assertTrue(all(n == 7500 for m, n in groups if m["stage"] == "5"))

    def test_short_stages_and_boundaries(self):
        stages = (("warmup", 3, 24, False), ("1", 1, 8, True), ("2", 2, 2, True))
        output = [(m["stage"], m["start_s"], m["seconds"], list(d))
                  for m, d in client._windows(0, stages, 2)]
        self.assertEqual(output, [("warmup", 0, 2, [0, 1]), ("warmup", 2, 1, [2]),
                                  ("1", 3, 1, [3]), ("2", 4, 2, [4])])
        fast = client.sustained_http.QUICK
        for worker in range(8):
            total = sum(len(list(d)) for _, d in client._windows(worker, fast, 10))
            self.assertEqual(total, client.sustained_http.describe(worker, fast)["planned"])


class DispatchTest(unittest.IsolatedAsyncioTestCase):
    async def test_completed_tasks_are_released_before_the_window_closes(self):
        pending = set()
        window = client._Window({})
        task = asyncio.create_task(asyncio.sleep(0, result=([0, 503, 1., None, None], .001)))
        ref = weakref.ref(task)
        window.track(task, pending)
        del task
        await asyncio.wait_for(window.done.wait(), 1)
        self.assertFalse(pending)
        self.assertIsNone(ref())
        self.assertEqual(await window.records(), [[0, 503, 1., None, None, 1.]])

    async def simulate(self, post, folder):
        stages = (("1", 1, 32, True),)
        plan = client.sustained_http.describe(0, stages)
        with patch.object(client.l4_http, "_post", post):
            return await client._send(None, None, [b"a", b"b", b"c"], folder, {"id": "private"},
                                      time.monotonic() + 5, 0, stages, 10, plan)

    async def test_missing_response_and_late_completion_preserve_order_and_log_only_metrics(self):
        second = asyncio.Event()

        async def post(session, url, blob, index, ordinal, target, deadline):
            if ordinal == 0:
                await second.wait()
            if ordinal == 1:
                second.set()
            if ordinal == 3:
                return None
            return [index, (200, 0, 503)[ordinal], 1., [[23, 753]], None], (.00432, -.001, 1.)[ordinal]

        log = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(log):
            result = await self.simulate(post, Path(folder))
            with gzip.open(Path(folder) / "part-0000.json.gz", "rt") as stream:
                data = json.load(stream)
        self.assertEqual(set(data), {"state", "part", "stage", "start_s", "seconds", "records"})
        self.assertEqual([row[0] for row in data["records"]], [0, 1, 2])
        self.assertEqual([row[-1] for row in data["records"]], [4.32, 0., 1000.])
        self.assertEqual(result["status_codes"], {200: 1, 0: 1, 503: 1})
        self.assertEqual((result["sent"], result["planned"], result["parts"]), (3, 4, 1))
        self.assertTrue(result["expired"])
        self.assertFalse(result["schedule_ok"])
        output = log.getvalue()
        for item in ("part=0000", "sent=3", "skipped=1", "status_codes=", "peak_inflight=2",
                     "max_send_lag_ms=1000.000", "save_ms=", "queued="):
            self.assertIn(item, output)
        self.assertNotIn("private", output)
        self.assertNotIn("[[23, 753]]", output)

    async def test_request_errors_propagate(self):
        async def broken(*args):
            raise RuntimeError("발송 예외")

        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "발송 예외"):
                await self.simulate(broken, Path(folder))
            self.assertFalse(list(Path(folder).iterdir()))


class LoopbackTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.state = {"suite": "time", "mode": "synthetic"}
        self.raw = []

    def decode(self, blob):
        self.raw.append(blob)
        return blob[-1]

    async def trial(self, **overrides):
        options = dict(model=Model(), decode=self.decode, blobs=[b"\xff\xd8" + bytes([n]) for n in range(3)],
                       folder=self.folder, state=self.state, deadline=time.monotonic() + 6,
                       batch=4, queue=1, overload_wait_ms=0, admission_ms=0, prefetch=False, two_stage=False,
                       stages=(("1", 1, 32, True),))
        return await client.run(**{**options, **overrides})

    def read(self, part):
        with gzip.open(self.folder / f"part-{part:04d}.json.gz", "rt") as stream:
            data = json.load(stream)
        self.assertEqual(set(data), {"state", "part", "stage", "start_s", "seconds", "records"})
        self.assertEqual(data["state"], self.state)
        self.assertEqual(data["part"], part)
        return data

    async def test_single_server_and_session_across_stage_change(self):
        (self.folder / "state.gz").write_bytes(b"reserved")
        warm = []
        original = client.l4_http._post
        seen = []

        async def delayed(*args):
            seen.append(args)
            result = await original(*args)
            # 이전 요청의 응답 수집이 늦어져도 다음 구간 첫 요청을 지연시키지 않는다.
            if args[4] == 3:
                await asyncio.sleep(.45)
            return result

        with (patch.object(client.l4_http, "create_app", wraps=client.l4_http.create_app) as create,
              patch.object(client.l4_http, "_post", delayed)):
            result = await self.trial(stages=(("warmup", 1, 32, False), ("1", 1, 32, True)), prefetch=True,
                                      worker_index=2, warmup=lambda: warm.append("ready"),
                                      on_ready=lambda: warm.append("reset"))
        create.assert_called_once()
        self.assertEqual(warm, ["ready", "reset"])
        self.assertTrue(result["schedule_ok"])
        self.assertFalse(result["expired"])
        self.assertGreaterEqual(result["elapsed_s"], 2)
        self.assertEqual((result["parts"], result["planned"], result["sent"]), (2, 8, 8))
        self.assertTrue(all(args[0] is seen[0][0] for args in seen))
        self.assertEqual([args[4] for args in seen], list(range(8)))
        self.assertAlmostEqual(seen[4][5] - seen[0][5], 1)
        self.assertGreaterEqual(result["peak_inflight"], 2)
        self.assertTrue(seen[0][0].closed)
        self.assertEqual(result["status_codes"], {200: 8})
        self.assertEqual(sum(k * v for k, v in result["batches"].items()), 8)
        self.assertEqual(len({raw[6:22] for raw in self.raw}), 8)
        self.assertTrue(all(raw[:6] == b"\xff\xd8\xff\xfe\x00\x12" for raw in self.raw))
        rows = []
        for i, stage in enumerate(("warmup", "1")):
            data = self.read(i)
            self.assertEqual((data["stage"], data["start_s"], data["seconds"]), (stage, i, 1))
            rows.extend(data["records"])
        self.assertEqual([r[0] for r in rows], [i % 3 for i in range(8)])
        self.assertEqual(result["max_send_lag_ms"], max(r[-1] for r in rows))
        for index, status, elapsed, xy, xyz, lag in rows:
            self.assertEqual((xy, xyz), points(index))
            self.assertEqual(status, 200)
            self.assertGreaterEqual(lag, 0)
            self.assertGreater(elapsed, 0)
        self.assertEqual((self.folder / "state.gz").read_bytes(), b"reserved")

    async def test_split_workers_and_background_save(self):
        workers = []
        original = client._save

        def first():
            workers.append(get_ident())
            return 7

        def second(value):
            self.assertEqual(value, 7)
            workers.append(get_ident())

        def store(*args):
            workers.append(get_ident())
            original(*args)

        with patch.object(client, "_save", store):
            result = await self.trial(two_stage=True, warmup=first, pose_warmup=second, admission_ms=100)
        self.assertEqual(len(set(workers)), 3)
        self.assertNotIn(get_ident(), workers)
        self.assertEqual(result["status_codes"], {200: 4})
        self.assertTrue(result["schedule_ok"])

    async def test_failures_count_as_sent_but_lag_invalidates(self):
        async def delayed(session, url, blob, index, ordinal, target, deadline):
            return ([index, 0 if ordinal == 1 else 503, 123., None, None],
                    (-.000001, 1., .00518, 1.00052)[ordinal])

        with patch.object(client.l4_http, "_post", delayed):
            result = await self.trial()
        self.assertFalse(result["schedule_ok"])
        self.assertFalse(result["expired"])
        self.assertEqual(result["status_codes"], {0: 1, 503: 3})
        self.assertEqual(result["sent"], 4)
        self.assertEqual(result["max_send_lag_ms"], 1000.52)
        self.assertEqual([r[5] for r in self.read(0)["records"]], [0., 1000., 5.18, 1000.52])

    async def test_expired_or_incomplete_run(self):
        with patch.object(client, "TestServer", side_effect=AssertionError):
            result = await self.trial(deadline=time.monotonic() - 1)
        self.assertFalse(result["schedule_ok"])
        self.assertTrue(result["expired"])
        self.assertEqual((result["parts"], result["sent"], result["planned"]), (0, 0, 4))
        result = await self.trial(deadline=time.monotonic() + .2)
        self.assertEqual((result["sent"], result["planned"]), (1, 4))
        self.assertEqual(len(self.read(0)["records"]), 1)
        self.assertTrue(result["expired"])
        self.assertFalse(result["schedule_ok"])

    async def test_transport_failure_alone_is_a_sent_request(self):
        async def post(session, url, blob, index, ordinal, target, deadline):
            return ([index, 0 if ordinal == 0 else 503, 10000., None, None], 1.)

        with patch.object(client.l4_http, "_post", post):
            result = await self.trial()
        self.assertEqual((result["sent"], result["planned"]), (4, 4))
        self.assertEqual(result["status_codes"], {0: 1, 503: 3})
        self.assertTrue(result["schedule_ok"])
        self.assertEqual(result["max_send_lag_ms"], 1000.)

    async def test_inflight_limit_does_not_change_schedule(self):
        async def slow(*args):
            await asyncio.sleep(.15)
            return ([0, 503, 150., None, None], 0.)

        log = io.StringIO()
        with (patch.object(client.l4_http, "_post", slow), patch.object(client, "MAX_INFLIGHT", 1),
              redirect_stdout(log)):
            result = await self.trial(stages=(("1", 1, 320, True),))
        self.assertIn("planned=40 sent=1 skipped=39", log.getvalue())
        self.assertFalse(result["schedule_ok"])
        self.assertEqual((result["sent"], result["planned"]), (1, 40))
        self.assertEqual(result["peak_inflight"], 1)
        self.assertEqual(len(self.read(0)["records"]), 1)

    async def test_warmup_failure_does_not_send(self):
        def fail():
            raise RuntimeError("예열 실패")

        with patch.object(client.l4_http, "_post", side_effect=AssertionError):
            with self.assertRaisesRegex(RuntimeError, "예열 실패"):
                await self.trial(warmup=fail)
        self.assertFalse(any(self.folder.iterdir()))

    async def test_reject_existing_parts_and_collisions(self):
        target = self.folder / "part-0000.json.gz"
        target.write_bytes(b"previous")
        with self.assertRaises(ValueError):
            await self.trial()
        with self.assertRaises(FileExistsError):
            client._save(self.folder, dict(part=0), [])
        self.assertEqual(target.read_bytes(), b"previous")
        self.assertEqual(list(self.folder.iterdir()), [target])

    async def test_invalid_options(self):
        for options in (dict(stages=()), dict(worker_index=8), dict(interval=0), dict(interval=True),
                        dict(prefetch=True, two_stage=True), dict(two_stage=True, queue=0),
                        dict(blobs=[b"jpeg"]), dict(deadline=float("nan"))):
            with self.assertRaises(ValueError):
                await self.trial(**options)

    async def test_cancel_cleans_up_requests_and_session(self):
        entered = asyncio.Event()
        cancelled = asyncio.Event()
        sessions = []

        async def hold(session, *_):
            sessions.append(session)
            entered.set()
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()

        with patch.object(client.l4_http, "_post", hold):
            task = asyncio.create_task(self.trial())
            await asyncio.wait_for(entered.wait(), timeout=3)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(cancelled.is_set())
        self.assertTrue(sessions[0].closed)
        self.assertFalse(any(self.folder.iterdir()))

    async def test_cancel_finishes_started_save(self):
        entered, done = Event(), Event()

        def save(*args):
            entered.set()
            time.sleep(.075)
            done.set()

        with patch.object(client, "_save", save):
            task = asyncio.create_task(self.trial(stages=(("1", 1, 8, True),)))
            self.assertTrue(await asyncio.to_thread(entered.wait, 3))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(done.is_set())


if __name__ == "__main__":
    unittest.main()
