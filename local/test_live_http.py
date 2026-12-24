"""기존 후보·시험 서버에 접속하지 않고 수집·재판정 및 127.0.0.1 전용 동작을 확인한다."""
import asyncio
from collections import Counter
from contextlib import contextmanager, redirect_stdout
import errno
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web

import live_http as live
import live_report as report


NS = live.NS
HERE = Path(__file__).resolve().parent
XY, XYZ = [[0, 0]] * 133, [[0, 0, 0]] * 133
TOL = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)
ANSWERS = [dict(k2=XY, k3=XYZ)] * 4
BLOBS = [live.SOI + bytes((i,)) + b"\xff\xd9" for i in range(4)]
SIGNATURE = live.digest(BLOBS)


@contextmanager
def tiny():
    with patch.object(live.plan, "COUNT", 4), patch.object(live, "stages", return_value=[("low", 8, 1, 0)]), \
            patch.object(report, "reference", return_value=(ANSWERS, TOL, SIGNATURE)):
        yield


def raw_fixture(folder, *, lag=0, drop=0, unhealthy=False, not_ready=False, adjust=None):
    state = dict(version=live.VERSION, run="a"*32, inputs=SIGNATURE, plan=live.sweep.fingerprint(live.stages()),
                 deadline_s=4)
    base, elapsed = NS//4, 3*NS
    startup = [[NS//10, NS//8, 200, "ok"]]
    probes = [[base, base, base+2, 503 if unhealthy else 200, "http" if unhealthy else "ok"]]
    rows = {"low": []}
    for _, seq, idx, offset in list(live.targets())[:8-drop]:
        target = base+offset
        rows["low"].append([seq, idx, target, target+lag, target+lag+1_000_000, 200, "ok", XY, XYZ])
    if not_ready:
        startup, rows, base, elapsed, probes = [[2, 3, 0, "transport"]], {}, None, 4*NS, []
    if adjust is not None:
        adjust(rows["low"])
    hashes = {"startup.gz": live._write(folder, "startup.gz", dict(state=state, startup=startup))}
    if rows:
        data = dict(state=state, stage="low", records=rows["low"])
        hashes["low.json.gz"] = live._write(folder, "low.json.gz", data)
    stats = live._stats(startup, base, rows, probes, elapsed, 4*NS)
    live._write(folder, "summary.gz", dict(state=state, base_ns=base, elapsed_ns=elapsed,
                                          health=probes, stats=stats, files=hashes))


class PlanTests(unittest.TestCase):
    def test_exact_timeline_and_reused_samples(self):
        schedule = list(live.targets())
        self.assertEqual(len(schedule), 11460)
        self.assertEqual(Counter(x[0] for x in schedule),
                         {"low": 1000, "before": 210, "loss": 240, "return": 210,
                          "high": 2090, "peak": 7500, "recovery": 210})
        self.assertEqual([r[2] for r in schedule[:1000]], list(range(1000)))
        self.assertEqual([r[2] for r in schedule[1000:1660]], list(range(340, 1000)))
        self.assertEqual([schedule[i][3] for i in (0, 1000, 1210, 1450, 1660, 3750, 11250)],
                         [v*NS for v in (0, 100, 110, 120, 130, 140, 150)])
        self.assertTrue(all(b[1]-a[1] == 1 and b[3] > a[3] for a, b in zip(schedule, schedule[1:])))

    def test_sample_order_validation_and_comments(self):
        with tiny(), tempfile.TemporaryDirectory(dir=HERE) as tmp:
            folder = Path(tmp)
            for i, blob in enumerate(BLOBS):
                (folder/f"{i:04d}.jpg").write_bytes(live.SOI + live.COM + b"0"*16 + blob[2:])
            blobs, digest = live.samples(folder)
            self.assertEqual(blobs, list(BLOBS))
            self.assertEqual(digest, SIGNATURE)
            self.assertNotEqual(live.digest(reversed(BLOBS)), digest)
            (folder/"0000.jpg").write_bytes(BLOBS[0])
            with self.assertRaisesRegex(ValueError, "JPEG 주석"):
                live.samples(folder)
            (folder/"0000.jpg").unlink()
            with self.assertRaises(ValueError):
                live.samples(folder)
            (folder/"0000.jpg").symlink_to(folder/"0001.jpg")
            with self.assertRaises(ValueError):
                live.samples(folder)


class ReviewTests(unittest.TestCase):
    def run_case(self, **kwargs):
        with tiny(), tempfile.TemporaryDirectory(dir=HERE) as tmp:
            folder = Path(tmp)
            raw_fixture(folder, **kwargs)
            return report.review(folder)

    def test_ns_lag_boundary_and_failure_classification(self):
        valid = self.run_case(lag=NS)
        self.assertEqual(valid["status"], "clean")
        self.assertEqual(valid["totals"]["correct"], 8)
        self.assertTrue(valid["capture"]["schedule_ok"])
        late = self.run_case(lag=NS+1)
        self.assertEqual(late["status"], "invalid_schedule")
        self.assertEqual(late["totals"]["late"], 8)
        short = self.run_case(drop=3)
        self.assertEqual(short["status"], "invalid_schedule")
        self.assertEqual(short["capture"]["unsent"], 3)
        self.assertEqual(short["totals"]["correct"], 5)
        self.assertEqual(self.run_case(unhealthy=True)["status"], "unhealthy")
        missing = self.run_case(not_ready=True)
        self.assertEqual(missing["status"], "not_ready")
        self.assertIsNone(missing["capture"]["ready_s"])
        self.assertEqual(missing["capture"]["unsent"], 8)

    def test_tampered_ordinals_timing_status_and_shape(self):
        for pos, value in ((0, True), (1, 2), (2, 123), (3, 0), (4, NS*9), (5, 503),
                           (6, "id_mismatch"), (7, []), (8, [[0., 0.]]*133)):
            with self.subTest(pos=pos), self.assertRaises(ValueError):
                self.run_case(adjust=lambda rows: rows[0].__setitem__(pos, value))

    def test_modified_record_or_different_sample(self):
        with tiny(), tempfile.TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp)
            raw_fixture(path)
            with patch.object(report, "reference", return_value=(ANSWERS, TOL, "b"*64)), self.assertRaises(ValueError):
                report.review(path)
            with (path/"low.json.gz").open("ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                report.review(path)
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(report.main([tmp]), 2)
            self.assertEqual(json.loads(buf.getvalue()), {"status": "invalid_evidence"})
            with self.assertRaises(ValueError):
                live._write(path, "summary.gz", {})


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_transport_timeout_and_absolute_deadline(self):
        class Session:
            error = asyncio.TimeoutError

            def post(inner, url, **options):
                self.assertEqual(url, "http://127.0.0.1:8080/infer")
                self.assertIs(options["allow_redirects"], False)
                self.assertEqual(options["headers"]["Content-Type"], "image/jpeg")
                raise inner.error()

        session = Session()
        start = time.monotonic_ns()
        for exc, reason in ((asyncio.TimeoutError, "timeout"), (aiohttp.ClientConnectionError, "transport")):
            session.error = exc
            row = await live._post(session, start, start+12*NS, "test", BLOBS[0], 0, 0, start)
            self.assertEqual(row[5:], [0, reason, None, None])
        self.assertIsNone(await live._post(session, start, start, "test", BLOBS[0], 0, 0, start))
        session.error = asyncio.TimeoutError
        row = await live._post(session, start, start+NS, "test", BLOBS[0], 0, 0, start)
        self.assertEqual(row[6], "deadline")

    async def test_invalid_start_existing_output_and_expired_run(self):
        with tiny(), tempfile.TemporaryDirectory(dir=HERE) as tmp, patch.object(live, "samples", return_value=(BLOBS, SIGNATURE)):
            path = Path(tmp)
            with self.assertRaises(ValueError):
                await live.collect(path, path, time.monotonic_ns()+10*NS, 10)
            stats = await live.collect(path, path, time.monotonic_ns()-5*NS, 2)
            self.assertTrue(stats["expired"])
            self.assertEqual(stats["sent"], 0)
            self.assertEqual(report.review(path)["status"], "not_ready")
            with self.assertRaises(ValueError):
                await live.collect(path, path, time.monotonic_ns(), 3)

    async def test_own_loopback_and_local_scoring(self):
        sent_ids, comments, called = set(), set(), []
        async def health(request):
            called.append("health")
            return web.Response(status=200)

        async def infer(request):
            i = len(sent_ids)
            body = await request.read()
            rid = request.headers["X-Request-Id"]
            self.assertEqual(body[:6], live.SOI + live.COM)
            self.assertEqual(body[22:], BLOBS[i % 4][2:])
            sent_ids.add(rid)
            comments.add(body[6:22])
            if i == 1:
                rid = "discarded-response-id"
            if i == 2:
                return web.Response(status=503)
            if i == 3:
                return web.Response(text="not-json")
            if i == 4:
                return web.Response(status=302, headers={"Location": "/health"})
            if i == 5:
                return web.Response(status=504)
            points = [[11, 0]] * 133 if i == 6 else XY
            return web.json_response(dict(request_id=rid, keypoints_2d=points, keypoints_3d=XYZ))

        app = web.Application()
        app.router.add_get("/health", health)
        app.router.add_post("/infer", infer)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        try:
            try:
                # 이미 실행 중인 서비스가 있다면 한 건도 보내지 않는다.
                await web.TCPSite(runner, "127.0.0.1", 8080, reuse_port=False).start()
            except OSError as error:
                if error.errno == errno.EADDRINUSE:
                    self.skipTest("고정된 루프백 포트가 사용 중입니다.")
                raise
            with tiny(), tempfile.TemporaryDirectory(dir=HERE) as tmp, \
                    patch.object(live, "samples", return_value=(BLOBS, SIGNATURE)):
                folder = Path(tmp)
                stats = await live.collect(folder, folder, time.monotonic_ns(), 5)
                self.assertEqual(len(sent_ids), 8)
                self.assertEqual(len(comments), 8)
                self.assertEqual(called, ["health", "health"])
                self.assertEqual((stats["sent"], stats["probe_ok"], stats["schedule_ok"]), (8, True, True))
                out = report.review(folder)
                self.assertEqual(out["status"], "failures")
                score = out["totals"]
                self.assertEqual((score["correct"], score["wrong"], score["failed"]), (2, 3, 3))
                self.assertEqual((score["id_mismatch"], score["malformed"]), (1, 1))
                self.assertEqual((score["http_503"], score["http_504"], score["timeouts"]), (1, 1, 1))
                text = json.dumps(out)
                for value in (*sent_ids, "discarded-response-id", tmp, "keypoints", "records", SIGNATURE):
                    self.assertNotIn(value, text)
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    unittest.main()
