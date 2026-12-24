"""실제 GPU 없이 루프백, 전환, 발송 일정과 응답 판정을 검사한다."""
import asyncio
from contextlib import redirect_stdout
from io import StringIO
from itertools import chain, zip_longest
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import sustained_http as bench


TOLERANCE = {"keypoints_2d_px": 3.5, "keypoints_3d_mm": 25}


def answer(n=0):
    return dict(k2=[[n, 0]] * 133, k3=[[0, 0, 0]] * 133)


def payload(rid="p0-0", x=0, z=0):
    return json.dumps(dict(request_id=rid, keypoints_2d=[[x, 0]] * 133,
                           keypoints_3d=[[0, 0, z]] * 133)).encode()


def photos():
    return [(b"\xff\xd8" + bytes([n]) + b"\xff\xd9", answer(n)) for n in range(16)]


def predict(images):
    return [(answer(n)["k2"], answer(n)["k3"]) for n in images]


class ScheduleTests(unittest.TestCase):
    def test_default_never_starts_a_model_or_client(self):
        with (patch.object(bench, "metal", side_effect=AssertionError),
              patch.object(bench, "reference", side_effect=AssertionError),
              redirect_stdout(StringIO()) as out):
            self.assertEqual(bench.main([]), 0)
        spec = json.loads(out.getvalue())
        self.assertEqual((spec["batch"], spec["queue"]), (4, 1))
        self.assertEqual(spec["plan"]["seconds"], 37 * 60)
        self.assertEqual(spec["plan"]["global_measured"], 2359500)
        self.assertNotIn("score", spec)

    def test_exact_full_assignment_and_no_duplicate_requests(self):
        plans = [bench.describe(w) for w in range(8)]
        self.assertEqual([p["measured_planned"] for p in plans], [294938] * 4 + [294937] * 4)
        self.assertEqual(sum(p["measured_planned"] for p in plans), 2359500)
        totals = [sum(r["planned"] for r in rows) for rows in zip(*(p["stages"] for p in plans), strict=True)]
        self.assertEqual(totals, [200, 500, 9000, 50000, 500000, 1800000, 600])
        streams = [chain.from_iterable(part.targets() for part in bench.segments(w)) for w in range(8)]
        ordinal, previous = 0, -1
        # 한 번에 워커별 다음 요청 하나씩만 가져와 모든 요청 번호와 시각을 검사한다.
        for row in zip_longest(*streams):
            for worker, item in enumerate(row):
                if item is None:
                    continue
                index, target, _ = item
                if index != ordinal or index % 8 != worker or target <= previous:
                    self.fail(f"중복·누락 또는 역순 요청 {ordinal}")
                ordinal, previous = ordinal + 1, target
        self.assertEqual(ordinal, 2360300)
        self.assertLess(previous, 2220)

    def test_window_boundaries_and_separate_short_plan(self):
        for worker in range(8):
            for segment in bench.segments(worker):
                self.assertEqual(segment.before(0), 0)
                self.assertEqual(segment.before(segment.seconds), len(range(segment.first, segment.count, 8)))
                for second in range(0, segment.seconds, 10):
                    left = segment.before(second)
                    right = segment.before(second + 10)
                    if left < right:
                        self.assertGreaterEqual((segment.first + 8 * left) * segment.seconds, second * segment.count)
                        self.assertLess((segment.first + 8 * (right - 1)) * segment.seconds,
                                        (second + 10) * segment.count)
            quick = bench.describe(worker, bench.QUICK)
            self.assertEqual((quick["seconds"], quick["mode"]), (7, "quick"))
            self.assertTrue(all(r["planned"] >= 1 for r in quick["stages"]))
        for worker in (-1, 8):
            with self.assertRaises(ValueError):
                bench.describe(worker)

    def test_strict_id_shape_and_tolerance(self):
        for raw, outcome in (
            (payload(x=3.4, z=.024), "ok"), (payload(x=3.6), "wrong"), (payload(z=.026), "wrong"),
            (payload("different"), "id_mismatch"), (payload(x=float("nan")), "bad_format"),
            (payload(x=True), "bad_format"), (payload(x="0"), "bad_format"), (b"{}", "bad_format"),
            (b'{"request_id":"p0-0"}', "bad_format"), (b"[", "bad_format"),
        ):
            self.assertEqual(bench.judge(raw, "p0-0", answer(), TOLERANCE), outcome)


class RequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_stage_and_adaptive_model_selection(self):
        class Split:
            def detect_people(self, images):
                return [n + 1 for n in images]

            def estimate_poses(self, values):
                return predict([n - 1 for n in values])

        schedule = (("a", 1, 8, True),)
        for mode, model, low, size, queue in (("split", Split(), None, 4, 1),
                                              ("overload", predict, None, 4, 0),
                                              ("adaptive8", None, predict, 8, 0)):
            report = await bench.run(model, lambda data: data[-3], photos(), TOLERANCE,
                                     stages=schedule, policy=mode, batch=size, queue=queue, low_model=low)
            self.assertTrue(report["all_correct"])
            self.assertEqual(report["lanes"], {"low" if low else "main": 1})

    async def test_incompatible_policies_cannot_be_silently_downgraded(self):
        for mode, size, queue, low in (("adaptive8", 8, 0, None), ("adaptive8", 4, 0, predict),
                                       ("split", 4, 0, None), ("overload", 4, 1, None), ("static", 4, 1, predict)):
            with self.assertRaises(ValueError):
                await bench.run(predict, len, photos(), TOLERANCE, policy=mode, batch=size, queue=queue, low_model=low)

    async def test_deadline_errors_lag_and_latency_are_distinct(self):
        class Client:
            def post(self, url, **kwargs):
                self.kwargs = kwargs
                return self

            async def __aenter__(self):
                if self.error:
                    raise self.error
                return self

            async def __aexit__(self, *args):
                pass

            async def read(self):
                return self.body

        client = Client()
        cases = [(200, payload(), .010, None), (200, payload(x=10), 10.001, None),
                 (200, payload("other"), .2, None), (200, b"bad", .02, None),
                 (200, payload(x=10), .01, None), (503, b"", .01, None), (429, b"", .01, None),
                 (0, b"", .01, OSError()), (0, b"", .01, asyncio.TimeoutError())]
        stats = bench.Stats(len(cases))
        for i, (client.status, client.body, duration, client.error) in enumerate(cases):
            lag = 1.0000001 if i == 0 else 1
            with patch.object(bench.time, "monotonic", side_effect=[5., 5. + duration]):
                await bench._post(client, None, photos()[0], TOLERANCE, "p0-0", 5. - lag, (stats,))
            self.assertFalse(client.kwargs["allow_redirects"])
            self.assertEqual(client.kwargs["timeout"].total, 10)
            self.assertGreater(client.kwargs["timeout"].ceil_threshold, 10)
            self.assertEqual(client.kwargs["headers"]["X-Request-Id"], "p0-0")
            self.assertEqual(client.kwargs["data"][:6], b"\xff\xd8\xff\xfe\x00\x12")
        row = stats.report()
        self.assertEqual(row["late_over_1s"], 1)
        self.assertFalse(row["schedule_ok"])
        self.assertEqual(row["counts"], dict(ok=1, wrong=1, bad_format=1, id_mismatch=1, timeout=2,
                                             conn_error=1, http_error=2))
        self.assertEqual((row["wrong"], row["judged"], row["failed"], row["http_503"]), (3, 4, 5, 1))
        self.assertEqual(row["p99_ms"], 10.)
        self.assertEqual(row["accuracy"], .25)
        self.assertEqual(row["success_rate"], 1 / 9)

    async def test_loopback_does_not_drain_between_segments(self):
        # 두 번째 구간 첫 요청이 시작되기 전까지 직전 요청 하나를 붙잡는다.
        next_stage = asyncio.Event()
        ids, comments = [], set()
        post = bench._post

        async def interleave(session, url, item, tolerance, rid, target, groups):
            self.assertEqual(url.host, "127.0.0.1")
            ids.append(rid)
            if rid == "p0-56":
                await asyncio.wait_for(next_stage.wait(), .8)
            elif rid == "p0-64":
                next_stage.set()
            await post(session, url, item, tolerance, rid, target, groups)

        def decode(blob):
            comments.add(blob[6:22])
            return blob[22]

        stages = (("before", 1, 64, False), ("after", 1, 64, True))
        with (tempfile.TemporaryDirectory() as tmp, patch.object(bench, "_post", interleave),
              patch.object(bench, "save", wraps=bench.save) as writes):
            path = Path(tmp) / "summary.json"
            result = await bench.run(predict, decode, photos(), TOLERANCE, stages=stages, out=path, interval=1)
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(len(comments), 16)
            self.assertTrue(result["schedule_ok"] and result["all_correct"])
            self.assertEqual(result["measured"]["correct"], 8)
            self.assertEqual([w["correct"] for w in result["windows"]], [8, 8])
            self.assertEqual(json.loads(path.read_text())["state"], "finished")
            self.assertEqual([c.args[1]["state"] for c in writes.call_args_list],
                             ["running", "running", "running", "finished"])
            self.assertEqual(list(path.parent.iterdir()), [path])
            with self.assertRaises(FileExistsError):
                await bench.run(predict, decode, photos(), TOLERANCE, stages=stages, out=path)

    async def test_capacity_shortage_is_not_an_http_failure_or_a_pass(self):
        post = bench._post

        async def slow(*args):
            await asyncio.sleep(.24)
            await post(*args)

        with patch.object(bench, "_post", slow):
            result = await bench.run(predict, lambda b: b[22], photos(), TOLERANCE, max_inflight=1,
                                     stages=(("short", 1, 96, True),))
        self.assertFalse(result["schedule_ok"])
        self.assertEqual(result["peak_inflight"], 1)
        row = result["measured"]
        self.assertGreater(row["dropped_capacity"], 0)
        self.assertEqual(row["sent"] + row["dropped_capacity"], row["planned"])
        self.assertEqual((row["pending"], row["failed"], row["http_503"]), (0, 0, 0))

    async def test_actual_loopback_overload_is_503_not_a_missed_dispatch(self):
        release = Event()
        post = bench._post

        def blocked(images):
            release.wait(timeout=.6)
            return predict(images)

        async def unblock_after_second(session, url, item, tolerance, rid, target, groups):
            await post(session, url, item, tolerance, rid, target, groups)
            if rid == "p0-8":
                release.set()

        with patch.object(bench, "_post", unblock_after_second):
            result = await bench.run(blocked, lambda b: b[22], photos(), TOLERANCE, batch=1, queue=0,
                                     stages=(("busy", 1, 80, True),))
        self.assertTrue(result["schedule_ok"])
        self.assertFalse(result["all_correct"])
        row = result["measured"]
        self.assertGreaterEqual(row["http_503"], 1)
        self.assertEqual((row["sent"], row["dropped_capacity"], row["wrong"]), (10, 0, 0))
        self.assertEqual(row["http_503"], row["failed"])
        self.assertEqual(row["correct"] + row["failed"], 10)

    async def test_restart_cannot_hide_a_partial_measurement(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "_post", side_effect=RuntimeError):
            path = Path(tmp) / "summary.json"
            with self.assertRaises(RuntimeError):
                await bench.run(predict, len, photos(), TOLERANCE, stages=(("fault", 1, 80, True),), out=path)
            partial = json.loads(path.read_text())
            self.assertEqual(partial["state"], "interrupted")
            self.assertFalse(partial["schedule_ok"] or partial["all_correct"])
            self.assertEqual(partial["measured"]["unsent"], 10)


if __name__ == "__main__":
    unittest.main()
