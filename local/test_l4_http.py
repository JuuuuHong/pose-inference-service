"""실제 모델과 정답 파일 없이 루프백의 요청 순서, 오류 처리, 발송 시한을 검사한다."""
import asyncio
import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web

if __package__:
    from . import l4_http
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
    import l4_http


def points(n):
    return [[n, 1]] * 133, [[2, 3, n]] * 133


class Model:
    def det_input(self, data):
        return dict(inputs=data["img"], data_samples=SimpleNamespace(set_metainfo=lambda v: None))

    def __call__(self, images, *, prepared=None):
        if prepared is not None:
            images = [item["inputs"] for item in prepared]
        return [points(n) for n in images]


class StageTest(unittest.IsolatedAsyncioTestCase):
    async def test_warmup_separated_from_limited_request_count(self):
        order = []
        def warm():
            order.append("예열")
        result = await self.stage(warmup=warm, admission_ms=350, on_ready=lambda: order.append("준비"))
        self.assertEqual(order, ["예열", "준비"])
        self.assertEqual(result["admission_ms"], 350)
        self.assertGreater(result["ready_s"], 0)
        self.assertEqual(result["sent"], 6)
        self.assertEqual(sum(k * v for k, v in result["batches"].items()), 6)

    async def stage(self, **options):
        self.raw = []

        def decode(blob):
            self.raw.append(blob)
            return blob[-1]

        defaults = dict(model=Model(), decode=decode, blobs=[b"\xff\xd8" + bytes([n]) for n in range(3)],
                        batch=4, queue=1, overload_wait_ms=0, prefetch=False, rps=100, seconds=.06,
                        deadline=time.monotonic() + 3)
        return await l4_http.run_stage(**{**defaults, **options})

    async def test_random_comments_and_circular_order_with_prefetch(self):
        result = await self.stage(offset=5, prefetch=True)
        self.assertTrue(result["schedule_ok"])
        self.assertEqual((result["sent"], result["planned"]), (6, 6))
        self.assertEqual(sum(k * n for k, n in result["batches"].items()), 6)
        self.assertEqual(result["status_codes"], {200: 6})
        self.assertEqual([row[0] for row in result["records"]], [2, 0, 1, 2, 0, 1])
        for index, status, latency, xy, xyz in result["records"]:
            self.assertEqual(status, 200)
            self.assertGreater(latency, 0)
            self.assertEqual((xy, xyz), points(index))
        self.assertTrue(all(len(b) == 23 and b[:6] == b"\xff\xd8\xff\xfe\x00\x12" for b in self.raw))
        self.assertEqual(len({b[6:22] for b in self.raw}), 6)
        json.dumps(result, allow_nan=False)

    async def test_per_request_batches(self):
        from collections import Counter
        result = await self.stage(trace_batches=True)
        trace = result["request_batches"]
        self.assertEqual(len(trace), result["planned"])
        self.assertEqual(Counter(trace), {n: n * cnt for n, cnt in result["batches"].items()})
        self.assertTrue(all(row[1] == 200 for row in result["records"]))

    async def test_rate_switch_uses_both_precisions_in_order(self):
        result = await self.stage(batch=8, queue=0, overload_wait_ms=35, low_model=Model(),
                                  rps=25, seconds=.48)
        self.assertTrue(result["schedule_ok"])
        self.assertEqual(result["lanes"], {"fp32": 5, "fp16": 7})
        self.assertEqual(result["status_codes"], {200: 12})
        for index, status, _, xy, xyz in result["records"]:
            self.assertEqual(status, 200)
            self.assertEqual((xy, xyz), points(index))

    async def test_overload_preserves_http_status_and_request_order(self):
        def slow(images):
            time.sleep(.12)
            return [points(n) for n in images]

        result = await self.stage(model=slow, batch=1, queue=0, overload_wait_ms=2)
        self.assertTrue(result["schedule_ok"])
        self.assertIn(200, result["status_codes"])
        self.assertIn(503, result["status_codes"])
        self.assertEqual([row[0] for row in result["records"]], [0, 1, 2, 0, 1, 2])
        for index, status, _, xy, xyz in result["records"]:
            self.assertEqual((xy, xyz), points(index) if status == 200 else (None, None))

    async def test_schedule_keeps_one_session_and_continuous_indices(self):
        targets = list(l4_http._targets(((21, 10), (24, 10), (21, 10))))
        self.assertEqual(len(targets), 660)
        self.assertEqual((targets[0], targets[210], targets[450]), (0, 10, 20))
        schedule = ((50, .04), (100, .03), (50, .04))
        with patch.object(l4_http, "create_app", wraps=l4_http.create_app) as create, \
                patch.object(l4_http, "_post", wraps=l4_http._post) as post:
            result = await self.stage(rate_schedule=schedule, rps=0, seconds=None, offset=1)
        create.assert_called_once()
        calls = [call.args for call in post.await_args_list]
        self.assertTrue(all(args[0] is calls[0][0] for args in calls))
        self.assertEqual([a[4] for a in calls], list(range(7)))
        for call, expected in zip(calls, (0, .02, .04, .05, .06, .07, .09), strict=True):
            self.assertAlmostEqual(call[5] - calls[0][5], expected, places=6)
        self.assertTrue(result["schedule_ok"])
        self.assertGreaterEqual(result["elapsed_s"], .11)
        self.assertEqual((result["sent"], result["planned"]), (7, 7))
        self.assertEqual([r[0] for r in result["records"]], [1, 2, 0, 1, 2, 0, 1])

    async def test_schedule_keeps_inflight_work_across_rate_change(self):
        def slow(images):
            time.sleep(.12)
            return [points(n) for n in images]

        result = await self.stage(model=slow, batch=1, queue=0,
                                  rate_schedule=((50, .02), (100, .02), (50, .02)))
        self.assertEqual([row[1] for row in result["records"]], [200, 503, 503, 503])

    async def test_schedule_uses_one_deadline_and_tracks_late_second_segment(self):
        schedule = ((5, .2), (10, .1), (5, .2))
        result = await self.stage(rate_schedule=schedule, deadline=time.monotonic() + .12)
        self.assertTrue(result["expired"])
        self.assertFalse(result["schedule_ok"])
        self.assertEqual((result["sent"], result["planned"]), (1, 3))
        response = ([0, 503, 1, None, None], 0)
        delayed = ([1, 503, 1, None, None], 1.1)
        with patch.object(l4_http, "_post", side_effect=[response, delayed]):
            late = await self.stage(rate_schedule=((50, .02), (100, .01)))
        self.assertEqual(late["max_send_lag_ms"], 1100)
        self.assertFalse(late["schedule_ok"])
        for invalid in ((), ((1, 1), (2, 0)), ((5, .01),), ((1,),), ((1, float("nan")),)):
            with self.assertRaises(ValueError):
                await self.stage(rate_schedule=invalid)

    async def test_bad_id_shape_json_and_nonfinite_keep_200(self):
        async def invalid(request):
            rid = request.headers["X-Request-Id"]
            await request.read()
            xy, xyz = points(7)
            if rid.endswith("0"):
                rid = "unrelated"
            elif rid.endswith("1"):
                xy.pop()
            elif rid.endswith("2"):
                xyz[0] = [1, 2]
            elif rid.endswith("3"):
                xyz[0][0] = float("inf")
            else:
                return web.Response(text="invalid")
            return web.json_response(dict(request_id=rid, keypoints_2d=xy, keypoints_3d=xyz))

        app = web.Application()
        app.router.add_post("/infer", invalid)
        with patch.object(l4_http, "create_app", return_value=app):
            result = await self.stage()
        self.assertEqual(result["status_codes"], {200: 6})
        self.assertTrue(all(row[3:] == [None, None] for row in result["records"]))

    async def test_expired_stage_does_not_start_server_and_partial_stops_sending(self):
        with patch.object(l4_http, "TestServer", side_effect=AssertionError):
            result = await self.stage(deadline=time.monotonic() - 1)
        self.assertTrue(result["expired"])
        self.assertFalse(result["schedule_ok"])
        self.assertEqual((result["records"], result["sent"], result["planned"]), ([], 0, 6))
        partial = await self.stage(rps=3, seconds=1, deadline=time.monotonic() + .2)
        self.assertTrue(partial["expired"])
        self.assertFalse(partial["schedule_ok"])
        self.assertEqual((partial["sent"], partial["planned"]), (1, 3))

    async def test_timeout_does_not_report_valid_coordinates(self):
        async def pending(request):
            await asyncio.sleep(2)
            return web.Response()

        app = web.Application()
        app.router.add_post("/infer", pending)
        with patch.object(l4_http, "create_app", return_value=app), patch.object(l4_http, "TIMEOUT", .08):
            result = await self.stage(seconds=.01)
        self.assertEqual(result["status_codes"], {0: 1})
        self.assertEqual(result["records"][0][3:], [None, None])
        self.assertFalse(result["expired"])

    async def test_schedule_lag_and_invalid_inputs(self):
        with patch.object(l4_http, "_post", return_value=([0, 503, 1, None, None], 1.001)):
            result = await self.stage(seconds=.01)
        self.assertFalse(result["schedule_ok"])
        self.assertEqual(result["max_send_lag_ms"], 1001)
        for invalid in (dict(blobs=[]), dict(blobs=[b"bad"]), dict(blobs=[b"\xff\xd8"] * 1001),
                        dict(rps=0), dict(offset=-1), dict(seconds=float("nan"))):
            with self.assertRaises(ValueError):
                await self.stage(**invalid)


if __name__ == "__main__":
    unittest.main()
