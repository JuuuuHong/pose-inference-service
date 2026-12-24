"""모델 파일 없이 루프백 HTTP 요청과 부하별 정답 집계를 검증한다."""
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

if __package__:
    from . import bench_model as bench
else:
    import bench_model as bench


class SummaryTest(unittest.TestCase):
    def test_device_flags_reject_incompatible_modes_before_loading_models(self):
        cuda = ["--device", "cuda:0", "--profile", "direct"]
        graphs = ["--detector-graph", "--pose-graph", "--batch-pixels"]
        for flags in (["--compile-features"], ["--detector-graph"], cuda + ["--pose-graph"],
                      cuda + ["--preconvert-half"], cuda + graphs + ["--compile-features"],
                      cuda + graphs + ["--batch", "17"], cuda + graphs + ["--sweep", "1", "2", "3", "4", "5", "6", "7"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.parse_args(flags)
        args = bench.parse_args(cuda + graphs + ["--preconvert-half", "--precision", "fp16"])
        self.assertEqual(bench.device_options.options(args, [3]), dict(
            graph_batches=[3], pose_graph_batches=[3], batch_pixels=True, preconvert_half=True))
        self.assertTrue(bench.parse_args(cuda + ["--compile-features"]).compile_features)

    def test_both_graphs_must_replay_each_complete_batch(self):
        opts = bench.device_options
        args = bench.parse_args(["--device", "cuda:0", "--profile", "direct", "--detector-graph",
                                 "--pose-graph", "--batch-pixels", "--sweep", "1", "3"])
        args.limit = 7

        def graph():
            return SimpleNamespace(captured_batches=(1, 3), failed_batches=(), replays={1: 1, 3: 2})

        det, pose = graph(), graph()
        model = SimpleNamespace(det_graph=det, pose_graph=pose)
        graphs = opts.captured(model, args, [3, 1])
        initial = opts.counters(graphs)
        det.replays[3] += 2
        pose.replays[3] += 1
        with self.assertRaisesRegex(RuntimeError, "pose"):
            opts.report(model, args, graphs, initial, size=3)
        pose.replays[3] += 1
        for instance in (det, pose):
            instance.replays[1] += 1
        self.assertEqual(opts.report(model, args, graphs, initial, size=3),
                         dict(full_batch_graph_replays=2, full_batch_pose_graph_replays=2))
        self.assertEqual(opts.report(model, args, graphs, initial)["pose_graph_replays"], {1: 1, 3: 2})
        pose.failed_batches = (3,)
        with self.assertRaises(RuntimeError):
            opts.report(model, args, graphs, initial)
        det.captured_batches = (1,)
        with self.assertRaisesRegex(RuntimeError, "detector"):
            opts.captured(model, args, [1, 3])

    def test_rank_balances_rates_and_filters_low_accuracy(self):
        def trial(size, slow, fast, wrong=0):
            return dict(batch=size, stages=[
                dict(schedule_ok=True, sent=total, judged=ok + wrong, counts={"ok": ok},
                     success_rate=ok / total, p95_ms=10 * size if ok else None)
                for ok, total in ((slow, 10), (fast, 100))])

        # 1은 고부하 처리 건수가 높고 2는 두 구간의 평균 성공률이 높다.
        trials = [trial(1, 4, 100), trial(2, 10, 60), trial(3, 6, 96, 4), trial(4, 0, 100)]
        result = bench.rank_batches(trials)
        self.assertEqual(result["selected_batch"], 2)
        self.assertFalse(result["summaries"][2]["eligible"])
        self.assertFalse(result["summaries"][3]["eligible"])
        trials[0]["stages"][0]["schedule_ok"] = False
        self.assertFalse(bench.rank_batches(trials)["valid"])
        self.assertIsNone(bench.rank_batches(trials)["selected_batch"])

    def test_rank_prefers_consistent_round_before_latency(self):
        def trial(size, ok):
            stage = dict(schedule_ok=True, sent=10, judged=ok, counts={"ok": ok},
                         success_rate=ok / 10, p95_ms=10 * size)
            return dict(batch=size, stages=[stage])
        trials = [trial(1, 10), trial(2, 8), trial(2, 8), trial(1, 7)]
        self.assertEqual(bench.rank_batches(trials)["selected_batch"], 2)

    def test_only_judged_responses_contribute_to_accuracy(self):
        outcomes = [("ok", 200), ("wrong", 200), ("bad_format", 200), ("id_mismatch", 200),
                    ("conn_error", 0), ("http_error", 503), ("http_error", 504), ("timeout", 0)]
        rows = [(n / 8, 10125 if n == 7 else 20, outcome, code, f"p0-{n}", "")
                for n, (outcome, code) in enumerate(outcomes)]
        stage = bench.summarize(rows[::-1], 8, 1, .875)
        self.assertTrue(stage["schedule_ok"])
        self.assertEqual(stage["judged"], 4)
        self.assertEqual(stage["accuracy"], .25)
        self.assertEqual(stage["success_rate"], .125)
        self.assertEqual(stage["elapsed_s"], 11)
        self.assertEqual(stage["correct_rps"], round(1 / 11, 4))
        self.assertEqual(stage["p99_ms"], 20)
        self.assertEqual((stage["http_503"], stage["http_504"]), (1, 1))

    def test_schedule_requires_unique_complete_on_time_requests(self):
        first = (0, 2, "ok", 200, "p0-0", "")
        for rows in ([first], [first, first], [first, (1.501, 2, "ok", 200, "p0-1", "")]):
            self.assertFalse(bench.summarize(rows, 2, 1, .5)["schedule_ok"])
        boundary = (1.5, 2, "ok", 200, "p0-1", "")
        self.assertTrue(bench.summarize([boundary, first], 2, 1, .5)["schedule_ok"])

    def test_no_response_has_no_latency_or_accuracy(self):
        stage = bench.summarize([(0, 1, "http_error", 503, "p0-0", "")], 1, 1, .001)
        for key in ("accuracy", "p50_ms", "p95_ms", "p99_ms", "max_ms"):
            self.assertIsNone(stage[key])
        self.assertEqual(stage["success_rate"], 0)
        self.assertEqual(stage["correct_rps"], 0)

    def test_ten_second_boundary_applies_to_all_200_responses(self):
        rows = [(0, 10000, "ok", 200, "p0-0", ""), (.5, 10001, "wrong", 200, "p0-1", "")]
        stage = bench.summarize(rows, 2, 1, .5)
        self.assertEqual(stage["counts"]["timeout"], 1)
        self.assertEqual(stage["accuracy"], 1)
        self.assertEqual(stage["success_rate"], .5)

    def test_local_only_and_explicit_device(self):
        self.assertEqual(bench.parse_args([]).device, "cpu")
        self.assertTrue(bench.parse_args(["--batch-pixels", "--profile", "direct"]).batch_pixels)
        self.assertEqual(bench.parse_args(["--queue", "0", "--overload-wait-ms", "35"]).overload_wait_ms, 35)
        self.assertEqual(bench.parse_args(["--native", "packed"]).profile, "filtered")
        self.assertEqual(bench.parse_args(["--device", "cuda:0", "--precision", "fp16"]).device, "cuda:0")
        for args in (["--url", "http://127.0.0.1"], ["--precision", "fp16"], ["--rps", "inf"], ["--batch-pixels"],
                     ["--rps", ".1", "--duration", "1"], ["--native", "packed", "--device", "cuda:0"],
                     ["--overload-wait-ms", "35"], ["--queue", "0", "--overload-wait-ms", "51"],
                     ["--queue", "0", "--overload-wait-ms", "35", "--fixed-wait"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.parse_args(args)

    def test_native_cli_prints_one_json_object(self):
        class LocalModel:
            def __init__(self, packed):
                self.packed = packed

            def warmup(self):
                print("모델 예열", self.packed)

            def __call__(self, values):
                return [([[0, 0]] * 133, [[0, 0, 0]] * 133) for _ in values]

        module = SimpleNamespace(NativeCPU=LocalModel, decode_jpeg=len)
        expected = dict(k2=[[0, 0]] * 133, k3=[[0, 0, 0]] * 133)
        items = [(b"\xff\xd8\xff", expected)] * 1000
        tolerance = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)
        cli = ["bench_model.py", "--native", "packed", "--rps", "1", "--duration", "1"]
        output, diagnostics = io.StringIO(), io.StringIO()
        with (patch.object(sys, "argv", cli), patch.dict(sys.modules, native_cpu=module),
              patch.object(bench.loadtool, "load_answers", return_value=(items, tolerance)),
              redirect_stdout(output), redirect_stderr(diagnostics)):
            self.assertEqual(bench.main(), 0)
        self.assertIn("모델 예열 True", diagnostics.getvalue())
        report = json.loads(output.getvalue())
        self.assertEqual(report["settings"]["device"], "cpu")
        self.assertEqual(report["stages"][0]["counts"]["ok"], 1)


class BenchmarkTest(unittest.IsolatedAsyncioTestCase):
    async def test_sweep_pairs_inputs_and_reverses_order(self):
        args = bench.parse_args(["--sweep", "1", "4", "--rps", "1", "--duration", "1"])
        items = list(range(20))
        with patch.object(bench, "benchmark", return_value=[]) as mock, redirect_stderr(io.StringIO()):
            trials = await bench.compare_batches(None, None, items, None, args)
        self.assertEqual([r["batch"] for r in trials], [1, 4, 4, 1])
        images = [c.args[2] for c in mock.await_args_list]
        self.assertEqual(images[0], images[1])
        self.assertEqual(images[2], images[3])
        self.assertNotEqual(images[0], images[2])
        self.assertEqual(items, list(range(20)))

    async def test_official_client_replays_each_rate_with_real_http(self):
        def coordinates(n):
            return [[n, 1]] * 133, [[n, 2, 3]] * 133

        def predict(values):
            return [coordinates(n) if n == 1 else ([], []) for n in values]

        # JPEG 주석은 매번 달라진다. 모의 디코더는 마지막 바이트만 읽는다.
        items = [(b"\xff\xd8" + bytes([n]), dict(zip(("k2", "k3"), coordinates(n)))) for n in (1, 2)]
        tolerance = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)
        with patch.object(bench.loadtool, "run_load", wraps=bench.loadtool.run_load) as load:
            stages = await bench.benchmark(predict, lambda raw: raw[-1], items, tolerance,
                                           [1, 2], 1, batch_size=2)
        self.assertEqual(load.await_count, 2)
        for call in load.await_args_list:
            self.assertEqual(urlsplit(call.args[0]).hostname, "127.0.0.1")
        self.assertTrue(all(s["schedule_ok"] for s in stages))
        self.assertEqual(stages[0]["correct_rps"], 1)
        self.assertEqual(stages[0]["batches"], {1: 1})
        self.assertEqual(stages[1]["counts"]["bad_format"], 1)
        self.assertEqual(stages[1]["success_rate"], .5)
        self.assertEqual(stages[1]["accuracy"], .5)
        json.dumps(stages, allow_nan=False)

    async def test_missing_answer_cannot_be_scored_as_correct(self):
        with self.assertRaises(ValueError):
            await bench.benchmark(None, None, [(b"\xff\xd8", None)], {}, [1], 1)
