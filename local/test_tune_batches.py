"""저장한 측정 결과 없이 배치 비교의 집계와 민감도 가정을 검사한다."""
import unittest

from simulate import ALB_HOURLY, GPU_HOURLY, points
from simulate_batches import LOAD, TICKS, simulate
from tune_batches import scenario, score, stage_stats, sweep


class TuneBatchTests(unittest.TestCase):
    def test_each_stage_agrees_with_existing_model(self):
        measured = {1: 85, 2: 103, 4: 135, 8: 236}
        config = dict(size=8, queue=0, wait_ms=35, adaptive=False)
        result = scenario(measured, config, .98, 1)
        for key, workers in (("normal", 8), ("outage", 7)):
            for stage in LOAD:
                single = simulate(measured, stage=stage, workers=workers, **config)
                row = result[key][stage]
                for field in ("sent", "within_limit", "fraction", "latency_ms"):
                    self.assertEqual(row[field], single[field])
                self.assertEqual(row["batch3_images"], 3 * single["batches"].get(3, 0))

    def test_pooled_latency_and_failure_stage(self):
        # 5단계 장애를 가정하면 나머지 네 단계 중 4단계가 응답의 99% 이상이다.
        hist = {s: {1000: 1} for s in LOAD}
        hist["4"] = {100000: 1000}
        hist["5"] = {9000000: 9999}
        normal = {s: dict(fraction=1) for s in LOAD}
        normal["5"] = dict(fraction=0)
        outage = {"5": dict(within_limit=100000, fraction=.75)}
        seconds = sum(duration for _, duration in LOAD.values())
        usd = (8 * GPU_HOURLY + ALB_HOURLY) * seconds / 3600
        cost = round(points(usd * 1000 / 101003, 20, 3), 2)
        self.assertEqual(score(normal, outage, hist, "5", 1), round(20 + 5 + 3 * 2.5 + 9 + cost, 2))

    def test_slow3_applies_to_unmeasured_size_only(self):
        config = dict(size=4, queue=1, wait_ms=2, adaptive=True)
        measured = {1: 10, 2: 20, 4: 40}
        reference = scenario(measured, config, 1, burst=3)
        slow = scenario(measured, config, 1, burst=3, slow3=True)
        self.assertEqual(reference["normal"]["3"]["latency_ms"]["p50_ms"], 32)
        self.assertEqual(slow["normal"]["3"]["latency_ms"]["p50_ms"], 42)
        measured[3] = 35
        direct = scenario(measured, config, 1, burst=3, slow3=True)
        self.assertEqual(direct["normal"]["3"]["latency_ms"]["p50_ms"], 37)

    def test_no_completed_requests(self):
        row, hist = stage_stats({1: 11000 * TICKS}, "1", 8, 1, 1, 1, 2, True)
        self.assertEqual(row["within_limit"], 0)
        self.assertEqual(hist, {})

    def test_sweep_measured_sizes_and_validation(self):
        def measurement(n):
            return dict(device="cuda:0", profile="direct", precision="fp16", runtime={}, folded=308,
                        n=64, seed=233, batch=n, threads=2, accuracy=1 if n == 1 else 63 / 64,
                        wrong=0 if n == 1 else 1, ms_per_image={}, decode_ms_per_image=1, partial_images=0,
                        full_batch_model=dict(images_per_second=10, samples=64 // n, p50_ms=95, p95_ms=110))

        report = dict(runtime={}, results=[measurement(n) for n in (1, 4)])
        result = sweep(report, waits=[2], bursts=[1])
        self.assertEqual(result["assumed_accuracy"], 63 / 64)
        self.assertEqual({r["policy"]["size"] for r in result["ranked"]}, {1, 4})
        self.assertEqual(len(result["ranked"]), 6)
        scores = [r["mean_72"] for r in result["ranked"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        extra = sweep(report, waits=[2], bursts=[1], overload_wait_ms=35)
        self.assertEqual(len(extra["ranked"]), 2)
        for row in extra["ranked"]:
            self.assertEqual(row["policy"]["wait_from"], "rejected")
            self.assertEqual(row["policy"]["queue"], 0)
            self.assertTrue(row["policy"]["adaptive"])
        for kwargs in (dict(waits=[51]), dict(accuracy=.91), dict(bursts=[0]), dict(profile="other")):
            with self.assertRaises(ValueError):
                sweep(report, **kwargs)


if __name__ == "__main__":
    unittest.main()
