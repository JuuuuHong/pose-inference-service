"""인공 지연과 보고서만 사용해 동적 배치와 빠른 계산을 검증한다."""
import unittest

from capacity import Pool
from simulate_batches import TICKS, compare, curves, interpolate, simulate, worker


def measurement(size, precision="fp32"):
    return dict(device="cuda:0", profile="compact", precision=precision, threads=2, folded=308,
                seed=233, n=64, batch=size, partial_images=0, wrong=0, accuracy=1,
                runtime={"device_name": "L4"}, ms_per_image={}, decode_ms_per_image=1,
                full_batch_model=dict(samples=64 // size, images_per_second=25 * size,
                                      p50_ms=38, p95_ms=45))


class DynamicBatchTests(unittest.TestCase):
    def test_report_groups_and_decode(self):
        rows = [measurement(k, f) for k in (1, 2, 4, 8, 16) for f in ("fp32", "fp16")]
        source = dict(runtime=rows[0]["runtime"], results=rows)
        result = compare(source)
        self.assertEqual([g["precision"] for g in result["results"]], ["fp32", "fp16"])
        first = result["results"][0]
        self.assertEqual(first["samples"][16], 4)
        self.assertEqual(first["measured_batch_ms"][4], 44)
        self.assertEqual(next(curves(source, "p95"))[2][4], 49)
        self.assertEqual(len(first["runs"]), 10)
        self.assertEqual(first["runs"][0]["delta_vs_batch1"], 0)
        rows[0]["runtime"] = {"device_name": "other"}
        with self.assertRaises(ValueError):
            compare(source)

    def test_baseline_matches_serial_pool(self):
        # 단일 워커에서 대기 한 건까지 허용하는 기존 직렬 모델과 비교한다.
        for queue in (0, 1):
            pool = Pool(1, 1.25, queue)
            ok = sum(pool.reserve(i * .6)[0] == 200 for i in range(500))
            row = simulate({1: 800}, 1, workers=1, stage="1", queue=queue)
            self.assertEqual(row["within_limit"], ok)
            self.assertEqual(row["rejected"], 500 - ok)
            self.assertEqual(row["batches"], {1: ok})

    def test_stage3_eight_and_seven_workers(self):
        measured = {1: 45, 2: 65}
        self.assertEqual(simulate(measured, 1, 8)["within_limit"], 50000)
        self.assertLess(simulate(measured, 1, 7)["within_limit"], 50000)
        two = simulate(measured, 2, 7)
        self.assertEqual(two["within_limit"], 50000)
        self.assertGreater(two["batches"][2], 0)

    def test_wait_boundary_and_burst_overflow(self):
        measured = {1: 10, 2: 16}
        immediate = simulate(measured, 2, wait_ms=48)
        self.assertEqual(immediate["batches"], {1: 50000})
        fixed = simulate(measured, 2, wait_ms=48, adaptive=False)
        self.assertEqual(fixed["batches"], {2: 25000})
        self.assertEqual(fixed["latency_ms"]["p95_ms"], 64)
        overflow = simulate(measured, 2, queue=0, burst=5)
        self.assertEqual(overflow["rejected"], 30000)

    def test_linear_interpolation_only_between_measurements(self):
        measured = {1: 10, 2: 15, 4: 25}
        self.assertEqual(interpolate(measured)[3], 20)
        result = simulate(measured, 4, burst=3)
        self.assertEqual(result["interpolated_images"], 49992)
        self.assertEqual(result["latency_ms"]["p50_ms"], 22)
        for data, size in [({2: 25}, 2), ({1: 10}, 2), ({1: float("nan")}, 1)]:
            with self.assertRaises(ValueError):
                simulate(data, size)

    def test_internal_deadline_and_external_limit(self):
        kwargs = dict(size=1, stage="1", queue=0)
        self.assertEqual(simulate({1: 10000}, timeout_ms=10000, **kwargs)["timeout"], 0)
        early = simulate({1: 10000}, **kwargs)
        late = simulate({1: 10001}, **kwargs)
        self.assertGreater(early["timeout"], 0)
        self.assertEqual(early["projected_over_10s"], 0)
        self.assertEqual(late["projected_over_10s"], late["timeout"])
        self.assertIsNone(late["latency_ms"])

    def test_expired_waiters_and_non_cancellable_running_work(self):
        # 0초 시작 작업은 12초까지 실행된다. 1초 대기 요청은 10.5초에 만료된다.
        counts = worker(13, 1000 * TICKS, {1: 12000 * TICKS}, 1, 0, 2, True, 9500 * TICKS, 1)
        self.assertEqual(counts["batch", 1], 2)
        self.assertEqual(counts["over_10s"], 2)
        self.assertEqual(counts["timeout"], 4)
        self.assertEqual(counts["rejected"], 9)

    def test_extend_only_after_rejection_while_running(self):
        times = {1: 5 * TICKS, 2: 6 * TICKS, 3: 8 * TICKS, 4: 10 * TICKS}

        def batches(count, size, mode):
            return worker(count, TICKS, times, size, 2 * TICKS, size, True, 9500 * TICKS, 1,
                          recent_ms=100, recent_wait_ms=3, wait_from=mode)

        # t=0 단건 실행. 두 요청이 대기해도 거절이 없어 t=5에 바로 실행한다.
        quiet = batches(3, 4, "rejected")
        self.assertEqual(quiet["us", 10000], 1)
        self.assertEqual(batches(3, 4, "free")["us", 13000], 1)
        # t=1에 두 번째 자리가 찬다. t=5에 합류한 한 건과 함께 두 건을
        # t=11까지 실행한다. 종료 후 마지막 단건은 거절 이력으로 3ms 기다린다.
        busy = batches(12, 2, "rejected")
        self.assertEqual(busy["batch", 1], 2)
        self.assertEqual(busy["batch", 2], 1)
        self.assertEqual(busy["rejected"], 8)
        self.assertEqual(busy["us", 8000], 1)
        self.assertEqual(busy["us", 5000], 1)

    def test_recent_fast_path_and_idle_gap(self):
        times = {k: (70 + 20 * k) * TICKS for k in range(1, 9)}
        for mode in ("queued", "free", "rejected"):
            for burst, spacing in ((1, 1), (2, 5), (3, 48), (1, 190), (1, 191)):
                args = (1200, spacing * TICKS, times, 8, 2 * TICKS, 8, True, 9500 * TICKS, burst)
                result = worker(*args, recent_ms=100, wait_from=mode)
                self.assertEqual(result, worker(*args, recent_ms=100, wait_from=mode, fast=False))
                if spacing == 191:
                    self.assertEqual(result["us", 90000], 1200)
                if spacing == 190 and mode == "free":
                    self.assertEqual(result["us", 125000], 1199)
        for opts in (dict(queue=1, recent_ms=100), dict(queue=0, recent_ms=-1),
                     dict(queue=0, recent_ms=100, recent_wait_ms=51), dict(queue=0, wait_from="bad")):
            with self.assertRaises(ValueError):
                simulate({1: 90}, 1, **opts)

    def test_fast_forward_matches_request_by_request(self):
        for burst, ms in [(1, 80), (3, 240), (5, 14001)]:
            args = dict(measured={1: ms, 4: 1.5 * ms}, size=4, burst=burst, workers=7)
            self.assertEqual(simulate(**args), simulate(fast=False, **args))
        peak = simulate({1: 40, 4: 80}, 4, stage="5")
        self.assertEqual(peak["within_limit"] + peak["timeout"] + peak["rejected"], 1800000)


if __name__ == "__main__":
    unittest.main()
