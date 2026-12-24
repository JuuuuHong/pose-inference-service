"""GPU와 실제 사진 없이 두 TensorRT 경로의 실행 근거와 변조 거부를 검사한다."""
from collections import Counter
from copy import deepcopy
import json
import unittest

import dual_evidence as judge
import dual_runtime
import l4_dual_report
from l4_endurance_report import Responses
import l4_plan as plan
import l4_refine_report as refine
import request_rate
import trt_accuracy
import trt_pipeline


RUNTIME = dict(torch="2.5.1+cu124", cuda="12.4", onnxruntime="1.20.2", tensorrt="10.4.0",
               tf32_override="0", architecture="x86_64", device="NVIDIA L4")


def _stage(config, name, sizes):
    level, maximum, optimum = (config[k] for k in ("optimization_level", "maximum", "optimum"))
    capture = trt_pipeline.captures(config)
    precision = config.get(name + "_precision", "fp16")
    source = trt_accuracy.SOURCE[name]
    width = 36 if name == "det" else 133 * 12
    info = dict(runtime=dict(RUNTIME, gpu=RUNTIME["device"], onnx="1.17.0"),
                options=dict(precision=precision, maximum=maximum, optimum=optimum,
                             optimization_level=level, workspace_mib=1024),
                inspected_batch=optimum, engine_reused=False, cache_hit=False,
                profile=[[n, *trt_accuracy.base.INPUT[name]] for n in (1, optimum, maximum)],
                formats=dict(fp16_conv_io=int(precision == "fp16"), fp32_conv_io=1),
                tf32=False, int8=False, dedicated_stream=True, input_dtype="uint8", output_dtype="float32",
                engine_sha256=("a" if precision == "fp32" else "b") * 64, graph_sha256=source,
                engine_bytes=100, captured_batches=list(capture), context_count=len(capture) + 1,
                summary_bytes=width, raw_bytes_per_image=refine.FIELDS[name])
    scope = config[name + "_scope"]
    if scope:
        receipt = dict(model=name, scope=scope, tf32=False, precision_constraints="obey",
                       optimization_level=level, fp32_targets=1, source_sha256=source)
        inspection = dict(receipt, batch=optimum, conflicting_io=[], accumulation_verified=False,
                          inconclusive=[], fp16_conv_io=1, complete_io_evidence=True, confirmed_fp32_io=["out"])
        info["selective"] = dict(receipt=dict(receipt, targets=[["tag", "CONVOLUTION", "out"]]),
                                 inspection=inspection, policy_sha256=trt_accuracy.policy_sha256(scope))
    n = sum(sizes)
    dense = int(bool(n) and name == "det")
    actual = dict(batches=dict(Counter(sizes)), images=n, dense_images=dense,
                  input_bytes=refine.PIXELS[name] * n, read_bytes=width * n + dense * refine.FIELDS[name],
                  graph_replays=dict(Counter(s for s in sizes if s in capture)))
    return info, actual


def _engine(config, sizes):
    maximum = config["maximum"]
    feed = dict(pinned=True, maximum=maximum, detector_bytes=refine.PIXELS["det"] * maximum,
                pose_bytes=refine.PIXELS["pose"] * maximum, scratch_bytes=refine.PIXELS["pose"])
    placement = dict(fast={}, input=feed, reference=None, reference_reused=False)
    n = sum(sizes)
    counts = dict(batches=len(sizes), received=n, detected=n, first=n, completed=n, failed_batches=0,
                  selected=0, repeated=0, replaced=0, retry_batches=0)
    stats = dict(rule="off", calls=counts, reasons={}, retry_batch=config["retry"],
                 selected_fraction=0.0 if n else None, retry_fraction=0.0 if n else None,
                 batches=dict(det=dict(Counter(sizes)), pose=dict(Counter(sizes)), retry={}))
    execution = dict(fast={}, reference=None, fallback=stats)
    for stage in ("det", "pose"):
        placement["fast"][stage], execution["fast"][stage] = _stage(config, stage, sizes)
        _, warmup = _stage(config, stage, range(1, maximum + 1))
        placement["fast"][stage]["warmup"] = warmup
    return placement, execution


def fixture(kind="validation", name="dual-head", policy="split"):
    config = dual_runtime.profiles()[name]
    task = dict(kind=kind, name=name, batch=config["maximum"])
    groups = {mode: [] for mode in request_rate.MODES}
    routes = request_rate.Routes("normal", "busy")

    def run(size):
        groups[routes.choose(size)].append(size)
        routes.complete(size, 0)

    if kind in ("validation", "screen"):
        task["n"] = plan.COUNT
        if kind == "screen":
            for _ in range(request_rate.ENTER_COUNT):
                routes.arrival(0)
        for _ in range(250):
            run(4)
        data = dict(predictions=[None] * 1000, model_ms=[12.] * 250, decode_ms=[1.] * 250)
    else:
        # 2장 처리 후 10번째 도착에서 혼잡해진다. 거절 4건과 회복한 뒤의 2장도 집계한다.
        task["policy"] = dict(dual_runtime.policies(name))[policy]
        total = sum(rate * seconds for rate, seconds in plan.TRANSITION) if kind == "transition" else 12
        for i in range(10):
            routes.arrival(i * .01)
            if i == 1:
                run(2)
        run(4)
        for i in range(10, total):
            routes.arrival(1. + (i - 10) / 20)
        run(2)
        trace = [2, 2] + [0] * 4 + [4] * 4 + [2, 2] + [0] * (total - 12)
        rows = [[i, 200 if n else 503] for i, n in enumerate(trace)]
        data = dict(sent=total, planned=total, ready_s=.5, elapsed_s=1. + (total - 9) / 20,
                    admission_ms=0, expired=False,
                    schedule_ok=True, max_send_lag_ms=1., batches={2: 2, 4: 1},
                    status_codes=dict(Counter(row[1] for row in rows)), records=rows)
        if kind == "duration":
            task.update(kind="http", stage="duration")
            data["elapsed_s"] = 2220.
            data["records"] = Responses()
            data["records"].add(rows)
        else:
            data["request_batches"] = trace
            if kind == "http":
                task.update(stage="normal", rps=12, seconds=1)
    execution = dict(routes=routes.report(), batches={}, engines={})
    placement = {}
    for mode, sizes in groups.items():
        placement[mode], execution["engines"][mode] = _engine(config[mode], sizes)
        execution["batches"][mode] = dict(Counter(sizes))
    observed = dict(placement=placement, execution=execution, startup_s=60., peak_allocated_mib=600.)
    return dict(config=deepcopy(config), observed=observed, task=task, runtime=RUNTIME.copy(), data=data), config


def _scheduled(times, elapsed_s, offset=0):
    """실제 도착 감시기로 한 장씩 처리한 HTTP 결과를 만든다."""
    record, config = fixture("http")
    routes = request_rate.Routes("normal", "busy")
    groups = {mode: [] for mode in request_rate.MODES}
    for t in times:
        routes.arrival(t)
        groups[routes.choose(1)].append(1)
        routes.complete(1, 0)
    n = len(times)
    record["task"].update(rps=n / elapsed_s, seconds=elapsed_s)
    record["data"].update(planned=n, sent=n, elapsed_s=elapsed_s, status_codes={"200": n},
                          records=[[(offset + i) % plan.COUNT, 200] for i in range(n)],
                          request_batches=[1] * n, batches={1: n})
    actual = record["observed"]["execution"]
    actual["routes"] = routes.report()
    for mode, sizes in groups.items():
        actual["batches"][mode] = dict(Counter(sizes))
        _, actual["engines"][mode] = _engine(config[mode], sizes)
    return record, config


class TestEvidence(unittest.TestCase):
    def alter(self, pair, changes):
        record, expected = pair
        for path, value in changes:
            bad = deepcopy(record)
            *parents, key = path.split(".")
            node = bad
            for parent in parents:
                node = node[parent]
            node[key] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                judge.check_evidence(bad, expected)

    def test_direct_and_json_roundtrip_for_all_candidates(self):
        for name in dual_runtime.profiles():
            for kind in ("validation", "screen"):
                with self.subTest(name=name, kind=kind):
                    record, expected = fixture(kind, name)
                    before = deepcopy(record)
                    judge.check_evidence(record, expected)
                    self.assertEqual(record, before)
                    l4_dual_report.check_evidence(json.loads(json.dumps(record)))

    def test_schedule_and_direct_route(self):
        self.alter(fixture(), [
            ("task.n", 999), ("task.batch", 4.), ("data.predictions", []), ("data.model_ms", [10.]),
            ("data.decode_ms", [1.] * 249), ("observed.startup_s", True),
            ("observed.peak_allocated_mib", float("inf")), ("runtime.device", "NVIDIA T4"),
            ("config.service", "dual-scoped"), ("config.normal.capture", 1),
            ("config.busy.optimization_level", 1), ("observed.execution.routes.arrivals", 1),
        ])
        self.alter(fixture("screen"), [
            ("observed.execution.routes.arrivals", 11), ("observed.execution.routes.entered", 0),
            ("observed.execution.routes.rules.busy", "normal"),
        ])
        record, expected = fixture()
        record["task"]["kind"] = "screen"
        routes = record["observed"]["execution"]["routes"]
        routes.update(arrivals=10, entered=1, final="busy")
        with self.assertRaises(ValueError):
            judge.check_evidence(record, expected)

    def test_both_engines_are_required_even_when_idle(self):
        self.alter(fixture(), [
            ("observed.execution.engines.busy", {}), ("observed.execution.engines.busy.reference", {}),
            ("observed.execution.engines.busy.fallback.calls.first", 1),
            ("observed.execution.engines.busy.fallback.calls.batches", False),
            ("observed.execution.engines.busy.fallback.selected_fraction", 0.),
            ("observed.execution.engines.busy.fast.det.batches", {"4": 1}),
            ("observed.execution.engines.busy.fast.pose.input_bytes", False),
            ("observed.execution.engines.busy.fast.pose.read_bytes", 1),
            ("observed.execution.engines.busy.fast.det.graph_replays", {"3": 1}),
            ("observed.placement.busy.reference_reused", True),
            ("observed.placement.busy.fast.pose.profile", []),
            ("observed.placement.busy.fast.pose.warmup.graph_replays", {}),
            ("observed.placement.busy.fast.det.selective.policy_sha256", "0" * 64),
            ("observed.placement.busy.fast.det.engine_reused", True),
        ])

    def test_mandatory_warmup_and_independent_engine_plans(self):
        for stage in ("det", "pose"):
            for mode in ("normal", "busy"):
                record, expected = fixture()
                info = record["observed"]["placement"][mode]["fast"][stage]
                del info["warmup"]
                with self.subTest(stage=stage, mode=mode), self.assertRaises(ValueError):
                    judge.check_evidence(record, expected)
            record, expected = fixture("duration")
            placement = record["observed"]["placement"]
            placement["busy"]["fast"][stage]["engine_sha256"] = placement["normal"]["fast"][stage]["engine_sha256"]
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "동일한 엔진"):
                judge.check_evidence(record, expected)

    def test_scheduled_http_and_transition(self):
        # 소스 트리의 서버 코드 경로도 설정하는 클라이언트에서 발송 시간표만 가져온다.
        from l4_continuous import l4_http

        for key, task in l4_dual_report.suite.tests("dual-head"):
            if "split" not in key:
                continue
            with self.subTest(key=key):
                schedule = (plan.TRANSITION if task["kind"] == "transition"
                            else [(task["rps"], task["seconds"])])
                times = list(l4_http._targets(schedule))
                record, _ = _scheduled(times, sum(seconds for _, seconds in schedule), task["offset"])
                record["task"] = task
                l4_dual_report.check_evidence(record)
                routes = record["observed"]["execution"]["routes"]
                busy = task.get("stage") in ("high", "peak")
                self.assertEqual(routes["entered"], int(busy))
                self.assertEqual(routes["modes"]["busy"]["images"],
                                 len(times) - request_rate.ENTER_COUNT + 1 if busy else 0)

    def test_no_burst_at_exact_boundary(self):
        # 경계 직전까지 9건씩, 마지막 도착 시각이 정확히 0.6초로 반올림되는 경우다.
        times = [i * request_rate.ENTER_SECONDS for i in range(4) for _ in range(request_rate.ENTER_COUNT - 1)]
        record, expected = _scheduled(times, .6)
        self.assertEqual(record["observed"]["execution"]["routes"]["entered"], 0)
        judge.check_evidence(record, expected)
        record["data"]["elapsed_s"] = .599998
        with self.assertRaisesRegex(ValueError, "혼잡 전환"):
            judge.check_evidence(record, expected)

    def test_recovery_needs_quiet_time(self):
        delay = request_rate.LEAVE_SECONDS
        record, expected = _scheduled([0.] * request_rate.ENTER_COUNT + [delay], delay)
        routes = record["observed"]["execution"]["routes"]
        self.assertEqual((routes["entered"], routes["left"], routes["final"]), (1, 1, "normal"))
        judge.check_evidence(record, expected)
        record["data"]["elapsed_s"] = delay - 2e-6
        with self.assertRaisesRegex(ValueError, "평시로 복귀"):
            judge.check_evidence(record, expected)

    def test_rejections_also_force_a_burst(self):
        record, expected = _scheduled([i / 21 for i in range(210)], 10.)
        record["task"].update(rps=209, stage="high")
        data = record["data"]
        data.update(planned=2090, sent=2090, status_codes={"200": 210, "503": 1880})
        data["records"].extend([i % 1000, 503] for i in range(210, 2090))
        data["request_batches"].extend([0] * 1880)
        actual = record["observed"]["execution"]
        actual["routes"]["arrivals"] = 2090
        with self.assertRaisesRegex(ValueError, "혼잡 전환"):
            judge.check_evidence(record, expected)
        # 누적 도착에 따라 혼잡에 진입했어도 추가 배치를 수용하지 못할 수 있다.
        actual["routes"].update(entered=1, final="busy")
        judge.check_evidence(record, expected)

    def test_builder_transfers_replays_and_precision(self):
        self.alter(fixture("screen", "dual-norm"), [
            ("observed.placement.normal.fast.det.options.precision", "fp16"),
            ("observed.placement.normal.fast.det.formats.fp16_conv_io", 1),
            ("observed.placement.busy.fast.pose.options.optimization_level", 1),
            ("observed.placement.busy.fast.det.runtime.cuda", "12.2"),
            ("observed.placement.busy.fast.det.captured_batches", [True, 2, 3, 4]),
            ("observed.placement.busy.fast.det.selective.inspection.conflicting_io", ["out"]),
            ("observed.placement.busy.input.scratch_bytes", 0),
            ("observed.execution.engines.busy.fast.pose.graph_replays", {}),
            ("observed.execution.engines.busy.fast.det.dense_images", 0),
            ("observed.execution.engines.busy.fast.pose.input_bytes", 1),
            ("observed.execution.engines.busy.fallback.batches.pose", {4: 249}),
            ("observed.execution.engines.busy.fallback.calls.repeated", 1),
            ("observed.execution.engines.busy.fallback.retry_fraction", False),
        ])

    def test_http_includes_rejections_and_recovery(self):
        for kind in ("http", "transition", "duration"):
            for policy in ("split", "buffer"):
                with self.subTest(kind=kind, policy=policy):
                    record, expected = fixture(kind, policy=policy)
                    judge.check_evidence(record, expected)
                    self.assertEqual(record["observed"]["execution"]["routes"]["left"], 1)
                    self.alter((record, expected), [
                        ("observed.execution.routes.arrivals", 8), ("data.status_codes", {"200": 8}),
                        ("data.sent", 8), ("data.records", []), ("data.expired", True),
                        ("data.admission_ms", 1), ("data.max_send_lag_ms", 1000.01),
                        ("data.schedule_ok", False), ("data.ready_s", -1),
                        ("data.elapsed_s", float("inf")), ("data.elapsed_s", 0),
                    ])

    def test_http_trace_and_route_totals(self):
        self.alter(fixture("http"), [
            ("data.request_batches", []), ("data.request_batches", [4] * 12),
            ("data.status_codes", {200: 8, "200": 8}),
            ("data.batches", {2: 2, "2": 1, 4: 1}), ("data.batches", {2: 2, "04": 1}),
            ("observed.execution.batches.busy", {4: 2}),
            ("observed.execution.batches.normal", {2: 1, 1: 2}),
            ("observed.execution.engines.busy.fast.det.batches", {2: 2}),
            ("observed.execution.routes.modes.busy.repeated", 1),
        ])
        record, expected = fixture("http")
        modes = record["observed"]["execution"]["routes"]["modes"]
        # 두 경로의 합은 그대로여도 경로별 실행 내역이 바뀌면 거절한다.
        modes["normal"], modes["busy"] = modes["busy"], modes["normal"]
        with self.assertRaises(ValueError):
            judge.check_evidence(record, expected)
        record, expected = fixture("http")
        del record["data"]["request_batches"]
        with self.assertRaises(ValueError):
            judge.check_evidence(record, expected)

    def test_duration_with_full_worker_input(self):
        record, expected = fixture("duration", policy="buffer")
        responses = Responses()
        # 0번 워커 몫의 응답 두 열만 합성한다. 부하 전환 전후에 배치 크기도 다르게 둔다.
        normal, busy, rejected = [2] * 20000, [4] * 41000, 91038
        n = sum(normal) + sum(busy) + rejected
        self.assertEqual(n, 295038)
        responses.images.extend(i % 1000 for i in range(n))
        responses.status.extend([200] * (n - rejected))
        responses.status.extend([503] * rejected)
        record["data"].update(records=responses, sent=n, planned=n, batches={"2": 20000, "4": 41000},
                              status_codes={"200": n - rejected, "503": rejected})
        execution = record["observed"]["execution"]
        execution["routes"].update(arrivals=n, left=0, final="busy")
        for mode, sizes in (("normal", normal), ("busy", busy)):
            execution["routes"]["modes"][mode] = dict(batches=len(sizes), images=sum(sizes), repeated=0)
            execution["batches"][mode] = dict(Counter(sizes))
            _, execution["engines"][mode] = _engine(expected[mode], sizes)
        l4_dual_report.check_evidence(record)
        self.assertEqual(len(responses), n)
        responses.status[-1] = 200
        with self.assertRaises(ValueError):
            judge.check_evidence(record, expected)

    def test_reject_inconsistent_expected_branch(self):
        for field, value in (("rule", "cautious"), ("maximum", 8)):
            record, expected = fixture("screen")
            record["config"]["normal"][field] = expected["normal"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                judge.check_evidence(record, expected)


if __name__ == "__main__":
    unittest.main()
