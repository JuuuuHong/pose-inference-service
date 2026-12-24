"""모델을 실행하지 않고 TF32 허용 설정과 전송·배치 증거의 변조 검출을 확인한다."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import unittest

from l4_endurance_report import Responses
import l4_plan as plan
import l4_tensor_report as judge
from test_dual_evidence import RUNTIME, _engine


def _key(stage, info):
    identity = dict(schema=1, name=stage, graph=info["graph_sha256"], options=info["options"],
                    runtime=info["runtime"])
    if "selective" in info:
        policy = info["selective"]
        identity["selective"] = dict(scope=policy["receipt"]["scope"], policy_sha256=policy["policy_sha256"])
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def fixture(name="tensor-both", kind="validation", *, scheduled=None, experiment=None):
    config = (experiment or judge.suite).configurations()[name]
    maximum = config["maximum"]
    task = dict(name=name, kind=kind, batch=maximum)
    if kind == "validation":
        task["n"] = plan.COUNT
        sizes = [min(maximum, plan.COUNT - i) for i in range(0, plan.COUNT, maximum)]
        data = dict(predictions=[None] * plan.COUNT, model_ms=[12.] * len(sizes), decode_ms=[1.] * len(sizes))
    else:
        # 각 부하에서 한 건이 거절되고, 나머지는 전체 또는 부분 배치에 포함된다.
        total = sum(int(r * s) for r, s in plan.TRANSITION) if kind == "transition" else 8
        task["policy"] = dict(batch=maximum, two_stage=True, queue=1, admission_ms=0)
        if scheduled is not None and kind == "http":
            total = int(scheduled["rps"] * scheduled["seconds"])
        sizes = [min(maximum, total - 1 - i) for i in range(0, total - 1, maximum)]
        trace = [n for n in sizes for _ in range(n)]
        trace.insert(1, 0)
        offset = (scheduled or {}).get("offset", 0)
        records = [[(offset + i) % plan.COUNT, 200 if n else 503] for i, n in enumerate(trace)]
        data = dict(ready_s=.1, sent=total, planned=total, records=records, schedule_ok=True,
                    status_codes={200: total - 1, 503: 1}, max_send_lag_ms=1., admission_ms=0,
                    expired=False, batches=dict(Counter(sizes)))
        if kind == "duration":
            task.update(kind="http", stage="duration")
        else:
            data["request_batches"] = trace
            if kind == "http":
                task.update(stage="normal", rps=4, seconds=2)
    placement, execution = _engine(config, sizes)
    override = None if any(config.get(k + "_precision") == "tf32" for k in ("det", "pose")) else "0"
    for stage, info in placement["fast"].items():
        info["runtime"]["tf32_override"] = override
        info["tf32"] = info["options"]["precision"] == "tf32"
        scope = config[stage + "_scope"]
        if scope in ("reghead", "clshead"):
            import trt_branches
            targets = trt_branches.expected_targets(scope)
            policy = info["selective"]
            policy["receipt"].update(targets=targets, fp32_targets=len(targets))
            policy["inspection"].update(confirmed_fp32_io=[v[2] for v in targets], fp32_targets=len(targets))
            policy["policy_sha256"] = trt_branches.policy_sha256(scope)
        info["cache_key"] = _key(stage, info)
    observed = dict(startup_s=52., peak_allocated_mib=200., placement=placement, execution=execution)
    record = dict(task=scheduled or task, config=config, runtime=dict(RUNTIME, tf32_override=override),
                  observed=observed, data=data)
    record = json.loads(json.dumps(record, allow_nan=False))
    if kind == "duration":
        rows = Responses()
        rows.add(record["data"]["records"])
        record["data"]["records"] = rows
    return record


class TestTensor(unittest.TestCase):
    def reject(self, record, changes):
        for path, value in changes:
            bad = deepcopy(record)
            *parents, key = path.split(".")
            node = bad
            for part in parents:
                node = node[part]
            if value is ...:
                del node[key]
            else:
                node[key] = value
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                judge.check_evidence(bad)

    def test_all_settings_and_data_kinds(self):
        for key, task in judge.suite.tasks().items():
            with self.subTest(key=key):
                record = fixture(task["name"], task["kind"], scheduled=task)
                judge.check_evidence(record)
        for name in judge.suite.configurations():
            with self.subTest(name=name):
                judge.check_evidence(fixture(name, "duration"))

    def test_environment_key_required_for_both_engines(self):
        for name in judge.suite.configurations():
            record = fixture(name)
            invalid = (..., "0", "1", False) if judge.suite.runtime.tf32(record["config"]) else (..., None, "1", 0)
            # 캐시 키 검사와 독립적으로 비활성화 설정이나 키 누락을 잡아야 한다.
            for info in record["observed"]["placement"]["fast"].values():
                del info["cache_key"]
            self.reject(record, [(prefix + "tf32_override", v)
                                 for prefix in ("runtime.", "observed.placement.fast.det.runtime.",
                                                "observed.placement.fast.pose.runtime.")
                                 for v in invalid])

    def test_wrong_precision_or_inconsistent_convolution_formats(self):
        tf = "observed.placement.fast.det."
        self.reject(fixture("tensor-both"), [
            (tf + "tf32", False), (tf + "tf32", 1), (tf + "options.precision", "fp32"),
            (tf + "formats.fp32_conv_io", 0), (tf + "formats.fp32_conv_io", True),
            (tf + "formats.fp16_conv_io", 1), (tf + "formats.fp16_conv_io", False),
            (tf + "formats.convolutions", 0),
            (tf + "formats.fp16_conv_io", ...), (tf + "int8", True),
        ])
        other = "observed.placement.fast.pose."
        self.reject(fixture("tensor-det"), [
            (other + "tf32", True), (other + "options.precision", "tf32"),
            (other + "formats.fp16_conv_io", 1), (other + "formats.fp32_conv_io", 0),
        ])
        self.reject(fixture("tensor-head"), [
            (other + "tf32", True), (other + "formats.fp16_conv_io", 0),
            (other + "selective.receipt.tf32", True), (other + "selective.inspection.conflicting_io", ["out"]),
            (other + "selective.policy_sha256", "0" * 64),
        ])

    def test_no_relabelled_fp32_plan(self):
        record = fixture("tensor-both")
        stage = record["observed"]["placement"]["fast"]["det"]
        old = deepcopy(stage)
        old["options"]["precision"] = "fp32"
        old["runtime"]["tf32_override"] = "0"
        stage["cache_key"] = _key("det", old)
        with self.assertRaisesRegex(ValueError, "캐시"):
            judge.check_evidence(record)

    def test_config_builder_and_execution(self):
        self.reject(fixture("tensor-det"), [
            ("task.name", "tensor-both"), ("task.batch", 4.), ("config.optimization_level", True),
            ("config.maximum", 8), ("config.capture", 1), ("config.pose_precision", "tf32"),
            ("runtime.device", "NVIDIA T4"), ("runtime.tensorrt", "10.4.1"),
            ("observed.peak_allocated_mib", False), ("observed.startup_s", float("nan")),
            ("observed.placement.input.detector_bytes", 0),
            ("observed.placement.fast.det.options.optimization_level", 3),
            ("observed.placement.fast.det.engine_reused", True),
            ("observed.placement.fast.det.profile", []),
            ("observed.placement.fast.pose.captured_batches", [True, 2, 3, 4]),
            ("observed.placement.fast.pose.warmup.graph_replays", {}),
            ("observed.execution.fast.det.input_bytes", 1),
            ("observed.execution.fast.det.dense_images", True),
            ("observed.execution.fast.pose.read_bytes", 0),
            ("observed.execution.fast.pose.graph_replays", {}),
            ("observed.execution.fast.pose.batches", {"4": 249}),
            ("observed.execution.fallback.calls.failed_batches", 1),
            ("observed.execution.fallback.calls.received", 999),
            ("observed.execution.fallback.retry_fraction", False),
            ("data.model_ms", [1.]), ("data.predictions", []), ("task.n", 999),
        ])

    def test_original_trace_and_summary_counts(self):
        self.reject(fixture("tensor-head", "http"), [
            ("data.request_batches", ...), ("data.request_batches", [4, 0, 4, 4, 4, 3, 3, 0]),
            ("data.request_batches", [4, 1, 4, 4, 4, 3, 3, 3]),
            ("data.request_batches", [4, 0, 4, 4, 4, 3, 3, True]),
            ("task.offset", 9),
            ("data.status_codes", {"200": 8}), ("data.batches", {"2": 2, "3": 1}),
            ("data.schedule_ok", False), ("data.expired", True), ("data.sent", 7),
            ("data.max_send_lag_ms", 1000.1), ("data.admission_ms", 1), ("task.rps", 5),
        ])
        self.reject(fixture("tensor-both", "duration"), [
            ("data.records", []), ("data.status_codes", {"200": 8}), ("data.request_batches", []),
            ("data.planned", 9), ("data.batches", {"4": 2}),
        ])


if __name__ == "__main__":
    unittest.main()
