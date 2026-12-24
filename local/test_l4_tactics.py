"""GPU를 쓰지 않고 빌더 호출, 합성 원본과 전체 집계의 일치 여부를 확인한다."""
from copy import deepcopy
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import fleet_trials
import kernel_runtime
import l4_focus_report as collect
import l4_tactics as study
import l4_tactics_report as review
import tactic_runtime as runtime
import trt_selective
from test_direct_trt import fake_builder, fake_trt
from test_l4_tensor_report import fixture
from test_tensor_candidate import _source


CASES = {
    "tactic-logits-b4-l3": ("logits", 4, 3, 8),
    "tactic-logits-b2-l1": ("logits", 2, 1, 5),
    "tactic-logits-b1-l1": ("logits", 1, 1, 0),
    "tactic-logits-b4-l4": ("logits", 4, 4, 8),
    "tactic-head-b4-l3": ("head", 4, 3, 8),
}


class TacticsTest(TestCase):
    def test_schedule_and_budget(self):
        configs, tasks = study.configurations(), study.tasks()
        self.assertEqual(configs.keys(), CASES.keys())
        self.assertEqual((study.MAX_SECONDS, sum(study.LIMITS.values())), (2250, 2250))
        self.assertEqual(set(study.LIMITS), {c["group"] for c in configs.values()})
        self.assertEqual(study.TF32_GROUPS, ())
        self.assertEqual((len(tasks), len(fleet_trials.groups(tasks))), (40, 5))
        self.assertEqual(study.plan.TRANSITION, ((21, 10), (24, 10), (21, 10)))
        for name, (scope, size, level, delay) in CASES.items():
            with self.subTest(name=name):
                ref = kernel_runtime.profiles()["search-one" if scope == "logits" else "search-head"]
                expected = dict(ref, det_precision="fp16", pose_precision="fp16", service=name,
                                group="trt-" + name, maximum=size, optimum=size, optimization_level=level)
                self.assertEqual(configs[name], expected)
                self.assertEqual((expected["det_scope"], expected["pose_scope"]), (scope, "dense"))
                models, _ = study.model_setup(expected["group"], [], True, {})
                self.assertEqual(set(models), {name})
                policy = dict(batch=size, queue=1, two_stage=True, overload_wait_ms=delay,
                              admission_ms=0, prefetch=False)
                self.assertEqual(list(runtime.policies(name)), [("split", policy)])
                rows = dict(study.tests(name))
                self.assertEqual(len(rows), 8)
                self.assertEqual(rows[f"final-{name}-b{size}"]["n"], 1000)
                self.assertEqual(rows[f"transition-{name}-split"]["policy"], policy)
                for stage, rate in study.plan.RATES:
                    task = rows[f"http-{name}-split-{stage}"]
                    self.assertEqual((task["batch"], task["policy"], task["rps"]), (size, policy, rate))
                    self.assertEqual(task["seconds"], 10 if stage in ("high", "peak") else 4 if stage == "low" else 8)

    def test_invalid_suite_or_configuration(self):
        manifest = dict(suite="tactics", count=1000, onnx=True)
        self.assertNotEqual(study.identity(manifest, True), study.identity(manifest, False))
        for change in (dict(suite="tensor"), dict(count=999), dict(count=1000.), dict(onnx=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.identity(dict(manifest, **change), True)
        with self.assertRaises(ValueError):
            study.model_setup("trt-other", [], True, {})
        with self.assertRaises(ValueError):
            list(runtime.policies("search-one"))

    def test_actual_builder_config_with_fake_bindings(self):
        # 바인딩이 설치되지 않은 환경에서도 실제 Options.profile과 빌더 설정·재조회 코드를 검사한다.
        modules = {name: Mock() for name in ("cv2", "numpy", "onnx", "onnx_compact", "ort_fastpath")}
        modules.update(torch=SimpleNamespace(Tensor=object, inference_mode=lambda: lambda f: f),
                       onnx_cpu=SimpleNamespace(OnnxModel=object),
                       onnx_export=Mock(MODELS={k: (v, ()) for k, v in trt_selective.INPUT.items()}))
        with patch.dict(sys.modules, modules):
            sys.modules.pop("direct_trt", None)
            direct = import_module("direct_trt")
            for name, config in study.configurations().items():
                size, level = config["maximum"], config["optimization_level"]
                options = direct.Options(size, config["optimum"], optimization_level=level)
                for stage in ("det", "pose"):
                    with self.subTest(name=name, stage=stage):
                        shapes = [(n, *trt_selective.INPUT[stage]) for n in (1, size, size)]
                        builder, active, profile, flags = fake_builder(options, stage)
                        self.assertIs(direct._builder_config(fake_trt(), builder, stage, options), active)
                        profile.set_shape.assert_called_once_with("pixels", *shapes)
                        profile.get_shape.assert_called_once_with("pixels")
                        self.assertEqual((active.builder_optimization_level, flags), (level, {"fp16"}))

    def test_forwarded_engine_settings_and_warmup(self):
        # 공통 준비 함수는 그대로 실행한다. 모델·메모리 전송·장치 동기화만 작은 대역으로 바꾼다.
        for name, config in study.configurations().items():
            size = config["maximum"]
            sample = list(range(size))
            sizes = tuple(range(1, size + 1))
            fast, info, pool = object(), object(), object()
            prepare = Mock(return_value=(fast, info))
            pinned = Mock()
            model = Mock(side_effect=list)
            factory = runtime.Factory(sample, pool=pool)
            with self.subTest(name=name), patch.dict(sys.modules, {
                    "torch": Mock(), "direct_trt": SimpleNamespace(prepare=prepare),
                    "fast_jpeg": SimpleNamespace(PinnedInputs=pinned)}), \
                    patch.object(factory, "combine", return_value=model):
                actual, observed = factory.prepare(name)
                self.assertIs(actual, model)
                self.assertIs(observed["fast"], info)
                self.assertEqual([call.args[0] for call in model.call_args_list], [sample[:n] for n in sizes])
                model.execution.assert_called_once_with(sizes)
                pinned.assert_called_once_with(fast, maximum=size)
                prepare.assert_called_once_with(
                    sample, batches=sizes, capture_batches=sizes, optimum=size,
                    optimization_level=config["optimization_level"], engine_pool=pool, cache_dir=None,
                    confidence=False, det_scope=config["det_scope"], pose_scope="dense",
                    det_precision="fp16", pose_precision="fp16")

    def test_full_report_and_rejections(self):
        rejected = "http-tactic-logits-b1-l1-split-high"
        with _source(rejected=rejected, experiment=study) as folder:
            output = collect.collect(Path("synthetic"), folder, suite=study, validator=review.check_evidence)
        self.assertTrue(output["complete"])
        self.assertEqual((output["checked"], len(output["estimates"])), (40, 5))
        self.assertEqual(output["scores"][rejected]["http_503"], 1)
        self.assertEqual(output["estimates"]["tactic-logits-b1-l1-split"]["blocked_by"], ["high"])

    def test_reject_tampered_execution(self):
        for key, task in study.tasks().items():
            record = fixture(task["name"], task["kind"], scheduled=task, experiment=study)
            record["key"] = key
            review.check_evidence(record)
            if task.get("stage") != "peak":
                continue
            for change in ("profile", "receipt", "cache_key", "replay", "warmup", "delay", "trace"):
                altered = deepcopy(record)
                phase = altered["observed"]["placement"]["fast"]["det"]
                if change == "profile":
                    phase["profile"][0][0] = 2
                elif change == "receipt":
                    phase["selective"]["receipt"]["optimization_level"] = 2
                elif change in ("cache_key", "warmup"):
                    del phase[change]
                elif change == "replay":
                    altered["observed"]["execution"]["fast"]["pose"]["graph_replays"].clear()
                elif change == "delay":
                    altered["task"]["policy"]["overload_wait_ms"] += 1
                else:
                    altered["data"]["request_batches"][0] = 0
                with self.subTest(key=key, change=change), self.assertRaises(ValueError):
                    review.check_evidence(altered)


if __name__ == "__main__":
    main()
