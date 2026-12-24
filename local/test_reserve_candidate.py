"""결제·통신·실제 이미지 실행 없이 서비스와 보고서의 대기 수 전달을 검사한다."""
import builtins
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import dual_candidate as check
import dual_release as gate
import l4_reserve as suite
import l4_reserve_report as report
import routed_image_check as images
from test_dual_engine import Image, Model
from test_dual_service import _env, _numpy, _Trace
import test_surge_candidate as surge_test


service = check.service
runtime = suite.runtime


def fixture(name=None, *, rejected=None):
    # 선행 실험의 GPU 구성·회귀 분기 증명과 HTTP 상태 집계를 재사용한다.
    with patch.object(surge_test, "surge", suite):
        sample = surge_test.fixture(name, rejected=rejected)
    for row in sample["scores"].values():
        execution = row["observed"]["execution"]
        routes = execution["routes"]
        busy = routes["modes"]["busy"]["batches"]
        waiting = [0] * 13
        if row["kind"] == "screen":
            routes["arrivals"] = runtime.Engine.screen_signals
        if "policy" in row:
            trigger = runtime.Routes(row["policy"]["strategy"]).trigger
            if routes["entered"]:
                execution["admission"].update(normal=trigger-1, busy=routes["arrivals"] - trigger + 1)
            waiting[0] = sum(row["batches"].values())
        else:
            trigger = runtime.Engine.screen_signals
        execution["demand"] = dict(by_backlog=waiting, rescued=0, first_fast=trigger if busy else None)
    return sample


def staged_image():
    # 정식 소스 트리에 합치기 전에는 각 사본이 있는 폴더만 명시적으로 앞세운다.
    class Sources:
        def __truediv__(self, name):
            for module in (service, runtime, check.common.server):
                path = Path(module.__file__).resolve().parents[1] / name
                if path.is_file():
                    return path
            return images.ort_context.HERE.parent / name

    with patch.object(images, "ROOT", Sources()):
        return images.expected(runtime.TRT)


class ServiceTests(unittest.TestCase):
    def test_all_configuration_bindings(self):
        for name in runtime.SOURCES:
            for suffix, policy in runtime.policies(name):
                env = {**check.image(), **check.environment(name, suffix)}
                model = Mock()
                with self.subTest(name=name, suffix=suffix), \
                        patch.object(service, "load", return_value=(model, model.estimate_poses, len,
                                      dict(detect=model.detect_people))) as load, patch.object(service, "create_app") as app:
                    service.build_app(env)
                    load.assert_called_once_with(name, suite.configurations()[name], True)
                    model.configure.assert_called_once_with(suffix, 8, trace=False)
                    model.set_admission.assert_not_called()
                    options = app.call_args.kwargs
                    self.assertIs(options["track_backlog"], True)
                    self.assertIs(options["detect"], model.detect_people)
                    self.assertIs(options["on_arrival"], model.on_arrival)
                    self.assertIs(app.call_args.args[0], model.estimate_poses)
                    self.assertEqual(options["pending_batches"], 2)
                    self.assertEqual(options["batch_size"], 4)
                    self.assertEqual(policy["spare"], {"base": None, "guard": None, "reserve": 2, "tight": 3}[suffix])

    def test_deployment_configuration_must_match_the_profile(self):
        for profile, suffix in (("reserve-reg", "fill"), ("reserve-test", "base"), ("surge-reg", "tight")):
            with self.assertRaises(ValueError):
                check.environment(profile, suffix)
        for name, value in (("TRACK_BACKLOG", "0"), ("MAX_PENDING_BATCHES", "1"), ("TWO_STAGE", "0"),
                            ("ADMISSION_MS", "8"), ("OVERLOAD_WAIT_MS", "8"), ("DETECTION_PREFETCH", "1")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                service.configure(dict(_env("reserve-reg", "reserve"), **{name: value}))
        config = suite.configurations()["reserve-fast"]
        policy = dict(runtime.policies("reserve-fast"))["reserve"]
        for option in (dict(policy, spare=3), dict(policy, spare=2.), dict(policy, busy_wait_ms=0),
                       dict(policy, strategy="tight"), dict(policy, queue=1), dict(policy, two_stage=False)):
            with patch.object(service, "configure", return_value=("reserve-fast", config, option)), \
                    self.assertRaises(ValueError):
                check.environment("reserve-fast", "reserve")
        with patch.object(check.common.server, "Batcher", lambda: None), self.assertRaises(ValueError):
            check.environment("reserve-head", "guard")

    def test_both_builders_and_selected_model_for_each_profile(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.device_count.return_value = 1
        original = builtins.__import__

        def mocked(name, *args, **kwargs):
            return torch if name == "torch" else original(name, *args, **kwargs)

        modules = {"fast_jpeg": SimpleNamespace(decode_jpeg=len), "numpy": _numpy()}
        with patch.dict(sys.modules, modules), patch.object(service.os, "environ", {"NVIDIA_TF32_OVERRIDE": "0"}):
            sys.modules.pop("torch", None)
            for name, parent in runtime.SOURCES.items():
                config = runtime.profiles()[name]
                engines = [Model("normal"), Model("busy")]
                with patch.object(service.ort_service, "_load_kernel", side_effect=engines) as load, \
                        patch.object(builtins, "__import__", mocked):
                    engine, forward, _, options = service.load(name, config, True)
                self.assertIsInstance(engine, runtime.Engine)
                self.assertEqual(forward, engine.estimate_poses)
                self.assertEqual(options["detect"], engine.detect_people)
                for mode, call in zip(("normal", "busy"), load.call_args_list, strict=True):
                    builder, key = runtime.surge_runtime.parts(parent)[mode]
                    self.assertEqual((call.args[0], len(call.args[1]), call.args[2]), (key, 4, 2))
                    self.assertIs(call.kwargs["runtime"], builder)
                    self.assertEqual(builder.profiles()[key], config[mode])


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_worker_warmup_resets_routes_and_uses_detection_tag(self):
        for strategy, wait in (("base", 3), ("guard", 3), ("reserve", 2), ("tight", 3)):
            normal, busy = _Trace("normal"), _Trace("busy")
            engine = runtime.Engine(normal, busy)
            setup = (engine, engine.estimate_poses, len, service.worker_warmup(engine, 4, True))
            with patch.object(service, "load", return_value=setup):
                app = service.build_app(_env("reserve-head", strategy))
            self.assertIsNone(engine.routes.times)
            self.assertIsNone(engine.routes.choices)
            self.assertEqual(engine.trigger_count, 10 if strategy == "base" else 11)
            lifecycle = app.cleanup_ctx[0](app)
            with patch.dict(sys.modules, {"numpy": _numpy()}):
                try:
                    await anext(lifecycle)
                    for model in (normal, busy):
                        for op, thread in (("det", "inference_0"), ("pose", "pose_0")):
                            calls = [(n, who) for stage, n, who in model.events if stage == op]
                            self.assertEqual(calls, [(n, thread) for n in range(1, 5)])
                    clean = engine.execution([])
                    self.assertEqual(clean["routes"]["arrivals"], 0)
                    self.assertEqual(clean["demand"], dict(first_fast=None, rescued=0, by_backlog=[0]*13))
                    for i in range(4 + wait):
                        self.assertEqual(engine.on_arrival(i/20), (2, 0))
                    rows = engine.detect_people([Image(i) for i in range(4)], backlog=wait)
                    # 첫 검출이 끝난 뒤 다음 배치는 다른 엔진을 쓸 수 있다.
                    more = engine.detect_people([Image(4)], backlog=0)
                    mode = "busy" if strategy in ("reserve", "tight") else "normal"
                    self.assertEqual(engine.estimate_poses(rows), [(mode, i) for i in range(4)])
                    self.assertEqual(engine.estimate_poses(more), [("normal", 4)])
                    proof = engine.execution([4, 1])
                    self.assertEqual(proof["demand"]["rescued"], int(mode == "busy"))
                    self.assertEqual(proof["demand"]["by_backlog"][wait], 1)
                    self.assertEqual(proof["routes"]["final"], "normal")
                    self.assertEqual((engine.routes.times, engine.routes.choices), (None, None))
                finally:
                    await lifecycle.aclose()


class CandidateTests(unittest.TestCase):
    def test_twelve_policies_and_direct_trigger_count_without_replay(self):
        sample = fixture()
        previous = deepcopy(sample)
        with patch.object(report, "replay", side_effect=AssertionError("요약본은 원본이 아닙니다.")) as replay:
            result = check.review(sample)
            replay.assert_not_called()
        self.assertEqual(previous, sample)
        self.assertEqual((result["suite"], result["status"], result["planned"], result["checked"]),
                         ("reserve", "matched", 90, 90))
        self.assertFalse(result["raw_verified"] or result["startup_verified"] or result["image_verified"])
        self.assertEqual(check.fleet_trials.protocol("reserve"), (suite, report.check_evidence))
        self.assertEqual(len(result["candidates"]), 12)
        for item in result["candidates"]:
            self.assertEqual((item["matched"], item["invalid"]), (9, []))
            self.assertEqual((item["validation"]["route"], item["screen"]["route"]), ("normal", "busy"))
            self.assertEqual(item["http"]["peak"]["demand"]["first_fast"], 10 if item["policy"] == "base" else 11)
            self.assertEqual(item["http"]["peak"]["admission"]["busy_wait_ms"], 8)
            self.assertIsNone(item["http"]["transition"]["demand"]["first_fast"])

    def test_aggregate_mismatch_and_unreachable_queue(self):
        sample = fixture("reserve-fast")
        tasks, groups = check._plan(sample)
        _, validation, (screen,) = groups["reserve-fast-reserve"]
        config = suite.configurations()["reserve-fast"]
        normal, high = "http-reserve-fast-reserve-normal", "http-reserve-fast-reserve-peak"
        changes = [
            (screen, lambda e: e["routes"].update(arrivals=10)),
            (screen, lambda e: e["demand"].update(first_fast=10)),
            (validation, lambda e: e["demand"]["by_backlog"].__setitem__(0, 1)),
            (normal, lambda e: e.pop("demand")),
            (normal, lambda e: e["demand"].update(first_fast=True)),
            (normal, lambda e: e["demand"].update(first_fast=11)),
            (high, lambda e: e["demand"].update(first_fast=7501)),
            (high, lambda e: e["demand"].update(first_fast=10)),
            (high, lambda e: e["demand"].update(rescued=1)),
            (high, lambda e: e["demand"].update(rescued=True)),
            (high, lambda e: e["demand"].update(by_backlog=[1875] + [0]*11)),
            (high, lambda e: e["demand"].update(by_backlog=[1874, True] + [0]*11)),
            (high, lambda e: e["demand"].update(by_backlog=[1874] + [0]*12)),
            (high, lambda e: e["demand"].update(by_backlog=[1874] + [0]*8 + [1] + [0]*3)),
            (high, lambda e: e["demand"].update(by_backlog=[0, 0, 1875] + [0]*10)),
            (high, lambda e: e["admission"].update(normal=9, busy=7491)),
            (high, lambda e: e["admission"].update(busy_wait_ms=0)),
            (high, lambda e: e["demand"].update(times=[])),
        ]
        for key, change in changes:
            row = deepcopy(sample["scores"][key])
            change(row["observed"]["execution"])
            modified = dict(sample, scores={**sample["scores"], key: row})
            with self.subTest(key=key, line=change.__code__.co_firstlineno), self.assertRaises(check._ERRORS):
                check._measurement(modified, key, tasks[key], config, (validation, screen))

    def test_one_busy_batch_can_be_rescued_without_sustained_congestion(self):
        engine = runtime.Engine(Model("normal"), Model("busy"))
        for i in range(6):
            engine.on_arrival(i/20)
        engine.estimate_poses(engine.detect_people([Image(i) for i in range(4)], backlog=2))
        engine.estimate_poses(engine.detect_people([Image(i) for i in range(2)], backlog=0))
        evidence = engine.execution([4, 2])
        tasks = suite.tasks()
        self.assertEqual(evidence["demand"]["first_fast"], 6)
        self.assertEqual(evidence["routes"]["entered"], 0)
        check._demand(tasks["http-reserve-fast-reserve-normal"], evidence, [4, 2], 6)
        for policy in ("base", "guard", "tight"):
            with self.assertRaises(ValueError):
                check._demand(tasks[f"http-reserve-fast-{policy}-normal"], evidence, [4, 2], 6)

    def test_failures_and_seed_are_independent_of_replay(self):
        key = "http-reserve-head-tight-peak"
        sample = fixture("reserve-head", rejected=key)
        result = check.assess(sample, "reserve-head", "tight")
        self.assertEqual((result["status"], result["http"]["peak"]["http_503"]), ("failures", 1))
        self.assertEqual(result["http"]["peak"]["routes"]["arrivals"], 7500)
        sample["scores"]["transition-reserve-head-tight"]["arrival_seed"] += 1
        self.assertIn("transition-reserve-head-tight", check.assess(sample, "reserve-head", "tight")["invalid"])
        self.assertEqual(check.assess(sample, "reserve-head", "base")["status"], "matched")


class ImageTests(unittest.TestCase):
    def test_source_hashes_and_build_configuration(self):
        data = staged_image()
        self.assertEqual(len(data["cases"]), 31)
        self.assertEqual(len({(n, p) for n, p, _, _ in data["cases"]}), 31)
        for module in (service, runtime, check.common.server, service.dual_engine, check.request_rate):
            source = Path(module.__file__)
            self.assertEqual(data["files"][source.name], sha256(source.read_bytes()).hexdigest())
        source = check.DOCKERFILE.read_text()
        with patch.object(check, "DOCKERFILE") as dockerfile:
            for token in ("local/reserve_runtime.py", "local/surge_runtime.py", "local/dual_engine.py"):
                dockerfile.read_text.return_value = source.replace(token, "")
                with self.assertRaises(ValueError):
                    check.image()
        # 검사 명령의 문법과 설정만 확인하고 컨테이너와 하위 프로세스는 실행하지 않는다.
        lines = source.replace(chr(92) + chr(10), " ").splitlines()
        command, = [shlex.split(line) for line in lines if line.startswith("RUN ")]
        self.assertEqual(command[:4], ["RUN", "python", "-B", "-c"])
        compile(command[4], "기동 검사", "exec")
        compile(images.COMMAND, "이미지 검사", "exec")
        for token in ("reserve_runtime", "track_backlog", "backlog", "trace"):
            self.assertIn(token, command[4])
            self.assertIn(token, images.COMMAND)

    def test_only_older_bundles_can_omit_reserve_code(self):
        data = staged_image()
        shared = {**data["files"], **data["models"]}
        for key in ("dual_service.py", "ort_service.py", "reserve_runtime.py"):
            del shared[key]
        for suite_name in ("dual", "surge"):
            self.assertEqual(gate.differences(dict(suite=suite_name, files=shared), data), [])
            changed = {**shared, "reserve_runtime.py": "0"*64}
            self.assertEqual(gate.differences(dict(suite=suite_name, files=changed), data), ["reserve_runtime.py"])
        self.assertEqual(gate.differences(dict(suite="reserve", files=shared), data), ["reserve_runtime.py"])
        for key in ("server.py", "dual_engine.py", "request_rate.py", "surge_runtime.py", "reserve_runtime.py"):
            files = {**shared, "reserve_runtime.py": data["files"]["reserve_runtime.py"], key: "0"*64}
            self.assertEqual(gate.differences(dict(suite="reserve", files=files), data), [key])

    def test_verified_report_requires_new_image_and_policy(self):
        name, suffix = "reserve-reg", "tight"
        data = staged_image()
        profile = fixture()
        files = {**data["files"], **data["models"]}
        del files["dual_service.py"], files["ort_service.py"]
        manifest = dict(suite="reserve", files=files, count=1000, onnx=True)
        profile["state"]["bundle"] = profile["summary"]["state"]["bundle"] = check.fingerprint(manifest)
        image_id = "sha256:" + "a"*64
        receipt = images.dual_receipt(image_id, data)
        trial = dict(config=runtime.profiles()[name], policy=dict(runtime.policies(name))[suffix],
                     placement_id=profile["scores"][f"final-{name}-b4"]["placement_id"])
        response = ({f"{name}-{suffix}": dict(trial=trial, blocked_by=[])}, {}, profile["checked"])

        def validate(proof):
            with patch.object(gate, "_read", return_value=manifest), patch.object(images, "expected", return_value=data), \
                    patch.object(check.fleet_trials, "inputs", return_value=response) as inputs:
                result = gate.check(profile, name, suffix, raw="raw", bundle="bundle", receipt=proof, image_id=image_id)
                inputs.assert_called_once_with(profile, "raw", "bundle", f"{name}-{suffix}")
                return result

        result = validate(receipt)
        self.assertEqual(result["status"], "local_match")
        self.assertFalse(result["submission_authorized"] or result["startup_verified"])
        self.assertEqual(validate(dict(receipt, cases=19))["status"], "image_mismatch")
        trial["policy"]["spare"] = 2
        self.assertEqual(validate(receipt)["status"], "policy_mismatch")


if __name__ == "__main__":
    unittest.main()
