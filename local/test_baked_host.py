"""실제 네트워크·컨테이너·GPU 없이 엔진 전송과 측정 결과 수집을 처음부터 끝까지 검사한다."""
import builtins
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


HERE = Path(__file__).resolve().parent
LOCAL = next(p for p in (HERE, *HERE.parents) if (p / "live_bundle.py").is_file())
sys.path.insert(0, str(HERE))
sys.path.append(str(LOCAL))
sys.path.append(str(LOCAL.parent / "inference"))
import baked_host as host
import baked_plans as plans
import baked_service as service
import baked_validation as check
import dual_service as dual
import live_bundle as bundle
import live_http as http
import live_report as report
import live_trial
from test_dual_service import _Trace, _numpy
from test_live_bundle import configured
from test_live_http import ANSWERS, NS, SIGNATURE, TOL, XY, XYZ
import verify_bake as gate


DRIVER = "NVIDIA L4, 580.196.07"
MACHINE = dict(sm=58, memory=23_000_000_000, driver=DRIVER)
# exam/images.json에 연결한 주소와, 그 이미지의 엔진을 만든 기록, 그 이미지를 그대로 받아 검증한 기록이다.
# 이미지를 바꿀 때는 세 값을 함께 바꾼다. 주소에 올린 내용이 검증한 이미지와 같은지는 올린 직후 레지스트리에서
# 받은 설정과 계층 24개를 검증한 호스트의 기록과 대조해 확인한다(네트워크가 필요해 이 시험은 하지 않는다).
# 태그에는 linux/amd64 매니페스트 하나만 올린다. 그래서 태그의 해시는 기록의 이미지 ID(색인 해시)와 다를 수 있다.
CONNECTED = dict(address="docker.io/juuhong/app-runtime:t20", baked="l4-baked-reg-run22-20261224.json",
                 loaded="l4-loaded-reg-run23-driver595-20261224.json")
LABELS = [s[0] for s in http.stages()]


def synthetic_records(out, seconds, ready):
    """일곱 구간을 한 건씩으로 줄여 완전한 형식의 원본을 직접 만든다."""
    state = dict(version=http.VERSION, run="a"*32, inputs=SIGNATURE, plan=http.sweep.fingerprint(http.stages()),
                 deadline_s=seconds)
    start = [[NS // 8, NS // 4, 200, "ok"]] if ready else [[2, 3, 0, "transport"]]
    base, elapsed = (NS, 9 * NS) if ready else (None, 601 * NS)
    files = {"startup.gz": http._write(out, "startup.gz", dict(state=state, startup=start))}
    rows, health = {}, []
    if ready:
        for label, seq, idx, offset in http.targets():
            target = base + offset
            rows[label] = [[seq, idx, target, target, target + 1000000, 200, "ok", XY, XYZ]]
            path = label + ".json.gz"
            files[path] = http._write(out, path, dict(state=state, stage=label, records=rows[label]))
        health = [[t, t, t+2, 200, "ok"] for t in (base, base+5*NS)]
    stats = http._stats(start, base, rows, health, elapsed, seconds*NS)
    http._write(out, "summary.gz", dict(state=state, base_ns=base, elapsed_ns=elapsed,
                                        files=files, health=health, stats=stats))


def engine_fixture(work, dest, identity):
    records = {}
    for slot in plans.STAGES:
        data = b"test-fixture-" + slot.encode()
        sha, key = gate.digest(data), identity["stages"][slot]["key"]
        records[slot] = dict(key=key, sha256=sha, bytes=len(data))
        (work / f"{key}.{sha}.plan").write_bytes(data)
    return plans.export(work, dest, identity, records), sum(r["bytes"] for r in records.values())


class TrialFixture:
    """격리된 실제 live_trial 모듈의 외부 프로그램 호출을 전부 메모리 내 대역으로 교체한다."""
    def __init__(self, code, pilot, spec, ready):
        self.module = host._trial()
        self.module.docker = self.docker
        self.module.run = self.run
        self.spec, self.code, self.pilot, self.ready = spec, code, pilot, ready
        self.tags, self.calls = {}, []
        self.fail_final_build = False
        self.add_image(self.module.IMAGE, self.module.COMMAND)

    def add_image(self, name, command):
        idx = len(self.tags) + 1
        layers = ["sha256:" + str(i)*64 for i in range(1, idx+1)]
        self.tags[name] = dict(Architecture="amd64", Os="linux", Id=layers[-1], Size=16_000_000_000 + idx*10000,
                               RootFS=dict(Layers=layers), Config=dict(User="10001:10001", WorkingDir="/app", Cmd=command))

    def docker(self, *args, timeout=40, stdin=None):
        self.calls.append(args)
        if args[:2] == ("image", "inspect"):
            return json.dumps([r for k, r in self.tags.items() if args[2] in (k, r["Id"])])
        if args[0] == "build":
            folder = Path(args[-1])
            if args[args.index("--target")+1] == "compiler":
                self.add_image(args[args.index("-t")+1], host.COMPILER)
            else:
                pin = args[args.index("--build-arg")+1].split("=")[1]
                plans.verify(folder / "baked", pin, protected=False)
                # 최종 이미지 빌드를 시작하기 전에 계획과 설치 목록이 호스트에 남아 있어야 한다.
                kept = host.HERE.parent / "export"
                plans.verify(kept / "baked", (kept / "baked.sha256").read_text(), protected=False)
                json.loads((kept / "packages.json").read_text())
                if self.fail_final_build:
                    raise subprocess.TimeoutExpired("docker build", timeout)
                self.add_image(args[args.index("-t")+1], host.SERVICE)
            return ""
        if args[0] != "run":
            raise AssertionError("외부 명령을 지원하지 않습니다.")
        if "freeze" in args or "-VV" in args or "dpkg-query" in args:
            # 설치 목록은 컴파일러 이미지에서 엔진을 만들기 전에 읽는다.
            assert not hasattr(self, "pin") and self.tags[self.module.IMAGE]["Id"] not in args
            return "설치 목록"
        if stdin:
            spec = json.loads(stdin)
            return json.dumps(dict(group="trt-dual", files=len(spec["files"]), cases=len(spec["cases"]),
                                   checked_sha256=gate.fingerprint(spec)))
        action = args[-1].removeprefix("--")
        if action == "compile":
            dest = Path(args[args.index("--mount")+1].split(",")[1].split("=")[1])
            machine = check._identity(self.code, self.spec, MACHINE, {"device": DRIVER})
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                self.pin, self.total = engine_fixture(Path(tmp), dest, machine)
        result = dict(action=action, sha256=self.pin, count=4, plan_bytes=self.total)
        if action != "inspect":
            result.update(profile=self.code["profile"], policy=self.code["policy"], elapsed_s=5.25,
                          fresh_builds=4 if action == "compile" else 0, disk_hits=4 if action == "warmup" else 0)
        return json.dumps(result)

    def run(self, manifest, checked, seconds):
        output, probe = self.pilot / "out/L4", self.pilot / "out/probe"
        output.mkdir(parents=True)
        probe.mkdir()
        synthetic_records(probe, seconds, self.ready)
        files = {}
        for path in probe.iterdir():
            files[path.name] = plans.sha_file(path)
            os.link(path, output / path.name)
        state = dict(mode="L4_container", profile=manifest["profile"], policy=manifest["policy"],
                     bundle=gate.fingerprint(manifest), device=DRIVER, deadline_s=seconds, **checked)
        self.module.record(output, "state.gz", state)
        container = configured()
        container["Image"] = checked["image"]
        env = ["NVIDIA_TF32_OVERRIDE=0", "DUAL_PROFILE=" + manifest["profile"], "DUAL_POLICY=" + manifest["policy"]]
        container["Config"].update(Cmd=host.SERVICE, Env=env)
        settings = self.module.configured(container, checked["image"], manifest)
        status = 0 if self.ready else 2
        self.module.record(output, "host.gz", dict(state=state, files=files, first=settings, last=settings,
                                                   client_code=status))
        return status


def measured_spec(raw):
    """L4 측정 기록에 남은 실행 코드 해시로 이미지 검증 계획을 맞춘다.

    엔진 키에는 direct_trt.py의 해시가 들어간다. 이 기록을 잰 뒤 그 파일의 실패 처리를 고쳤으므로
    키 계산 방식만 기록에 남은 해시로 대조한다. 연결한 이미지가 지금 파일로 만든 것인지는
    test_connected_image_was_built_from_current_code가 따로 본다.
    """
    found = set()

    def walk(node):
        if isinstance(node, dict):
            if "adapter_sha256" in node:
                found.add(node["adapter_sha256"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(raw["placements"])
    adapter, = found
    spec = bundle.images.expected("trt-dual")
    spec["files"] = {**spec["files"], "direct_trt.py": adapter}
    return spec


class HostChecks(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=HERE)))
        self.bake, self.pilot, self.results = (self.root / name for name in ("bake", "pilot", "results"))
        self.stack.enter_context(patch.object(host, "HERE", self.bake))
        self.stack.enter_context(patch.object(host, "PILOT", self.pilot))
        self.stack.enter_context(patch.object(http, "stages", return_value=[(k, 1, 1, 0) for k in LABELS]))
        self.stack.enter_context(patch.object(http.plan, "COUNT", 4))
        self.stack.enter_context(patch.object(report, "reference", return_value=(ANSWERS, TOL, SIGNATURE)))

    def inputs(self, profile="surge-fast", policy="trim"):
        # 실제 가중치나 사진을 복제하지 않고 소스 해시 검사·원격 검증기 생성은 기존 절차대로 한다.
        img = self.root / "test.jpg"
        img.write_bytes(b"\xff\xd8\xff\xd9")
        spec = bundle.images.expected("trt-dual")
        spec["files"] = {"direct_trt.py": spec["files"]["direct_trt.py"]}
        spec["models"] = {}
        mapping = {"base/direct_trt.py": "local/direct_trt.py", "live_trial.py": "local/live_trial.py"}
        self.stack.enter_context(patch.object(bundle, "mapping", return_value=mapping))
        self.stack.enter_context(patch.object(bundle.images, "expected", return_value=spec))
        self.stack.enter_context(patch.object(bundle.bundle, "_items", return_value=([(img, None)]*1000, {})))
        self.manifest = bundle.build(self.pilot, profile, policy)
        self.code = check.inputs(self.pilot, self.bake, create=True)
        self.spec = spec
        self.assertEqual(self.code["bundle"], gate.fingerprint(self.manifest))

    def simulate(self, ready=True):
        trial = TrialFixture(self.code, self.pilot, self.spec, ready)
        fake_os = Mock(wraps=os)
        fake_os.getuid.return_value = 1002
        with patch.object(host, "_trial", return_value=trial.module), patch.object(host, "os", fake_os), \
                patch.object(subprocess, "run", side_effect=AssertionError("외부 실행 금지")), redirect_stdout(io.StringIO()):
            status = host.measure(self.code, self.manifest, 850)
        self.assertEqual(status, 0 if ready else 2)
        # 게시용 이미지를 만들 계획 4개와 영수증, 패키지 목록이 빌드 문맥 밖에 남아 있어야 한다.
        export = self.root / "export"
        kept = plans.verify(export / "baked", (export / "baked.sha256").read_text(), protected=False)
        self.assertEqual(set(kept["plans"]), set(plans.STAGES))
        self.assertEqual(set(json.loads((export / "packages.json").read_text())), {"python", "pip", "dpkg"})
        self.assertEqual({p.name for p in export.iterdir()}, {"baked", "baked.sha256", "packages.json"})
        shutil.copytree(self.pilot / "out/L4", self.results)
        self.assertEqual(len(list(self.results.iterdir())), 12 if ready else 5)
        for cmd in trial.calls:
            if cmd[0] == "run":
                self.assertIn("--network=none", cmd)
                self.assertIn("--pull=never", cmd)
                self.assertIn("--read-only", cmd)
                self.assertEqual("--mount" in cmd, cmd[-1] == "--compile")
                self.assertEqual("--gpus=all" in cmd, cmd[-1] in ("--compile", "--warmup"))
            if cmd[0] == "build":
                self.assertIn("--pull=false", cmd)
                self.assertEqual(cmd[cmd.index("--network")+1], "none")
        self.assertEqual(live_trial.COMMAND, ["python", "-B", "dual_service.py"])

    def test_cli_in_isolated_mode_only_after_source_checks(self):
        self.inputs()
        self.assertEqual(set(self.code["files"]), set(gate.FILES))
        program = self.bake / "verify_bake.py"
        self.assertEqual(self.code["verifier_sha256"], plans.sha_file(program))
        cli = [sys.executable, "-I", "-B", str(program), self.code["code_sha256"], self.code["bundle"]]
        raw = subprocess.check_output(cli, text=True)
        self.assertEqual(json.loads(raw), self.code)
        self.assertEqual(check.inputs(self.pilot, self.bake), self.code)
        with self.assertRaises(ValueError):
            check.inputs(self.pilot, self.bake, create=True)
        for field in ("bundle", "code_sha256"):
            altered = dict(self.code, **{field: "e"*64})
            with self.assertRaises(ValueError):
                gate.verify(self.bake, altered["code_sha256"], altered["bundle"])
        extra = self.bake / "extra"
        extra.touch()
        with self.assertRaises(ValueError):
            gate.sources(self.bake)
        extra.unlink()
        code = self.bake / "baked_host.py"
        code.write_bytes(b"raise AssertionError()")
        with self.assertRaises(ValueError):
            gate.verify(self.bake, self.code["code_sha256"], self.code["bundle"])
        code.unlink()
        code.symlink_to(HERE / code.name)
        with self.assertRaises(ValueError):
            gate.sources(self.bake)

    def test_all_twelve_files_through_original_client_and_host_checks(self):
        self.inputs()
        self.simulate()
        result = check.collect(self.pilot, self.bake, self.results)
        self.assertTrue(result["clean"])
        self.assertEqual(result["checked_files"], 12)
        self.assertEqual(result["build"]["generated"], 4)
        self.assertEqual(result["http"]["totals"]["correct"], 7)
        self.assertFalse(result["submission_authorized"])
        altered = self.results / "extra.tmp"
        altered.touch()
        with self.assertRaises(ValueError):
            check._read(self.results, self.code)
        altered.unlink()
        stage = self.results / "low.json.gz"
        stage.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            check._read(self.results, self.code)

    def test_plans_and_package_list_survive_a_failed_final_build(self):
        # 원격 최종 이미지 빌드가 시간 제한에 걸려도 컴파일한 계획 4개는 회수할 수 있어야 한다.
        self.inputs("surge-reg", "trim")
        trial = TrialFixture(self.code, self.pilot, self.spec, True)
        trial.fail_final_build = True
        fake_os = Mock(wraps=os)
        fake_os.getuid.return_value = 1002
        with patch.object(host, "_trial", return_value=trial.module), patch.object(host, "os", fake_os), \
                redirect_stdout(io.StringIO()), self.assertRaises(subprocess.TimeoutExpired):
            host.measure(self.code, self.manifest, 850)
        export = self.root / "export"
        kept = plans.verify(export / "baked", (export / "baked.sha256").read_text(), protected=False)
        self.assertEqual((kept["identity"]["profile"], kept["identity"]["policy"]), ("surge-reg", "trim"))
        self.assertEqual({p.name for p in export.iterdir()}, {"baked", "baked.sha256", "packages.json"})
        self.assertFalse((self.pilot / "out").exists())
        builds = [c[c.index("--target")+1] for c in trial.calls if c[0] == "build"]
        self.assertEqual(builds, ["compiler", "baked"])

    def test_prebuilt_final_image_is_checked_and_run_without_any_build(self):
        # 다른 곳에서 만든 최종 이미지를 받아 둔 호스트에서는 빌드·컴파일 없이 같은 검사와 부하만 실행한다.
        self.inputs("surge-reg", "trim")
        trial = TrialFixture(self.code, self.pilot, self.spec, True)
        machine = check._identity(self.code, self.spec, MACHINE, {"device": DRIVER})
        with tempfile.TemporaryDirectory(dir=HERE) as work, tempfile.TemporaryDirectory(dir=HERE) as out:
            trial.pin, trial.total = engine_fixture(Path(work), Path(out), machine)
        trial.add_image("motiphysio-pose:final", host.SERVICE)
        image = trial.tags["motiphysio-pose:final"]["Id"]
        fake_os = Mock(wraps=os)
        fake_os.getuid.return_value = 1002

        def run(**choice):
            with patch.object(host, "_trial", return_value=trial.module), patch.object(host, "os", fake_os), \
                    redirect_stdout(io.StringIO()):
                return host.measure(self.code, self.manifest, 850, **choice)

        for choice in (dict(image=image), dict(pin=trial.pin), dict(image=image, pin="0"*64),
                       dict(image="sha256:" + "e"*64, pin=trial.pin), dict(image="motiphysio-pose:final", pin=trial.pin),
                       dict(image=trial.tags[trial.module.IMAGE]["Id"], pin=trial.pin)):
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                run(**choice)
            self.assertFalse((self.pilot / "out").exists())
        trial.calls.clear()
        trial.module.IMAGE, trial.module.COMMAND = live_trial.IMAGE, live_trial.COMMAND
        self.assertEqual(run(image=image, pin=trial.pin), 0)
        self.assertFalse(any(c[0] == "build" or c[-1] == "--compile" for c in trial.calls))
        self.assertFalse((self.root / "export").exists())
        names = {p.name for p in (self.pilot / "out/L4").iterdir()}
        self.assertIn("loaded.gz", names)
        self.assertNotIn("baked.gz", names)
        record = report._read(self.pilot / "out/L4", "loaded.gz")
        self.assertEqual(set(record["evidence"]), {"service", "inspect", "warmup", "pin"})
        self.assertEqual((record["evidence"]["service"]["image"], record["evidence"]["pin"]), (image, trial.pin))
        self.assertEqual(record["evidence"]["warmup"]["disk_hits"], 4)
        # 회수한 기록은 같은 수집기가 이미지·영수증·예열 증거와 HTTP 원본을 함께 대조한다.
        shutil.copytree(self.pilot / "out/L4", self.results)
        result = check.collect(self.pilot, self.bake, self.results)
        self.assertTrue(result["clean"])
        self.assertEqual(result["mode"], "local_loaded_image_verification")
        self.assertEqual((result["build"]["image"], result["build"]["manifest_sha256"], result["build"]["generated"],
                          result["build"]["preflight_loads"]), (image, trial.pin, 0, 4))
        self.assertEqual(result["checked_files"], 12)
        altered = dict(record, evidence=dict(record["evidence"], pin="0"*64))
        for bad in (altered, dict(record, evidence={k: v for k, v in record["evidence"].items() if k != "warmup"})):
            with self.subTest(keys=sorted(bad["evidence"])), self.assertRaises((ValueError, KeyError)):
                check._loaded(self.code, report._read(self.results, "state.gz"), bad["evidence"])

    def test_reserve_startup_failure_cannot_pass(self):
        self.inputs("reserve-fast", "reserve")
        self.simulate(ready=False)
        result = check.collect(self.pilot, self.bake, self.results)
        self.assertFalse(result["clean"])
        self.assertEqual(result["http"]["status"], "not_ready")
        self.assertEqual(result["checked_files"], 5)
        self.assertFalse(result["submission_authorized"])

    def test_tampering_build_inputs_plan_keys_driver_layers_or_load_path(self):
        self.inputs("reserve-fast", "reserve")
        self.simulate()
        state = report._read(self.results, "state.gz")
        data = check._read(self.results, self.code)
        for keys, value in [
            (("compiler", "bytes"), 20_000_000_001), (("service", "layers"), ["sha256:" + "a"*64]),
            (("service", "image"), "sha256:" + "f"*64), (("warmup", "disk_hits"), 3),
            (("compile", "fresh_builds"), 0), (("inspect", "sha256"), "b"*64),
            (("manifest", "identity", "machine", "driver"), "NVIDIA L4, 591.2"),
            (("manifest", "identity", "files", "direct_trt.py"), "1"*64),
            (("manifest", "identity", "settings", "strategy"), "trim"),
            (("manifest", "identity", "stages", "normal-det", "options", "maximum"), 3),
            (("manifest", "plans", "normal-pose", "key"), "7"*64),
        ]:
            record = deepcopy(data["evidence"])
            target = record
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            if keys[0] == "manifest":
                for action in ("compile", "inspect", "warmup"):
                    record[action]["sha256"] = gate.digest(plans.canonical(record["manifest"]))
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                check._evidence(self.code, self.spec, state, record)

    def test_current_six_profiles_match_independent_stage_reconstruction(self):
        raw = json.loads((LOCAL / "measurements/l4-surge-20261223.json").read_bytes())
        spec = measured_spec(raw)
        for family, policy in (("surge", "trim"), ("reserve", "reserve")):
            for choice in ("fast", "head", "reg"):
                code = dict(profile=f"{family}-{choice}", policy=policy, files={n: "d"*64 for n in gate.FILES})
                expected = check._identity(code, spec, MACHINE, {"device": DRIVER})
                group = raw["scores"][f"final-surge-{choice}-b4"]["placement_id"]
                place = raw["placements"][group]
                for label, stage in expected["stages"].items():
                    mode, name = label.split("-")
                    actual = place[mode]["fast"][name]
                    self.assertEqual(stage["key"], actual["cache_key"])
                    self.assertEqual(stage["profile"], actual["profile"])
                    self.assertEqual(stage["outputs"], actual["output_names"])
                    self.assertEqual(stage["options"], actual["options"])
                    self.assertEqual(expected["runtime"], actual["runtime"])

    def test_connected_image_was_built_from_current_code(self):
        """코드만 고치고 예전 이미지를 연결해 둔 상태를 잡는다. 엔진 키와 빌드 코드 해시를 지금 소스로 다시 계산한다."""
        images = json.loads((LOCAL.parent / "exam/images.json").read_text(encoding="utf-8"))
        if not images:
            self.skipTest("기준 이미지를 쓰는 상태에서는 대조할 맞춤 이미지가 없습니다.")
        self.assertEqual(images, {"Pose": CONNECTED["address"]}, "연결한 주소와 검증 기록을 함께 바꾸지 않았습니다.")
        baked = json.loads((LOCAL / "measurements" / CONNECTED["baked"]).read_bytes())
        loaded = json.loads((LOCAL / "measurements" / CONNECTED["loaded"]).read_bytes())
        self.assertEqual(loaded["build"]["manifest_sha256"], baked["build"]["manifest_sha256"])
        spec = bundle.images.expected("trt-dual")
        hashes = {name: gate.digest(gate.payload(check.HERE / name)) for name in gate.FILES}
        code = dict(profile=baked["profile"], policy=baked["policy"], files=hashes)
        expected = check._identity(code, spec, MACHINE, {"device": DRIVER})
        self.assertEqual({slot: stage["key"] for slot, stage in expected["stages"].items()},
                         baked["build"]["engine_keys"], "엔진을 만든 뒤 direct_trt.py나 엔진 설정이 바뀌었습니다.")
        # 서버·전처리·엔진 선택 코드와 모델까지 이미지에 들어간 파일 전체를 대조한다.
        self.assertEqual(baked["build"].get("files_sha256"), gate.fingerprint(expected["files"]),
                         "이미지를 만든 뒤 그 안에 들어가는 파일이 바뀌었습니다.")
        self.assertEqual(loaded["build"]["code_sha256"], gate.fingerprint(hashes),
                         "이미지를 검증한 뒤 빌드·기동 코드가 바뀌었습니다.")

    def test_real_worker_warmup_and_admission_policy_on_stub_models(self):
        for profile, policy in (("surge-fast", "trim"), ("reserve-fast", "reserve")):
            env = dict(DUAL_PROFILE=profile, DUAL_POLICY=policy, DUAL_BACKEND="trt-dual")
            _, _, settings = dual.configure(env)
            normal, busy = _Trace("normal"), _Trace("busy")
            model = dual.experiment(profile).Engine(normal, busy)
            workers = service._workers(dual, model, profile, settings)
            with patch.dict(sys.modules, {"numpy": _numpy(), "fast_jpeg": SimpleNamespace(decode_jpeg=len)}), \
                    patch.object(dual, "create_app") as app:
                service._warm(workers)
                service._app(dual, model, settings, workers)
                self.assertEqual(app.call_args.kwargs.get("track_backlog", False), profile.startswith("reserve"))
                self.assertEqual(app.call_args.kwargs["pending_batches"], 2)
                # 배포되는 진입점이다. 이 인자가 빠지면 엔진이 잠겨도 프로세스가 끝나지 않는다.
                self.assertEqual(app.call_args.kwargs["broken"], model.broken)
                self.assertEqual(model.busy_wait_ms, settings["busy_wait_ms"])
                self.assertEqual(model.execution(())["routes"]["arrivals"], 0)
                for branch in (normal, busy):
                    self.assertEqual([n for _, n, _ in branch.events], [1, 2, 3, 4]*2)
                    self.assertEqual(len({t for _, _, t in branch.events}), 2)

    def test_compile_inspect_new_process_warmup_and_serve_order(self):
        # 장치와 경로 권한만 시험용 구현으로 대체한다. 작업 디렉터리와 해시는 실제로 검사한다.
        raw = json.loads((LOCAL / "measurements/l4-surge-20261223.json").read_bytes())
        spec = measured_spec(raw)
        code = dict(profile="surge-fast", policy="trim", files={k: "a"*64 for k in gate.FILES})
        identity = check._identity(code, spec, MACHINE, {"device": DRIVER})
        placement = raw["placements"][raw["scores"]["final-surge-fast-b4"]["placement_id"]]
        app = self.root / "app"
        app.mkdir(mode=0o700)
        calls = []

        def prepare(sample, *, cache, threads):
            self.assertEqual((len(sample), threads), (4, 2))
            source = cache == app / "baked"
            calls.append(source)
            current = deepcopy(placement)
            for slot, stage in identity["stages"].items():
                mode, key = slot.split("-")
                row = current[mode]["fast"][key]
                data = b"dummy-plan-" + slot.encode()
                sha = gate.digest(data)
                row.update(cache_hit=source, engine_bytes=len(data), engine_sha256=sha)
                path = cache / (stage["key"] + "." + sha + ".plan")
                if source:
                    self.assertEqual(path.read_bytes(), data)
                else:
                    self.assertFalse(path.exists())
                    path.write_bytes(data)
            model = dual.surge_runtime.Engine(_Trace("normal"), _Trace("busy"))
            return SimpleNamespace(prepare=lambda name: (model, current))

        fake_torch = Mock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.device_count.return_value = 1
        direct = SimpleNamespace(_runtime=lambda: (object(), identity["runtime"]))
        env = dict(DUAL_PROFILE=code["profile"], DUAL_POLICY=code["policy"], DUAL_BACKEND="trt-dual")
        modules = dict(numpy=_numpy(), direct_trt=direct, fast_jpeg=SimpleNamespace(decode_jpeg=len))
        original, verify = builtins.__import__, plans.verify
        self.stack.enter_context(patch.dict(sys.modules, modules))
        sys.modules.pop("torch", None)

        def substitute(name, *args, **kwargs):
            return fake_torch if name == "torch" else original(name, *args, **kwargs)

        def use_local_work(dir):
            self.assertEqual(dir, "/tmp")
            return tempfile.TemporaryDirectory(dir=self.root)

        self.stack.enter_context(patch.object(builtins, "__import__", substitute))
        self.stack.enter_context(patch.object(service, "os", SimpleNamespace(
            environ=env, getuid=lambda: 10001, getgid=lambda: 10001)))
        self.stack.enter_context(patch.object(service, "sys", SimpleNamespace(
            modules=sys.modules, platform="linux", flags=SimpleNamespace(no_user_site=True))))
        self.stack.enter_context(patch.object(service, "tempfile", SimpleNamespace(TemporaryDirectory=use_local_work)))
        self.stack.enter_context(patch.object(service, "APP", app))
        self.stack.enter_context(patch.object(service, "EXPORT", app))
        self.stack.enter_context(patch.object(service, "_files", return_value=identity["files"]))
        self.stack.enter_context(patch.object(service, "_machine", return_value=MACHINE))
        self.stack.enter_context(patch.object(service, "_identity", return_value=identity))
        self.stack.enter_context(patch.object(dual.surge_runtime, "Factory", side_effect=prepare))
        web = self.stack.enter_context(patch.object(dual, "create_app"))
        roots = self.stack.enter_context(patch.object(plans, "image_root"))
        self.stack.enter_context(patch.object(plans, "verify", side_effect=lambda f, p, **kw: verify(f, p, protected=False)))
        compiled = service._run("compile")
        self.assertEqual((compiled["fresh_builds"], compiled["disk_hits"]), (4, 0))
        self.stack.enter_context(patch.object(plans, "pinned", return_value=compiled["sha256"]))
        with self.assertRaises(ValueError):
            service._run("compile")
        self.assertEqual(service._run("inspect")["sha256"], compiled["sha256"])
        warm = service._run("warmup")
        self.assertEqual((warm["fresh_builds"], warm["disk_hits"]), (0, 4))
        self.assertIs(service._run("serve"), web.return_value)
        self.assertEqual(calls, [False, True, True])
        self.assertEqual([c.kwargs["readonly"] for c in roots.call_args_list], [True, True, False, True, True])
        one = next((app / "baked").glob("*.plan"))
        one.chmod(0o644)
        one.write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            service._run("serve")
        self.assertEqual(calls, [False, True, True])
        web.assert_called_once()


if __name__ == "__main__":
    unittest.main()
