"""컨테이너·샘플 혼입과 실제 실행 설정·원본 판정의 불일치를 차단한다."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import live_bundle as bundle
import live_trial as trial
import live_validation as validation
from test_live_http import tiny, raw_fixture


ID = "sha256:" + "a" * 64
MANIFEST = dict(suite="live", profile="surge-fast", policy="fill")


def configured():
    host = dict(NetworkMode="none", Privileged=False, ReadonlyRootfs=True, Init=True, CapDrop=["ALL"],
                NanoCpus=3_000_000_000, Memory=12 * 2**30, MemorySwap=12 * 2**30, ShmSize=2**30,
                Tmpfs={"/tmp": "rw,nosuid,nodev,size=2048m"}, DeviceRequests=[dict(Count=-1, Capabilities=[["gpu"]])])
    return dict(Image=ID, HostConfig=host, State=dict(Running=True, OOMKilled=False, ExitCode=0),
                Config=dict(User="10001:10001", Cmd=trial.COMMAND, WorkingDir="/app",
                            Env=["NVIDIA_TF32_OVERRIDE=0", "DUAL_PROFILE=surge-fast", "DUAL_POLICY=fill"]))


def state_files(spec, manifest, folder):
    receipt = dict(group="trt-dual", checked_sha256=trial.fingerprint(spec), files=len(spec["files"]),
                   cases=len(spec["cases"]))
    state = dict(mode="L4_container", profile=manifest["profile"], policy=manifest["policy"],
                 bundle=trial.fingerprint(manifest), device="NVIDIA L4, 580.196.07",
                 image=ID, bytes=16_000_000_000, receipt=receipt, deadline_s=900)
    settings = trial.configured(configured(), ID, manifest)
    files = {p.name: bundle._digest(p) for p in folder.glob("*.gz")}
    return state, dict(state=state, files=files, first=settings, last=settings, client_code=0)


class LivePackage(unittest.TestCase):
    def test_scope(self):
        paths = bundle.mapping()
        self.assertEqual({k for k in paths if k.startswith("client/")},
                         {"client/" + name for name in (*bundle.PROBE, "server.py", "pipeline.py")})
        for key in paths:
            self.assertNotIn("answer", key)
            self.assertNotIn("credential", key)
            self.assertNotIn("sample", key)
            self.assertFalse(".." in Path(key).parts)
            self.assertTrue((bundle.ROOT / paths[key]).is_file())
        self.assertEqual(len([f for f in bundle._names() if f.endswith(".jpg")]), 1000)
        self.assertFalse([f for f in bundle._names() if f.endswith(".jpg") and not f.startswith("client/")])
        for key in ("overlay/Dockerfile", "base/Dockerfile"):
            for line in (bundle.ROOT / paths[key]).read_text().splitlines():
                if line.startswith("COPY "):
                    for source in line.split()[1:-1]:
                        self.assertIn(str(Path(key).parent / source), paths)

    def test_package(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            pilot = root / "pilot"
            for name in ("demo.py", "client.jpg"):
                (root / name).write_bytes(b"test" if name.endswith("py") else b"\xff\xd8\xff\xd9")
            spec = dict(dual=True, group="trt-dual", cases=[["surge-fast", "fill", dict(service="surge-fast"), {}]],
                        files={"demo.py": bundle._digest(root / "demo.py")}, models={})
            with patch.object(bundle, "ROOT", root), patch.object(bundle.images, "expected", return_value=spec), \
                    patch.object(bundle, "mapping", return_value={"base/demo.py": "demo.py"}), \
                    patch.object(bundle.bundle, "_items", return_value=([(root / "client.jpg", None)] * 1000, {})):
                with self.assertRaises(ValueError):
                    bundle.build(pilot, "surge-fast", "other")
                data = bundle.build(pilot, "surge-fast", "fill")
                self.assertEqual(bundle.verify(pilot), data)
                subprocess.run([sys.executable, "-I", "-B", str(pilot / "verify_bundle.py")], check=True)
                (pilot / "out").mkdir()
                self.assertEqual(bundle.verify(pilot), data)
                (root / "demo.py").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    bundle.verify(pilot)
                self.assertEqual(bundle.verify(pilot, current=False), data)
                bad = pilot / "base/answers.py"
                bad.write_bytes(b"x")
                with self.assertRaises(ValueError):
                    bundle.verify(pilot, current=False)
                bad.unlink()
                sample = pilot / "client/sample/0010.jpg"
                sample.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    bundle.verify(pilot, current=False)
                sample.unlink()
                sample.symlink_to(root / "client.jpg")
                with self.assertRaises(ValueError):
                    bundle.verify(pilot, current=False)

    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "info.json"
            path.write_text('{"files":{"key":1,"key":2}}')
            with self.assertRaises(ValueError):
                bundle._read(path)


class ActualContainer(unittest.TestCase):
    def test_finish_reports_stop_before_removing_container(self):
        # 정지에 걸린 시간과 종료 코드, 마지막 로그는 컨테이너를 지우기 전에만 읽을 수 있다.
        name, calls = "c" * 64, []

        def docker(*args, timeout=40):
            calls.append(args[:-1])
            self.assertEqual(args[-1], name)
            if args[0] == "stop":
                # 서버가 12초 동안 요청을 더 받고 정리까지 마칠 시간을 주고, 명령 제한은 그보다 길어야 한다.
                self.assertEqual(timeout, 50)
            return ""

        def shown(command, timeout):
            self.assertEqual(tuple(command[:len(trial.DOCKER)]), tuple(trial.DOCKER))
            self.assertEqual(command[-1], name)
            calls.append((command[len(trial.DOCKER)],))

        with patch.object(trial, "docker", docker), patch.object(trial.sp, "run", shown), \
                patch("builtins.print") as said:
            trial.finish(name)
        self.assertEqual(calls, [("logs",), ("stop", "--time", "30"), ("inspect",), ("logs",), ("container", "rm")])
        self.assertEqual(said.call_args.args[0], "컨테이너 정지")

    def test_finish_removes_container_when_stop_report_fails(self):
        # 종료 기록 조회는 참고용이다. 조회가 멈추거나 실패해도 측정 결과를 실패로 바꾸지 않고 컨테이너를 지운다.
        name = "c" * 64
        for broken in (trial.sp.TimeoutExpired("docker", 15), OSError("docker")):
            calls = []

            def docker(*args, timeout=40):
                calls.append(args[0])
                return ""

            def shown(command, timeout):
                calls.append(command[len(trial.DOCKER)])
                if "stop" in calls:
                    raise broken

            with self.subTest(type(broken).__name__), patch.object(trial, "docker", docker), \
                    patch.object(trial.sp, "run", shown), patch("builtins.print") as said:
                trial.finish(name)
                self.assertEqual(calls, ["logs", "stop", "inspect", "logs", "container"])
                failed = [c.args[1] for c in said.call_args_list if c.args[0] == "컨테이너 종료 기록 조회 실패"]
                self.assertEqual(failed, ["inspect", "logs"])

    def test_run_args(self):
        server = trial.service_args(ID, "surge-fast", "fill")
        client = trial.probe_args(ID, "a"*64, Path("sample"), Path("result"), 123, 900)
        self.assertEqual(server[-1], ID)
        self.assertNotIn("--mount", server)
        self.assertIn("--network=none", server)
        self.assertIn("container:" + "a"*64, client)
        self.assertNotIn("--gpus=all", client)
        self.assertNotIn("DUAL_POLICY=fill", client)
        for args in (server, client):
            self.assertIn("--read-only", args)
            self.assertNotIn("--publish", args)
            self.assertIn("--pull=never", args)
            self.assertIn("--cap-drop=ALL", args)
        self.assertIn("10001:10001", server)
        self.assertIn("type=bind,src=sample,dst=/probe,readonly", client)

    def test_limits(self):
        self.assertEqual(trial.configured(configured(), ID, MANIFEST)["memory_bytes"], 12 * 2**30)
        for k, value in (("CapDrop", []), ("Tmpfs", {}), ("NanoCpus", 4_000_000_000),
                         ("ReadonlyRootfs", False), ("Binds", ["local"]), ("PortBindings", {"8080/tcp": []}),
                         ("NetworkMode", "host"), ("DeviceRequests", []), ("Init", False),
                         ("Privileged", True), ("Memory", 0), ("MemorySwap", -1), ("ShmSize", 0)):
            raw = configured()
            raw["HostConfig"][k] = value
            with self.subTest(k=k), self.assertRaises(ValueError):
                trial.configured(raw, ID, MANIFEST)
        for k, value in (("Env", []), ("Cmd", ["other"]), ("User", "10001"), ("Entrypoint", ["sh"])):
            raw = configured()
            raw["Config"][k] = value
            with self.subTest(k=k), self.assertRaises(ValueError):
                trial.configured(raw, ID, MANIFEST)

    def test_local_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = {"files": {}, "cases": []}
            state, host = state_files(spec, MANIFEST, Path(temp))
            validation.verify_host(MANIFEST, spec, state, host)
            for replacement in ({"running": False}, {"cpus": 4}, {"user": "10001"}, {"oom": True}):
                altered = dict(host, last=dict(host["last"], **replacement))
                with self.assertRaises(ValueError):
                    validation.verify_host(MANIFEST, spec, state, altered)
            for key, value in (("bytes", 20_000_000_001), ("image", "latest"), ("bundle", "e" * 64),
                               ("deadline_s", 811), ("device", "other"), ("profile", "surge-head")):
                wrong = dict(state, **{key: value})
                with self.subTest(k=key), self.assertRaises(ValueError):
                    validation.verify_host(MANIFEST, spec, wrong, dict(host, state=wrong))

    def test_e2e(self):
        with tiny(), tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "results"
            out.mkdir()
            raw_fixture(out)
            # 미니어처의 4초 한도만 실제 전송기의 900초 설정으로 옮긴다.
            sweep = validation.client.sweep
            summary = sweep.read(out / "summary.gz")
            summary["state"]["deadline_s"] = 900
            for name in summary["files"]:
                item = sweep.read(out / name)
                item["state"]["deadline_s"] = 900
                sweep.save(out / name, item)
                summary["files"][name] = bundle._digest(out / name)
            sweep.save(out / "summary.gz", summary)
            spec = {"files": {}, "cases": []}
            (root / "image.json").write_text(json.dumps(spec))
            state, host = state_files(spec, MANIFEST, out)
            trial.record(out, "state.gz", state)
            trial.record(out, "host.gz", host)
            with patch.object(bundle, "verify", return_value=MANIFEST):
                result = validation.review(root, out)
                self.assertTrue(result["clean"])
                self.assertFalse(result["submission_authorized"])
                self.assertTrue(result["deployment"]["environment_matched"])
                with self.assertRaises(ValueError):
                    trial.record(out, "host.gz", host)
                (out / "low.json.gz").write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    validation.review(root, out)


if __name__ == "__main__":
    unittest.main()
