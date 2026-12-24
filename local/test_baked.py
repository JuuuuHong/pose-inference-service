"""외부 연결·GPU·컨테이너 없이 계획 파일 계약과 기동 전 차단 경로를 검사한다."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


HERE = Path(__file__).resolve().parent
LOCAL = next(p for p in (HERE, *HERE.parents) if (p / "dual_service.py").is_file())
sys.path.insert(0, str(HERE))
sys.path.append(str(LOCAL))
sys.path.append(str(LOCAL.parent / "inference"))
import baked_plans as plans
import baked_service as service
import dual_service as dual


def digest(blob):
    return sha256(blob).hexdigest()


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dest = self.root / "dest"
        self.work = self.root / "work"
        self.work.mkdir()
        self.dest.mkdir(mode=0o700)
        self.records = {}
        for slot in plans.STAGES:
            content = b"test-fixture-" + slot.encode()
            key, sha = digest(slot.encode()), digest(content)
            (self.work / f"{key}.{sha}.plan").write_bytes(content)
            self.records[slot] = dict(key=key, sha256=sha, bytes=len(content))
        self.identity = {"stages": {k: {"key": r["key"]} for k, r in self.records.items()}}
        self.folder = self.dest / "baked"

    def export(self):
        self.pin = plans.export(self.work, self.dest, self.identity, self.records)

    def verify(self):
        return plans.verify(self.folder, self.pin, protected=False)

    def test_exact_published_file_set_and_no_second_export(self):
        self.export()
        self.assertEqual(self.verify(), dict(schema=1, plans=self.records, identity=self.identity))
        self.assertEqual(len(list(self.folder.iterdir())), 5)
        for f in self.folder.iterdir():
            self.assertEqual(f.stat().st_mode & 0o777, 0o444)
        with self.assertRaises(ValueError):
            self.export()

    def test_stale_private_work_or_destination(self):
        x = self.work / ".stale"
        x.write_bytes(b"")
        with self.assertRaises(ValueError):
            self.export()
        x.unlink()
        self.dest.chmod(0o755)
        with self.assertRaises(ValueError):
            self.export()

    def test_stored_plan_cannot_change_and_rotate_own_sha(self):
        self.export()
        file = next(self.folder.glob("*.plan"))
        data = self.verify()
        before = file.read_bytes()
        file.chmod(0o644)
        file.write_bytes(before[::-1])
        with self.assertRaises(ValueError):
            self.verify()
        sha = digest(before[::-1])
        key, old, _ = file.name.split(".")
        file.rename(file.with_name(f"{key}.{sha}.plan"))
        for slot in data["plans"].values():
            if slot["sha256"] == old:
                slot["sha256"] = sha
        manifest = self.folder / plans.MANIFEST
        manifest.chmod(0o644)
        manifest.write_bytes(plans.canonical(data))
        with self.assertRaisesRegex(ValueError, "영수증"):
            self.verify()

    def test_plan_links_and_misplaced_folder(self):
        self.export()
        file = next(self.folder.glob("*.plan"))
        original = self.root / "real"
        file.rename(original)
        file.symlink_to(original)
        with self.assertRaises(ValueError):
            self.verify()
        file.unlink()
        os.link(original, file)
        with self.assertRaises(ValueError):
            self.verify()
        original.unlink()
        self.verify()
        alias = self.root / "alias"
        alias.symlink_to(self.folder)
        with self.assertRaises(ValueError):
            plans.verify(alias, self.pin, protected=False)

    def test_missing_partial_extra_and_manifest_link(self):
        self.export()
        file = next(self.folder.glob("*.plan"))
        moved = self.root / "removed"
        file.rename(moved)
        with self.assertRaises(ValueError):
            self.verify()
        moved.rename(file)
        tmp = self.folder / "x.tmp"
        tmp.touch()
        with self.assertRaises(ValueError):
            self.verify()
        tmp.unlink()
        source = self.folder / plans.MANIFEST
        source.rename(moved)
        source.symlink_to(moved)
        with self.assertRaises(ValueError):
            self.verify()

    def test_duplicate_metadata_even_when_hash_matches(self):
        self.export()
        f = self.folder / plans.MANIFEST
        f.chmod(0o644)
        f.write_bytes(b'{"schema":1,' + f.read_bytes()[1:])
        self.pin = digest(f.read_bytes())
        with self.assertRaisesRegex(ValueError, "중복"):
            self.verify()

    def test_missing_duplicate_oversized_and_boolean(self):
        for field, replacement in (("key", self.records["normal-det"]["key"]),
                                   ("sha256", self.records["normal-det"]["sha256"]),
                                   ("key", "../not-a-file"), ("bytes", True),
                                   ("bytes", plans.MAX_PLAN + 1), ("bytes", 0)):
            records = deepcopy(self.records)
            records["busy-det"][field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                plans._filenames(records)
        records = deepcopy(self.records)
        for record in records.values():
            record["bytes"] = plans.MAX_PLAN
        with self.assertRaises(ValueError):
            plans._filenames(records)
        del records["busy-det"]
        with self.assertRaises(ValueError):
            plans._filenames(records)

    def test_protected_permissions_and_readonly_root(self):
        self.export()
        with patch.object(os, "getuid", return_value=10001), patch.object(Path, "cwd", return_value=Path("/app")), \
                patch.object(plans, "_dir"), patch.object(Path, "read_text", return_value="1 1 0:1 / / ro\n") as mounts:
            with patch.object(os, "statvfs", return_value=SimpleNamespace(f_flag=0)):
                with self.assertRaises(ValueError):
                    plans.image_root(Path("/app"), readonly=True)
            with patch.object(os, "statvfs", return_value=SimpleNamespace(f_flag=os.ST_RDONLY)):
                plans.image_root(Path("/app"), readonly=True)
                for mount in ("/app", "/app/baked", "/app/baked.sha256", "/app/baked/key.plan"):
                    mounts.return_value = "1 1 0:1 / / ro\n2 1 0:2 / " + mount + " ro\n"
                    with self.assertRaises(ValueError):
                        plans.image_root(Path("/app"), readonly=True)
        self.assertEqual(len(self.verify()["plans"]), 4)
        if os.getuid():
            with self.assertRaises(ValueError):
                plans.verify(self.folder, self.pin)


class RealEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads((LOCAL / "measurements/l4-surge-20261223.json").read_bytes())

    def teams(self, profile):
        group = self.raw["scores"][f"final-{profile}-b4"]["placement_id"]
        return deepcopy(self.raw["placements"][group])

    def fresh_stages(self, profile):
        # 두 번째와 세 번째 구성은 검출기만 새로 빌드했다. 같은 키·엔진의 최초 생성 기록으로만
        # 검증기를 시험한다. 이 묶음을 한 번의 실제 기동으로 채택하거나 저장하지 않는다.
        group = self.teams(profile)
        first = self.teams("surge-fast")
        for mode in service.MODES:
            for stage, row in group[mode]["fast"].items():
                if row["cache_hit"]:
                    other = first[mode]["fast"][stage]
                    self.assertEqual(row["cache_key"], other["cache_key"])
                    self.assertEqual(row["engine_sha256"], other["engine_sha256"])
                    group[mode]["fast"][stage] = other
        return group

    def spec(self, place):
        steps = {}
        for mode in service.MODES:
            for name, d in place[mode]["fast"].items():
                selection = d.get("selective", {})
                steps[mode + "-" + name] = dict(key=d["cache_key"], graph_sha256=d["graph_sha256"],
                                               options=d["options"], profile=d["profile"], outputs=d["output_names"],
                                               policy_sha256=selection.get("policy_sha256"),
                                               scope=selection.get("receipt", {}).get("scope"))
        return dict(stages=steps, runtime=place["normal"]["fast"]["det"]["runtime"])

    def test_real_compile_records(self):
        for profile in ("surge-fast", "surge-head", "surge-reg"):
            placement = self.fresh_stages(profile)
            spec = self.spec(placement)
            records = service._checked_engines(placement, spec, loaded=False)
            self.assertEqual(len(records), 4)
            size = sum(row["bytes"] for row in records.values())
            self.assertLess(16_915_442_137 + size, plans.LIMIT)
            with self.assertRaises(ValueError):
                service._checked_engines(placement, spec, loaded=True)

    def test_real_report_does_not_qualify_partial_reuse(self):
        for profile in ("surge-head", "surge-reg"):
            mixed = self.teams(profile)
            with self.assertRaises(ValueError):
                service._checked_engines(mixed, self.spec(mixed), loaded=False)
            with self.assertRaises(ValueError):
                service._checked_engines(mixed, self.spec(mixed), loaded=True)
        baseline = self.fresh_stages("surge-reg")
        spec = self.spec(baseline)
        for field, replacement in (("cache_hit", True), ("engine_reused", True), ("tf32", True),
                                   ("captured_batches", [1, 2, 4]), ("cache_key", "0"*64),
                                   ("inspected_batch", True), ("int8", True), ("peak_bins", 6),
                                   ("confidence", True), ("summary_bytes", 37), ("raw_bytes_per_image", 1)):
            placement = deepcopy(baseline)
            placement["busy"]["fast"]["det"][field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                service._checked_engines(placement, spec, loaded=False)
        for field, replacement in (("policy_sha256", "0"*64), ("strict", True),
                                   ("inspection", {"conflicting_io": {"foo": 1}})):
            placement = deepcopy(baseline)
            placement["busy"]["fast"]["det"]["selective"][field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                service._checked_engines(placement, spec, loaded=False)

    def test_changed_machine_or_policy_before_loading(self):
        placement = self.teams("surge-fast")
        spec = dict(self.spec(placement), machine={"driver": "580.1", "sm": 58}, policy="trim", files={"a": "b"})
        records = service._checked_engines(placement, spec, loaded=False)
        receipt = dict(identity=spec, plans=records)
        factory = Mock(return_value=("mock", placement))
        for change in (dict(machine={"driver": "580.2", "sm": 58}), dict(policy="split"),
                       dict(files={"a": "c"}), dict(runtime=dict(spec["runtime"], capability=[8, 0]))):
            with self.assertRaises(ValueError):
                service._restore(factory, HERE, dict(spec, **change), receipt)
            factory.assert_not_called()
        for mode in service.MODES:
            for d in placement[mode]["fast"].values():
                d["cache_hit"] = True
        self.assertEqual(service._restore(factory, HERE, spec, receipt), "mock")
        placement["normal"]["fast"]["pose"]["engine_sha256"] = "1" * 64
        with self.assertRaises(ValueError):
            service._restore(factory, HERE, spec, receipt)

    def test_serve_reads_gpu_from_device_when_nvidia_smi_fails(self):
        """기동 때 nvidia-smi가 없거나 멈춰도 고정 엔진을 쓴다. 컴파일과 독립 예열은 전처럼 실패한다."""
        import subprocess
        device = SimpleNamespace(name="NVIDIA L4", multi_processor_count=58, total_memory=23_000_000_000)
        torch = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=Mock(return_value=device)))
        built = {"driver": "NVIDIA L4, 580.196.07", "sm": 58, "memory": 23_034_000_000}
        placement = self.teams("surge-fast")
        spec = dict(self.spec(placement), machine=built, policy="trim", files={"a": "b"})
        receipt = dict(identity=spec, plans=service._checked_engines(placement, spec, loaded=False))
        for mode in service.MODES:
            for d in placement[mode]["fast"].values():
                d["cache_hit"] = True
        failures = (FileNotFoundError("nvidia-smi"), PermissionError("nvidia-smi"),
                    subprocess.TimeoutExpired("nvidia-smi", 12), subprocess.CalledProcessError(9, "nvidia-smi"))
        for failure in failures:
            with self.subTest(failure=type(failure).__name__), \
                    patch.object(service.subprocess, "check_output", side_effect=failure):
                with self.assertRaises(type(failure)):
                    service._machine(torch)
                with self.assertLogs(level="WARNING"):
                    machine = service._machine(torch, strict=False)
                self.assertEqual(machine, {"driver": "NVIDIA L4, 0.0", "sm": 58, "memory": 23_000_000_000})
                factory = Mock(return_value=("mock", placement))
                with self.assertLogs(level="WARNING"):
                    self.assertEqual(service._restore(factory, HERE, dict(spec, machine=machine), receipt), "mock")
        # 명령이 동작하면 전과 같은 값을 돌려주고, 출력이 L4가 아니면 기동에서도 거부한다.
        with patch.object(service.subprocess, "check_output", return_value="NVIDIA L4, 580.178.04\n"):
            self.assertEqual(service._machine(torch, strict=False),
                             {"driver": "NVIDIA L4, 580.178.04", "sm": 58, "memory": 23_000_000_000})
        with patch.object(service.subprocess, "check_output", return_value="Tesla T4, 580.178.04\n"), \
                self.assertRaises(ValueError):
            service._machine(torch, strict=False)
        # 장치 정보가 L4가 아니면 대체 경로로 읽어도 영수증 대조에서 막힌다.
        other = SimpleNamespace(name="Tesla T4", multi_processor_count=40, total_memory=15_000_000_000)
        torch.cuda.get_device_properties.return_value = other
        with patch.object(service.subprocess, "check_output", side_effect=FileNotFoundError("nvidia-smi")), \
                self.assertLogs(level="WARNING"):
            machine = service._machine(torch, strict=False)
        factory = Mock(return_value=("mock", placement))
        with self.assertRaises(ValueError):
            service._restore(factory, HERE, dict(spec, machine=machine), receipt)
        factory.assert_not_called()

    def test_same_l4_with_other_driver_patch_or_memory_report_still_loads(self):
        # 빌드한 클라우드와 배포 클라우드는 같은 L4라도 드라이버 세부 버전이 다르다.
        placement = self.teams("surge-fast")
        built = {"driver": "NVIDIA L4, 580.196.07", "sm": 58, "memory": 23_000_000_000}
        spec = dict(self.spec(placement), machine=built, policy="trim", files={"a": "b"})
        receipt = dict(identity=spec, plans=service._checked_engines(placement, spec, loaded=False))
        for mode in service.MODES:
            for d in placement[mode]["fast"].values():
                d["cache_hit"] = True
        factory = Mock(return_value=("mock", placement))
        other = {"driver": "NVIDIA L4, 580.178.04", "sm": 58, "memory": 22_900_000_000}
        with self.assertLogs(level="WARNING"):
            self.assertEqual(service._restore(factory, HERE, dict(spec, machine=other), receipt), "mock")
        with self.assertNoLogs(level="WARNING"):
            self.assertEqual(service._restore(factory, HERE, spec, receipt), "mock")
        for machine in (dict(other, sm=40), dict(other, driver="NVIDIA A10G, 580.178.04")):
            factory.reset_mock()
            with self.subTest(machine=machine), self.assertRaises(ValueError):
                service._restore(factory, HERE, dict(spec, machine=machine), receipt)
            factory.assert_not_called()

    @unittest.skipUnless(all(find_spec(name) for name in ("numpy", "torch", "cv2", "onnx", "onnxruntime")),
                         "실제 direct_trt 모듈을 불러올 수 있는 CPU 환경이 필요합니다.")
    def test_original_cache_keys_match_direct_trt_on_all_six_profiles(self):
        import direct_trt
        import trt_selective
        for sample in ("fast", "head", "reg"):
            place = self.fresh_stages("surge-" + sample)
            runtime = place["normal"]["fast"]["det"]["runtime"]
            files = {"direct_trt.py": runtime["adapter_sha256"]}
            files.update({f"results/onnx-compact/{k}.onnx": v for k, v in trt_selective.SOURCE.items()})
            for family, suffix in (("surge", "trim"), ("reserve", "reserve")):
                name, config, policy = dual.configure({"DUAL_PROFILE": f"{family}-{sample}",
                                                        "DUAL_POLICY": suffix, "DUAL_BACKEND": "trt-dual"})
                with patch.object(service, "_files", return_value=files):
                    identity = service._identity(dual, direct_trt, name, suffix, config, policy, runtime, {})
                records = service._checked_engines(place, identity, loaded=False)
                self.assertEqual(len(records), 4)


if __name__ == "__main__":
    unittest.main()
