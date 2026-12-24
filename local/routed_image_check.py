"""새 이미지마다 UID, 파일 해시, 고정된 포트와 해당 정책의 초기화를 오프라인으로 검사한다."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import ort_context
import routed_runtime as runtime
import dual_runtime
import reserve_runtime
import surge_runtime
import trt_selective


ROOT = Path(__file__).resolve().parents[1]
SHARED = ("local/request_rate.py", "local/peak_policy.py", "local/peak_graph.py", "local/routed_runtime.py",
          "local/routed_service.py", "local/trt_pipeline.py", "local/kernel_runtime.py", "inference/simcc.py",
          "inference/pose_graph.py", "inference/detector_graph.py", "inference/server.py")
FILES = {runtime.TORCH: ("inference/model.py", "inference/pipeline.py", "local/peak_adaptive.py",
                        "local/peak_service.py", "local/precision_fallback.py", "local/peak_runtime.py"),
         runtime.TRT: ("local/direct_trt.py", "local/trt_precision.py", "local/ort_service.py",
                       "local/fast_jpeg.py", "local/trt_accuracy.py", "local/blend_engine.py")}
# ORT에서 상속한 전처리·후처리 파일까지 빌드 입력과 같은 목록으로 대조한다.
FILES[dual_runtime.TRT] = ("inference/server.py", "inference/batch_pixels.py",
    "local/request_rate.py", "local/dual_service.py", "local/dual_runtime.py", "local/dual_engine.py",
    "local/surge_runtime.py", "local/reserve_runtime.py", "local/branch_runtime.py", "local/tensor_runtime.py",
    "local/trt_branches.py",
    *("local/" + key for key in ort_context.FILES if key.endswith(".py")))


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def expected(group):
    dual = group == dual_runtime.TRT
    sources = (dual_runtime, surge_runtime, reserve_runtime) if dual else (runtime,)
    files = FILES[group] if dual else SHARED + FILES[group]
    hashes = {Path(p).name: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files}
    cases = [(name, suffix, config, policy) for source in sources for name, config in source.profiles().items()
             if config["group"] == group for suffix, policy in source.policies(name)]
    if len(hashes) != len(files) or not cases or len({(name, key) for name, key, _, _ in cases}) != len(cases):
        raise ValueError("빌드 파일 이름이 겹치거나 검사할 조합이 없습니다.")
    data = dict(group=group, files=hashes, cases=cases, dual=dual)
    if dual:
        # 모델 자체는 이미지 내부에서 한 번만 읽는다. 호스트에서는 고정 해시와 설정만 사용한다.
        from dual_candidate import image
        data["env"] = image()
        data["models"] = {k: hashlib.sha256((ROOT / "local" / k).read_bytes()).hexdigest()
                          for k in ort_context.FILES if k.endswith(".json")}
        data["models"].update({f"results/onnx-compact/{k}.onnx": v for k, v in trt_selective.SOURCE.items()})
    return data


COMMAND = """
import hashlib, inspect, json, os, pathlib, sys
if not __debug__:
    raise RuntimeError("검사를 비활성화한 실행 모드는 사용할 수 없습니다.")
data = json.load(sys.stdin)
if data['dual']:
    import dual_service as service
    prefix = 'DUAL'
    assert all(os.environ.get(k) == v for k, v in data['env'].items())
    assert 'DUAL_PROFILE' not in os.environ and 'DUAL_POLICY' not in os.environ
    for path, sha in data['models'].items():
        if not path.endswith('.onnx'):
            assert hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest() == sha, path
else:
    import routed_service as service
    prefix = 'ROUTED'
assert os.getuid() == 10001 and os.getgid() == 10001
assert os.environ[prefix + '_BACKEND'] == data['group']
assert 'torch' not in sys.modules and 'on_arrival' in inspect.signature(service.create_app).parameters
for name, sha in data['files'].items():
    assert hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest() == sha, name
for name, suffix, config, option in data['cases']:
    env = dict(os.environ)
    env[prefix + '_PROFILE'], env[prefix + '_POLICY'] = name, suffix
    actual = service.configure(env)
    assert json.dumps(actual, sort_keys=True) == json.dumps([name, config, option], sort_keys=True)
if data['group'] == service.runtime.TRT:
    import onnx_cpu
    if data['dual']:
        import dual_engine, direct_trt, ort_service, reserve_runtime, surge_runtime, trt_branches
        import server
        assert service.create_app is server.create_app and callable(server.PendingAdmission.adjust)
        assert callable(surge_runtime.Engine.set_admission)
        assert 'track_backlog' in inspect.signature(server.Batcher).parameters
        assert service.reserve_runtime is reserve_runtime and reserve_runtime.Engine.track_backlog is True
        assert 'trace' in inspect.signature(reserve_runtime.Engine.configure).parameters
        assert 'backlog' in inspect.signature(reserve_runtime.Engine.detect_people).parameters
    else:
        import blend_engine, peak_graph
    onnx_cpu.verify_manifest(compact=True, packaged=True)
    if data['dual']:
        packed = json.loads((onnx_cpu.COMPACT / 'manifest.json').read_text())
        for name in ('det', 'pose'):
            assert packed[name]['sha256'] == data['models']['results/onnx-compact/' + name + '.onnx']
else:
    import peak_adaptive, peak_graph, peak_runtime, peak_service
summary = dict(group=data['group'], files=len(data['files']), cases=len(data['cases']))
if data['dual']:
    summary['checked_sha256'] = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
print(json.dumps(summary))
"""


def dual_receipt(image_id, data):
    """실제 이미지의 불변 ID와 검사한 코드·모델·환경·정책 전체를 하나로 식별한다."""
    if not isinstance(image_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ValueError("로컬에서 검사한 이미지 ID가 필요합니다.")
    if data["group"] != dual_runtime.TRT or data["dual"] is not True:
        raise ValueError("두 엔진 전용 이미지만 확인할 수 있습니다.")
    return dict(group=data["group"], files=len(data["files"]), cases=len(data["cases"]),
                checked_sha256=_digest(data), image_id=image_id)


def _local_id(image):
    # 실행 시 검사 명령이 기본 CMD를 가린다. 이름표 대신 검사한 ID로 실행한다.
    # 개인 환경 변수와 빌드 이력은 조회하지 않는다.
    # Entrypoint가 비어 있으면 속성 자체가 생략되는 Docker 출력도 있다.
    fields = (".Id", ".Os", ".Architecture", ".Config.User", ".Config.WorkingDir",
              '(index .Config "Entrypoint")', ".Config.Cmd")
    fmt = "[" + ",".join("{{json " + key + "}}" for key in fields) + "]"
    info = subprocess.run(["docker", "image", "inspect", "--format", fmt, image],
                          text=True, stdout=subprocess.PIPE, check=True, timeout=20)
    image_id, system, arch, user, work, entry, command = json.loads(info.stdout)
    if ((system, arch, user, work) != ("linux", "amd64", "10001:10001", "/app")
            or entry not in (None, []) or command != ["python", "-B", "dual_service.py"]):
        raise ValueError("실제 이미지의 사용자 또는 기본 서비스 실행 조건이 다릅니다.")
    return image_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dual-receipt", action="store_true", help="두 엔진의 로컬 확인 기록 한 건만 출력")
    args = parser.parse_args(argv)
    for group in ((dual_runtime.TRT,) if args.dual_receipt else FILES):
        data = expected(group)
        image = f"motiphysio-{group}:local"
        if data["dual"]:
            image = _local_id(image)
            receipt = dual_receipt(image, data)
        result = subprocess.run(
            ["docker", "run", "--rm", "-i", "--platform", "linux/amd64", "--network", "none",
             "--pull", "never", "--read-only", "--cap-drop", "ALL", "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m",
             image, "python", "-B", "-c", COMMAND],
            input=json.dumps(data), text=True, stdout=subprocess.PIPE, check=True, timeout=120)
        if data["dual"]:
            observed = dict(json.loads(result.stdout), image_id=image)
            if _digest(receipt) != _digest(observed):
                raise ValueError("실제 이미지 검사 기록이 바로 전 확인한 소스와 다릅니다.")
            print(json.dumps(observed))
        else:
            print(result.stdout.strip())


if __name__ == "__main__":
    main()
