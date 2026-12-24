"""새 이미지가 검증한 소스와 고정된 설정을 사용하는지 로컬에서만 대조한다."""
import hashlib
import json
from pathlib import Path
import subprocess

import branch_runtime
import tensor_runtime


ROOT = Path(__file__).resolve().parents[1]
FILES = ("tensor_runtime", "tensor_service", "trt_pipeline", "ort_service", "direct_trt", "trt_accuracy",
         "trt_selective", "trt_precision", "fast_jpeg", "onnx_cpu", "onnx_bench", "kernel_runtime",
         "trt_branches", "branch_runtime")


def expected():
    files = [ROOT / "local" / (name + ".py") for name in FILES]
    files.extend(ROOT / "inference" / name for name in ("server.py", "batch_pixels.py"))
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    options = [(name, suffix, cfg, option) for study in (tensor_runtime, branch_runtime)
               for name, cfg in study.profiles().items() for suffix, option in study.policies(name)]
    if (len(hashes) != len(files) or len(options) != 22
            or len({(name, suffix) for name, suffix, *_ in options}) != len(options)):
        raise ValueError("로컬에서 검증할 파일과 연산 정책 수를 확인하세요.")
    return dict(files=hashes, cases=options)


COMMAND = """
import hashlib, json, os, pathlib, sys
import tensor_service as service
data = json.load(sys.stdin)
assert os.getuid() == 10001 and os.getgid() == 10001
assert os.environ.get('ORT_BACKEND') == '' and os.environ.get('PORT') == '8080'
assert 'torch' not in sys.modules
for name, sha in data['files'].items():
    assert hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest() == sha, name
for name, suffix, config, option in data['cases']:
    env = dict(os.environ, TENSOR_PROFILE=name, TENSOR_POLICY=suffix)
    assert service.configure(env) == (name, config, option)
    tf32 = any(config[k + '_precision'] == 'tf32' for k in ('pose', 'det'))
    if tf32:
        assert 'NVIDIA_TF32_OVERRIDE' not in env
    else:
        assert env.get('NVIDIA_TF32_OVERRIDE') == '0'
import onnx_cpu, direct_trt
onnx_cpu.verify_manifest(compact=True, packaged=True)
assert direct_trt.Options(precision='tf32').precision == 'tf32'
print(json.dumps(dict(files=len(data['files']), cases=len(data['cases']), gpu=False)))
"""


def main():
    result = subprocess.run(
        ["docker", "run", "--rm", "-i", "--platform", "linux/amd64", "--network", "none",
         "--pull", "never", "--read-only", "--cap-drop", "ALL", "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m",
         "motiphysio-trt-tensor:local", "python", "-B", "-c", COMMAND],
        input=json.dumps(expected()), text=True, stdout=subprocess.PIPE, check=True, timeout=120)
    print(result.stdout.strip())


if __name__ == "__main__":
    main()
