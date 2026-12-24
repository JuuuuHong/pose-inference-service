"""서비스 빌드에 필요한 파일만 임시 디렉터리에 복사한다. 연습 자료는 제외한다."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
if __package__:
    from .stage_files import copy_input
else:
    from stage_files import copy_input


HERE = Path(__file__).resolve().parent
INFERENCE = HERE.parent / "inference"
FILES = ("ort_service.py", "native_cpu.py", "onnx_bench.py", "onnx_cpu.py", "onnx_export.py", "onnx_fixed.py", "onnx_best.py",
         "onnx_compact.py", "ort_fastpath.py", "direct_trt.py", "tie_order.py",
         "fast_jpeg.py", "trt_precision.py", "trt_selective.py", "trt_pipeline.py", "confidence_rules.py",
         "trt_stream.py", "finish_runtime.py", "trt_accuracy.py", "mixed_runtime.py", "kernel_runtime.py",
         "flow_runtime.py",
         "results/native-graphs/config.json", "results/onnx-graphs/manifest.json",
         "results/onnx-compact/manifest.json", "results/onnx-compact/det.onnx", "results/onnx-compact/pose.onnx")


def stage(folder):
    if folder.is_symlink() or not folder.is_dir() or any(folder.iterdir()):
        raise ValueError("빈 빌드 폴더가 필요합니다.")
    files = {name: HERE / name for name in FILES}
    files.update({"Dockerfile": INFERENCE / "Dockerfile.ort", "batch_pixels.py": INFERENCE / "batch_pixels.py",
                  "server.py": INFERENCE / "server.py"})
    for name, src in files.items():
        if not src.is_file() or src.resolve() != src:
            raise ValueError(f"빌드 소스 누락 또는 연결 파일 {name}")
        dst = folder / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        copy_input(src, dst)
        dst.chmod(0o644)
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="로컬 linux/amd64 이미지 빌드")
    parser.add_argument("--local-runtime", action="store_true", help="기존 로컬 런타임만 사용")
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--cuda-only", action="store_true", help="TensorRT를 설치하지 않는 CUDA 전용 이미지")
    targets.add_argument("--both", action="store_true", help="한 번 준비한 파일을 두 이미지에 공통 사용")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE / "results") as tmp:
        root = Path(tmp)
        files = stage(root)
        print(json.dumps(dict(files=files, bytes=sum((root / n).stat().st_size for n in files))), flush=True)
        if not args.build:
            return
        if args.local_runtime:
            # 실행 단계만 남겨 패키지 설치와 외부 다운로드를 차단한다.
            dockerfile = root / "Dockerfile"
            _, service = dockerfile.read_text().split("FROM ${ORT_RUNTIME} AS ort-service\n")
            dockerfile.write_text("ARG ORT_RUNTIME=motiphysio-ort-runtime:local\n"
                                  "FROM ${ORT_RUNTIME} AS ort-service\n" + service)
        for cuda_only in ((False, True) if args.both else (args.cuda_only,)):
            tag = "motiphysio-ort-cuda:local" if cuda_only else "motiphysio-ort:local"
            cmd = ["docker", "build", "--platform", "linux/amd64", "-t", tag]
            if args.local_runtime:
                base = "motiphysio-ort-cuda-runtime:local" if cuda_only else "motiphysio-ort-runtime:local"
                subprocess.run(["docker", "image", "inspect", base], stdout=subprocess.DEVNULL, check=True)
                cmd.extend(["--network", "none", "--pull=false", "--build-arg", "ORT_RUNTIME=" + base])
            elif cuda_only:
                cmd.extend(["--build-arg", "ORT_RUNTIME=ort-cuda"])
            subprocess.run(cmd + [str(root)], check=True)


if __name__ == "__main__":
    main()
