#!/usr/bin/env bash
# 일회용 Ubuntu 22.04 NVIDIA 580 가상 머신의 일반 사용자로 실행한다.
set -euo pipefail
umask 077
cd "$HOME"
export UV_NO_PROGRESS=1 UV_HTTP_TIMEOUT=120
# 기존 64장 측정 환경은 유지한다. 확장 패키지는 설치 전에 먼저 검증한다.
bundle=0
extra=()
if [[ -e pilot/manifest.json || -e pilot/verify_bundle.py || -e pilot/l4_sweep.py || -e pilot/l4_http.py ]]; then
    python3 -I -B pilot/verify_bundle.py
    bundle=1
    extra+=(aiohttp==3.14.5)
    export PYTHONDONTWRITEBYTECODE=1
fi
fetch() {
    local url=$1 file=$2 digest=$3
    if ! echo "$digest  $file" | sha256sum --check --status 2>/dev/null; then
        curl --fail --show-error --silent --location --retry 2 --connect-timeout 10 --max-time 270 "$url" -o "$file"
        echo "$digest  $file" | sha256sum --check
    fi
}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
fetch https://files.pythonhosted.org/packages/82/2e/71128f4d8235d7d82560f0c9ab305f26880a2122e4402f464dff7aae14f1/uv-0.14.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl uv.zip db600d1278ae358b79cad74f956e1e147a9d234303dbf67c2749bb9f0446bb66
python3 -c 'import zipfile,pathlib; z=zipfile.ZipFile("uv.zip");pathlib.Path("uv").write_bytes(z.read(next(n for n in z.namelist() if n.endswith("/uv"))))'
chmod 700 uv
if ! test -x env/bin/python; then ./uv venv --python /usr/bin/python3 env; fi
suite=""
if (( bundle )); then
    suite=$(python3 -I -B -c 'import json; print(json.load(open("pilot/manifest.json")).get("suite", ""))')
fi
if (( $# )) && [[ ! ( $# == 1 && $1 == --ort-only && $suite == endurance ) ]]; then
    echo '전용 환경 선택은 연속 부하용 패키지에서만 지원합니다.' >&2
    exit 2
fi
if [[ $suite == refine || $suite == finish || $suite == kernels || $suite == flow || $suite == warp || $suite == dual ||
      $suite == tensor || $suite == branches || $suite == surge || $suite == reserve || $suite == tactics ||
      ( $suite == endurance && ${1:-} == --ort-only ) ]]; then
    # 축약 ONNX 전용 비교는 MMDetection·MMPose 가중치와 두 번째 CUDA 런타임을 내려받지 않는다.
    if ! python3 -c 'import ctypes; [ctypes.CDLL(name) for name in ("libgomp.so.1", "libgthread-2.0.so.0")]' 2>/dev/null; then
        sudo apt-get -qq update
        sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=100 install -qq -y --no-install-recommends libgomp1 libglib2.0-0
    fi
    if [[ $suite == warp ]] && { ! command -v gcc >/dev/null || ! test -r /usr/include/python3.10/Python.h; }; then
        # Triton은 처음 한 번 드라이버 호출용 C 확장 모듈을 만든다.
        sudo apt-get -qq update
        sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=100 install -qq -y --no-install-recommends gcc libc6-dev python3-dev
    fi
    timeout --kill-after=10s 300s bash pilot/gcp_ort_setup.sh
    cd "$HOME/pilot"
    "$HOME/ort-env/bin/ort-python" -c 'import torch, cv2, aiohttp, direct_trt, fast_jpeg, trt_selective, trt_precision, trt_pipeline, server, l4_refine; assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name().endswith(" L4")'
    if [[ $suite == kernels || $suite == flow || $suite == dual || $suite == tensor || $suite == endurance ]]; then
        "$HOME/ort-env/bin/ort-python" -B -c 'import kernel_runtime, l4_kernels, trt_accuracy'
    fi
    if [[ $suite == flow || $suite == endurance ]]; then
        "$HOME/ort-env/bin/ort-python" -B -c 'import flow_runtime, l4_flow, flow_stats'
    fi
    if [[ $suite == dual || $suite == tensor || $suite == endurance ]]; then
        "$HOME/ort-env/bin/ort-python" -B -c 'import dual_engine, dual_runtime, l4_dual'
    fi
    if [[ $suite == tensor || $suite == endurance ]]; then
        "$HOME/ort-env/bin/ort-python" -B -c 'import tensor_runtime, l4_tensor'
    fi
    if [[ $suite == branches ]]; then
        "$HOME/ort-env/bin/ort-python" -B -c 'import trt_branches, branch_runtime, l4_branches, l4_tensor'
    fi
    if [[ $suite == surge || $suite == endurance ]]; then
        "$HOME/ort-env/bin/ort-python" -B -c 'import trt_branches, branch_runtime, l4_branches, surge_runtime, l4_surge'
    fi
    if [[ $suite == reserve ]]; then
        "$HOME/ort-env/bin/ort-python" -B -c 'import reserve_runtime, l4_reserve, l4_surge'
    fi
    if [[ $suite == tactics ]]; then
        "$HOME/ort-env/bin/ort-python" -B -c 'import tactic_runtime, l4_tactics, l4_tensor'
    fi
    if [[ $suite == warp ]]; then
        "$HOME/ort-env/bin/ort-python" -B -c 'import torch, triton, gpu_pose, gpu_pose_kernel, warp_runtime, l4_warp; assert triton.__version__ == "3.1.0"'
    fi
    if [[ $suite == endurance ]]; then
        "$HOME/ort-env/bin/ort-python" -B -c 'import l4_endurance, l4_continuous'
    fi
    echo '축약 ONNX 전용 환경 준비 완료'
    exit 0
fi
sudo install -d -o "$(id -un)" -g "$(id -gn)" /models /opt/mmpose
(
    cd /models
    fetch https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_x_8xb32-300e_coco/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth cc79b9ae0970f7f597e2aa5f81663129f3aa24e5612549b4f1a383da7fff825d
    fetch https://download.openmmlab.com/mmpose/v1/wholebody_3d_keypoint/rtmw3d/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.pth rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.pth b0a0eab7ca501e2c88028fe1cfd78b50c7130e220d39541da7f669e5de25e6ca
) &
weights=$!
(
    fetch https://codeload.github.com/open-mmlab/mmpose/tar.gz/759b39c13fea6ba094afc1fa932f51dc1b11cbf9 pose.tar.gz ac08b47a5b792ee41034536e68488ecab7af2f553584ecd02b7fbac0f5a4b003
    tar xzf pose.tar.gz -C /opt/mmpose --strip-components=1
) &
pose=$!
(
    packages=()
    if ! python3 -c 'import ctypes;ctypes.CDLL("libGL.so.1");ctypes.CDLL("libgthread-2.0.so.0")' 2>/dev/null; then
        packages+=(libgl1 libglib2.0-0)
    fi
    if (( bundle )) && ! (command -v gcc >/dev/null && command -v g++ >/dev/null &&
                             test -f /usr/include/python3.10/Python.h && test -f /usr/include/stdlib.h); then
        packages+=(gcc g++ libc6-dev python3-dev)
    fi
    if (( ${#packages[@]} )); then
        sudo apt-get -qq update
        sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=100 install -qq -y --no-install-recommends "${packages[@]}"
    fi
) &
libs=$!
export VIRTUAL_ENV="$HOME/env"
export PATH="$VIRTUAL_ENV/bin:$PATH"
wheel=mmcv-2.1.0-cp310-cp310-manylinux1_x86_64.whl
fetch "https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/$wheel" "$wheel" a95a64e12fa88c568d4384e6d5f42230e9e407e2b052f0b8da2ef859dc079b53
./uv pip install pip==24.3.1 setuptools==75.8.0 wheel==0.45.1
./uv pip install --no-build-isolation-package chumpy torch==2.1.2 torchvision==0.16.2 numpy==1.26.2 \
    opencv-python==4.10.0.84 mmengine==0.10.7 "./$wheel" mmdet==3.3.0 mmpose==1.3.2 \
    chumpy==0.70 xtcocotools==1.14.3 setuptools==75.8.0 yapf==0.40.1 scipy==1.15.3 "${extra[@]}"
wait "$weights"
wait "$pose"
wait "$libs"
cd "$HOME/pilot"
export PYTHONPATH=/opt/mmpose/projects/rtmpose3d
python -B -c 'import torch,cv2,mmcv.ops,mmdet,mmpose,rtmpose3d,model,person,simcc;print(torch.__version__,torch.cuda.get_device_name());assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith(" L4")'
if (( bundle )); then
    gcc --version >/dev/null
    g++ --version >/dev/null
    python -B -c 'import aiohttp,batch_pixels,compile_features,detector_graph,half_weights,pipeline,pose_graph,server,l4_http,l4_plan,l4_sweep'
    if [[ $suite == peaks || $suite == endurance || $suite == routed ]]; then
        python -B -c 'import peak_runtime, peak_graph, peak_policy, l4_peaks'
    fi
    if [[ $suite == routed || $suite == endurance ]]; then
        python -B -c 'import request_rate, peak_adaptive, l4_routed'
    fi
fi
echo '환경 준비 완료'
if (( bundle )) && [[ -f gcp_ort_setup.sh ]]; then
    if timeout --kill-after=10s 240s bash gcp_ort_setup.sh; then
        if [[ $suite == routed ]]; then
            "$HOME/ort-env/bin/ort-python" -B -c 'import peak_graph, blend_engine, routed_runtime, l4_routed'
        fi
        echo '별도 ONNX Runtime 및 TensorRT 라이브러리 준비 완료'
    else
        setup_status=$?
        if [[ -f "$HOME/ort-env/ort-ready" ]]; then
            echo "TensorRT 준비 실패(종료 $setup_status). 기본 PyTorch와 ORT CUDA 환경 유지." >&2
        else
            echo "ONNX 환경 준비 실패(종료 $setup_status). 기본 PyTorch 환경 유지." >&2
        fi
    fi
fi
