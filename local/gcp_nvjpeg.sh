#!/usr/bin/env bash
# 일회용 L4의 관절 입력 실험에서만 CUDA 12.4.1용 디코더를 추가한다.
set -euo pipefail
umask 077
cd "$HOME/pilot"
python3 -I -B verify_bundle.py
test "$(python3 -I -B -c 'import json; print(json.load(open("manifest.json"))["suite"])')" = warp
test -f "$HOME/ort-env/trt-ready"
test "$(uname -m)" = x86_64
export PYTHONDONTWRITEBYTECODE=1 UV_NO_PROGRESS=1 UV_HTTP_TIMEOUT=60
echo 'nvidia-nvjpeg-cu12==12.3.1.117 --hash=sha256:765cbc55a2d36a79a30cc6fa0efcc8c5e40d8a06efe514f28c246daa36554582' | \
    "$HOME/uv" pip install --python "$HOME/ort-env/bin/python" --only-binary :all: --no-deps --require-hashes -r -
"$HOME/ort-env/bin/ort-python" -B -c 'import nvjpeg_decode as j; j._library(); print("nvJPEG 버전·라이브러리 확인", j.PACKAGE)'
