#!/usr/bin/env bash
# ONNX 패키지 전용 환경이다. 공식 PyTorch 환경에는 설치하거나 경로를 추가하지 않는다.
set -euo pipefail
umask 077
cd "$HOME/pilot"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONDONTWRITEBYTECODE=1 UV_NO_PROGRESS=1 UV_HTTP_TIMEOUT=90
python3 -I -B verify_bundle.py
test -f results/onnx-compact/manifest.json
runtime="$HOME/ort-env"
if ! test -x "$runtime/bin/python"; then
    "$HOME/uv" venv --python /usr/bin/python3 "$runtime"
fi
# 같은 환경에서 재시도할 때 이전 성공 표시가 남지 않도록 한다.
rm -f "$runtime/ort-ready" "$runtime/trt-ready"
export VIRTUAL_ENV="$runtime"
export PATH="$runtime/bin:$PATH"
"$HOME/uv" pip install --python "$runtime/bin/python" --only-binary :all: \
    pip==24.3.1 setuptools==75.8.0 wheel==0.45.1 torch==2.5.1 numpy==1.26.4 \
    opencv-python-headless==4.10.0.84 aiohttp==3.14.5 Pillow==11.2.1 \
    onnx==1.17.0 onnxruntime-gpu==1.20.2
cat > "$runtime/bin/ort-python" <<'WRAPPER'
#!/usr/bin/env bash
# CUDA와 TensorRT 공유 라이브러리는 이 프로세스에서만 우선 탐색한다.
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export VIRTUAL_ENV="$HOME/ort-env"
export PATH="$VIRTUAL_ENV/bin:$PATH"
site="$VIRTUAL_ENV/lib/python3.10/site-packages"
for path in "$site"/nvidia/*/lib "$site"/tensorrt_libs "$site"/onnxruntime/capi; do
    if [[ -d $path ]]; then
        export LD_LIBRARY_PATH="$path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
exec "$VIRTUAL_ENV/bin/python" -B "$@"
WRAPPER
chmod 700 "$runtime/bin/ort-python"
"$runtime/bin/ort-python" - <<'PY'
import ctypes
import sys
import torch
import onnxruntime as ort
import onnx_bench

if sys.version_info[:2] != (3, 10) or not torch.cuda.is_available():
    raise RuntimeError("ONNX용 Python 3.10과 CUDA 장치 확인 실패")
if "CUDAExecutionProvider" not in ort.get_available_providers():
    raise RuntimeError("ONNX Runtime CUDA 공급자 누락")
ctypes.CDLL("libonnxruntime_providers_cuda.so")
print("ONNX Runtime CUDA 라이브러리 준비", ort.__version__, torch.__version__)
PY
touch "$runtime/ort-ready"
# TensorRT 준비에 실패해도 이미 검증한 ORT CUDA 경로는 유지한다.
"$HOME/uv" pip install --python "$runtime/bin/python" --no-build-isolation tensorrt-cu12==10.4.0
"$runtime/bin/ort-python" - <<'PY'
import ctypes
import torch
import tensorrt
import onnxruntime as ort

if "TensorrtExecutionProvider" not in ort.get_available_providers():
    raise RuntimeError("ONNX Runtime TensorRT 공급자 누락")
ctypes.CDLL("libonnxruntime_providers_tensorrt.so")
print("TensorRT 라이브러리 준비", tensorrt.__version__)
PY
touch "$runtime/trt-ready"
