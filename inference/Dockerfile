# 공식 기준 코드와 동일한 가중치와 버전으로 빌드한다.
FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime AS runtime
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONPATH=/opt/mmpose/projects/rtmpose3d:/opt/reference_v1
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install 'numpy<2' 'opencv-python-headless<4.11' 'opencv-python<4.11' mmengine==0.10.7 \
    && python -m pip install --only-binary=mmcv mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html \
    && python -m pip install 'numpy<2' mmdet==3.3.0 mmpose==1.3.2 'aiohttp>=3.10,<4' 'setuptools<81' 'yapf==0.40.1'
ARG MMPOSE_COMMIT=759b39c13fea6ba094afc1fa932f51dc1b11cbf9
RUN git init /opt/mmpose && cd /opt/mmpose \
    && git fetch --depth 1 https://github.com/open-mmlab/mmpose.git "${MMPOSE_COMMIT}" && git checkout --detach FETCH_HEAD
WORKDIR /models
RUN wget -q https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_x_8xb32-300e_coco/rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth \
    && wget -q https://download.openmmlab.com/mmpose/v1/wholebody_3d_keypoint/rtmw3d/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.pth \
    && echo 'cc79b9ae0970f7f597e2aa5f81663129f3aa24e5612549b4f1a383da7fff825d  rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth' | sha256sum -c - \
    && echo 'b0a0eab7ca501e2c88028fe1cfd78b50c7130e220d39541da7f669e5de25e6ca  rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.pth' | sha256sum -c -
COPY docs/assets/reference_v1.zip /opt/reference.zip
RUN echo '0aee99f60b4ede108191c7daf91c96bd4d79a1ee002d4ab1ff4268ac70c8871b  /opt/reference.zip' | sha256sum -c - \
    && python -m zipfile -e /opt/reference.zip /opt \
    && python -c 'import make_answers, mmcv.ops, mmdet, mmpose, rtmpose3d'
FROM runtime AS service
WORKDIR /app
ENV HOME=/tmp XDG_CACHE_HOME=/tmp/.cache MPLCONFIGDIR=/tmp/matplotlib
COPY inference/*.py /app/
USER 10001:10001
EXPOSE 8080
CMD ["python", "server.py"]
