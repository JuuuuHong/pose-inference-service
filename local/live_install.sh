#!/usr/bin/env bash
# GCP 일회용 Ubuntu 22.04 측정 머신에 서비스와 확인용 클라이언트만 준비한다.
# 개인 노트북이나 기존 서비스가 있는 호스트에서는 실행하지 않는다.
set -euo pipefail
umask 077
# 둘째 인자 --tools-only는 도커와 GPU 런타임만 설치한다. 다른 곳에서 만든 최종 이미지를 받아 검증할 때 쓴다.
if [[ ( $# != 1 && $# != 2 ) || $1 != --disposable-l4 || ( $# == 2 && $2 != --tools-only )
      || $EUID == 0 || $(uname -m) != x86_64 ]]; then
    echo "일회용 L4 호스트 일반 사용자만 실행할 수 있습니다." >&2
    exit 2
fi
cd "$HOME/pilot"
python3 -I -B verify_bundle.py
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == "NVIDIA L4" ]]
[[ $(. /etc/os-release && echo "$ID-$VERSION_ID") == ubuntu-22.04 ]]
# https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
install_tools() {
    sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=100 install -qq -y --no-install-recommends "$@"
}
if ! command -v docker >/dev/null; then
    sudo apt-get -qq update
    install_tools docker.io
fi
sudo systemctl start docker
if [[ -n $(sudo docker container ls --all --quiet) ]]; then
    echo "기존 컨테이너가 있는 호스트이므로 중단합니다." >&2
    exit 2
fi
if ! command -v nvidia-ctk >/dev/null; then
    sudo apt-get -qq update
    if ! apt-cache show nvidia-container-toolkit >/dev/null 2>&1; then
        install_tools ca-certificates curl gnupg
        keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
        curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --batch --yes --dearmor -o "$keyring"
        sudo chmod 0644 "$keyring"
        curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
            sed "s#deb https://#deb [signed-by=$keyring] https://#g" |
            sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
        sudo apt-get -qq update
    fi
    install_tools nvidia-container-toolkit
fi
if ! sudo docker info --format '{{json .Runtimes}}' | python3 -I -c 'import json, sys;sys.exit("nvidia" not in json.load(sys.stdin))'; then
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
fi
sudo docker version --format '{{.Server.Version}}'
nvidia-ctk --version
df -Pk /var/lib/docker | tail -1
if [[ $# == 2 ]]; then
    echo "도구만 설치하고 이미지 빌드는 건너뜀"
    exit 0
fi
# 묶음을 umask 077로 풀면 빌드 문맥의 파일이 0600이 되어 이미지 안의 UID 10001이 읽지 못한다.
# 서비스 이미지에 들어가는 두 문맥만 읽기 권한을 되돌린다. 클라이언트와 원본 사진은 그대로 둔다.
chmod -R u=rwX,go=rX base overlay
# 설치와 모델 빌드 외에는 컨테이너가 외부 네트워크를 쓰지 않는다.
sudo docker build --platform linux/amd64 -t motiphysio-ort:local base
sudo docker build --platform linux/amd64 --network none --pull=false -t motiphysio-trt-dual:local overlay
python3 -I -B live_trial.py --inspect
