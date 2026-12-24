"""빌드와 측정 패키지의 큰 가중치만 파일 시스템 복제로 복사한다."""
from pathlib import Path
import shutil
import subprocess
import sys


def copy_input(source: Path, target: Path):
    if target.exists() or target.is_symlink() or source.is_symlink() or not source.is_file():
        raise ValueError("묶음의 입력은 일반 파일이어야 하며 복사 위치는 비어 있어야 합니다.")
    if sys.platform == "darwin" and source.suffix == ".onnx" and source.stat().st_size >= 64 * 2**20:
        # APFS에서 내용이 달라질 때만 블록을 추가한다. 권한·이름은 원본과 분리한다.
        subprocess.run(["/bin/cp", "-c", str(source.resolve()), str(target.resolve())], check=True)
    else:
        shutil.copyfile(source, target)
    if target.samefile(source) or target.stat().st_size != source.stat().st_size:
        raise ValueError("묶음의 복사본이 원본과 분리되었는지 확인하세요.")
