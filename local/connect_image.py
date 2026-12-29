"""공개한 추론 이미지 주소를 제출 파일에 연결한다. 템플릿은 두 곳만 바꾸고 검증한 후보 구성과 대조한다.

연결하기 전 형태는 제출 템플릿에서 그 두 곳만 되돌린 것이다. 호스트 신호의 변수와 Quiet 경보는 그대로 있다.
기준 이미지는 신호를 내지 않으므로 그 형태로 배포하면 경보는 요청 수만 본다.

검사만:  python -B local/connect_image.py <이미지 주소>
적용:    python -B local/connect_image.py <이미지 주소> --write

--write는 exam/template.yaml과 exam/images.json을 바꾼다. 이미지를 올리거나 제출하지 않는다.
"""
import argparse
import json
from pathlib import Path
import sys

import candidate
import deployment_contract as contract
import elastic

ROOT = Path(__file__).resolve().parent.parent
# 이미지는 고르는 환경 변수 없이 그대로 실행한다. 설정은 모두 코드에 있다(local/fused_service.py).
# 템플릿이 주는 변수는 호스트 신호를 보낼 지표 이름 공간 하나다.
CHANGES = (("  ReferenceImageUri: {Type: String}\n", "  ImagePose: {Type: String}\n"),
           ("          Image: !Ref ReferenceImageUri\n", "          Image: !Ref ImagePose\n"))


def rendered(address):
    """공통 후보 생성기로 만든 같은 구성의 템플릿. 제출 템플릿과 설명 문구만 달라야 한다."""
    return candidate.kit.load_template(candidate._render(address, 2, True, {}, elastic.START, signal=True)[0])


def connect(text, address):
    """기준 이미지 형태의 템플릿 문자열에서 두 곳만 바꾼 문자열과 이미지 목록, 계약 검사 결과를 돌려준다."""
    for before, after in CHANGES:
        if text.count(before) != 1:
            raise ValueError("기준 이미지 형태의 템플릿이 아닙니다. 이미 연결했는지 확인하세요.")
        text = text.replace(before, after)
    images = {"Pose": address}
    kit = candidate.kit
    errors = kit.check_images(images)
    if errors:
        raise ValueError(f"이미지 주소를 확인하세요. {errors}")
    result = contract.check(text, images, expected_env={})
    actual = kit.load_template(text)
    # 후보 생성기는 설명 문구를 바꾼다. 그 밖의 자원·파라미터·출력은 전부 같아야 한다.
    if (not result["custom_image"] or result["image_parameter"] != "ImagePose" or not result["environment_matched"]
            or not result["host_signal"]
            or actual != dict(rendered(address), Description=actual["Description"])):
        raise ValueError("연결한 템플릿이 검증한 후보 구성과 다릅니다.")
    return text, images, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("address", help="로그인 없이 받을 수 있는 공개 이미지 주소")
    parser.add_argument("--write", action="store_true", help="exam/template.yaml과 exam/images.json에 반영")
    args = parser.parse_args(argv)
    template, listing = ROOT / "exam/template.yaml", ROOT / "exam/images.json"
    if json.loads(listing.read_text(encoding="utf-8")):
        parser.error("exam/images.json에 이미 이미지가 있습니다.")
    text, images, result = connect(template.read_text(encoding="utf-8"), args.address)
    if args.write:
        template.write_text(text, encoding="utf-8")
        listing.write_text(json.dumps(images) + "\n", encoding="utf-8")
    print(json.dumps(dict(written=args.write, images=images, security_points=result["security_points"],
                          ops_points=result["ops_points"], max_hourly_usd=result["max_hourly_usd"],
                          planned_startup_limit_s=result["planned_startup_limit_s"]), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
