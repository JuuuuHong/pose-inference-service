"""공개한 추론 이미지 주소를 제출 파일에 연결한다. 템플릿은 세 곳만 바꾸고 검증한 후보 구성과 대조한다.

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
import dual_candidate

ROOT = Path(__file__).resolve().parent.parent
# L4에서 37분 부하와 최종 이미지 기동을 확인한 구성이다. 이미지에 넣은 엔진 4개도 이 구성으로 만들었다.
PROFILE, POLICY = "surge-reg", "trim"
NOTE = "          # 평시 FP32, 혼잡 시 혼합 정밀도 엔진과 접수 대기 정책을 고른다. 엔진은 이미지에 들어 있다.\n"


def connect(text, address):
    """기준 이미지 형태의 템플릿 문자열에서 세 곳만 바꾼 문자열과 이미지 목록, 계약 검사 결과를 돌려준다."""
    env = dual_candidate.environment(PROFILE, POLICY)
    entries = "".join(f"            - {{Name: {key}, Value: {value}}}\n" for key, value in env.items())
    changes = (("  ReferenceImageUri: {Type: String}\n", "  ImagePose: {Type: String}\n"),
               ("          Image: !Ref ReferenceImageUri\n",
                "          Image: !Ref ImagePose\n" + NOTE + "          Environment:\n" + entries))
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError("기준 이미지 형태의 템플릿이 아닙니다. 이미 연결했는지 확인하세요.")
        text = text.replace(before, after)
    images = {"Pose": address}
    kit = candidate.kit
    errors = kit.check_images(images)
    if errors:
        raise ValueError(f"이미지 주소를 확인하세요. {errors}")
    result = contract.check(text, images, expected_env=env)
    actual = kit.load_template(text)
    rendered = kit.load_template(dual_candidate.render(PROFILE, POLICY)[0])
    # 후보 생성기는 설명 문구를 바꾼다. 그 밖의 자원·파라미터·출력은 전부 같아야 한다.
    if (not result["custom_image"] or result["image_parameter"] != "ImagePose" or not result["environment_matched"]
            or actual != dict(rendered, Description=actual["Description"])):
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
