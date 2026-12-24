"""명시한 두 엔진 정책의 L4 원본과 로컬 이미지 검사 기록을 대조한다. 파일 생성이나 배포는 하지 않는다."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import dual_candidate as dual
import routed_image_check as images
from l4_sweep import fingerprint


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("중복 JSON 필드가 있습니다.")
    return obj


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("일반 파일만 검사할 수 있습니다.")
    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
    if not isinstance(obj, dict):
        raise ValueError("JSON 객체가 필요합니다.")
    return obj


def differences(manifest, expected):
    """측정과 이미지에서 공유한 실행 소스, ONNX, 전처리 설정의 누락과 변경을 찾는다."""
    files = manifest["files"]
    # 이전 측정 묶음이 실제로 쓰지 않은 추가 실험 모듈만 생략할 수 있다.
    only_image = {"dual_service.py", "ort_service.py"}
    if manifest["suite"] in (dual.suite.SUITE, dual.surge.SUITE):
        only_image.add("reserve_runtime.py")
    if manifest["suite"] == dual.suite.SUITE:
        only_image.update(("branch_runtime.py", "tensor_runtime.py", "trt_branches.py", "surge_runtime.py"))
    elif manifest["suite"] not in (dual.surge.SUITE, dual.reserve.SUITE):
        raise ValueError("지원하지 않는 실험입니다.")
    runtime = {**expected["files"], **expected["models"]}
    return sorted(key for key, digest in runtime.items()
                  if (key in files or key not in only_image) and files.get(key) != digest)


def check(report, profile, policy, *, raw, bundle, receipt, image_id):
    """실험별 자동 선정을 피한다. 다른 정책의 점수는 지정한 조합의 무오답 근거가 될 수 없다."""
    result = dict(mode="local_only", status="invalid", raw_verified=False, image_receipt_matched=False,
                  startup_verified=False, submission_authorized=False)
    phase = "report"
    try:
        row = dual.assess(report, profile, policy)
        if row["status"] != "matched":
            return dict(result, status=row["status"], blocked_by=row.get("blocked_by", []))
        if report["complete"] is not True:
            return dict(result, status="incomplete")
        if row["engine_build_status"] != "fresh" or row["fresh_setup_exceeds_limit"] is not False:
            return dict(result, status="fresh_setup_unconfirmed")
        phase = "raw"
        tag = f"{profile}-{policy}"
        selected, excluded, count = dual.fleet_trials.inputs(report, raw, bundle, tag)
        if count != report["checked"] or excluded or set(selected) != {tag} or selected[tag]["blocked_by"]:
            return dict(result, status="raw_mismatch")
        trial = selected[tag]["trial"]
        manifest = _read(Path(bundle) / "manifest.json")
        state = report["state"]
        if fingerprint(manifest) != state["bundle"] or manifest["suite"] != state["suite"]:
            return dict(result, status="bundle_mismatch")
        result["raw_verified"] = True
        phase = "image"
        expected = images.expected(row["template"]["group"])
        changed = differences(manifest, expected)
        if changed:
            return dict(result, status="source_mismatch", changed=changed)
        if fingerprint(receipt) != fingerprint(images.dual_receipt(image_id, expected)):
            return dict(result, status="image_mismatch")
        result["image_receipt_matched"] = True
        phase = "policy"
        env = dual.environment(profile, policy)
        # 이미지에서 실제로 대조한 표와 재채점에 사용한 설정을 자료형까지 비교한다.
        measured = [profile, policy, trial["config"], trial["policy"]]
        if sum(fingerprint(case) == fingerprint(measured) for case in expected["cases"]) != 1:
            return dict(result, status="policy_mismatch")
        text, _, _ = dual.render(profile, policy)
        # 템플릿과 이미지 주소를 출력하지 않는다. 실행 이미지의 로컬 ID는 공개 레지스트리 주소가 아니다.
        selection = dict(suite=state["suite"], profile=profile, policy=policy, environment=env,
                         image_id=image_id, image_check_sha256=receipt["checked_sha256"],
                         plan_sha256=state["plan"], bundle_sha256=state["bundle"], report_sha256=fingerprint(report),
                         placement_id=trial["placement_id"], measured_policy_sha256=fingerprint(measured),
                         template_sha256=sha256(text.encode()).hexdigest(),
                         max_model_and_worker_s=row["max_fresh_model_and_worker_s"],
                         planned_startup_limit_s=row["planned_startup_limit_s"])
        return dict(result, status="local_match", selection=selection)
    except dual._ERRORS:
        return dict(result, invalid=[phase])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="수집한 단일 L4 보고서")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True, help="같은 로컬 CI의 routed_image_check --dual-receipt 출력")
    parser.add_argument("--image-id", required=True, help="검사 대상 로컬 이미지의 불변 ID")
    parser.add_argument("--match", type=Path, help="이미 확인한 로컬 JSON과 이번 검사 결과가 같아야 통과")
    args = parser.parse_args(argv)
    try:
        result = check(_read(args.report), args.profile, args.policy, raw=args.raw, bundle=args.bundle,
                       receipt=_read(args.receipt), image_id=args.image_id)
        if args.match is not None and result["status"] == "local_match" and fingerprint(_read(args.match)) != fingerprint(result):
            result.pop("selection")
            result["status"] = "selection_changed"
    except dual._ERRORS:
        result = dict(mode="local_only", status="invalid", invalid=["input"], submission_authorized=False)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0 if result["status"] == "local_match" else 2


if __name__ == "__main__":
    raise SystemExit(main())
