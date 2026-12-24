"""커널 탐색 조건·배치 프로필·부분 배치 예열을 실제 실행 기록과 대조한다."""
import l4_tactics as suite
import l4_tensor_report as tensor


def check_evidence(record):
    tensor.check_evidence(record, suite)
    # 두 엔진은 같은 프로필을 사용하고, 1장부터 최댓값까지 전부 예열·캡처해야 한다.
    for stage, info in record["observed"]["placement"]["fast"].items():
        if "warmup" not in info or "cache_key" not in info:
            raise ValueError(f"{stage} 엔진의 예열 결과 또는 빌드 식별자가 누락되었습니다.")
    if "key" in record:
        expected = suite.tasks().get(record["key"])
        if expected is None or suite.sweep.fingerprint(expected) != suite.sweep.fingerprint(record["task"]):
            raise ValueError("측정 항목의 실제 부하·대기 설정이 사전 계획과 일치하지 않습니다.")


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
