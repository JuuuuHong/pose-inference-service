"""검출 분기의 선택 정밀도 범위와 실제 배치·그래프·연산 설정을 대조한다."""
import l4_branches as suite
import l4_tensor_report as tensor


def check_evidence(record):
    tensor.check_evidence(record, suite)


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
