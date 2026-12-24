"""동일한 서버 모델에서 동적 접수와 고정 대기 정책을 검증한다."""
import dual_evidence
import l4_surge as suite


def check_evidence(record):
    dual_evidence.check_evidence(record, suite.configurations()[record["task"]["name"]])


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
