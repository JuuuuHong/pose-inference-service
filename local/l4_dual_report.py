"""집계 전 평시·혼잡 경로 각각의 장치·전송 기록과 실제 요청을 검증한다."""
import dual_evidence
import l4_dual as suite


def check_evidence(record):
    dual_evidence.check_evidence(record, suite.configurations()[record["task"]["name"]])


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
