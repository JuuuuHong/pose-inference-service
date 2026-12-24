"""빌더 옵션과 실제 입출력·배치·선택 정밀도 내역을 함께 확인한다."""
from collections import Counter
import l4_kernels as suite
import l4_refine_report as refine
import trt_accuracy


def check_builder(config, runtime, fast):
    allow_tf32 = any(config.get(key + "_precision") == "tf32" for key in ("det", "pose"))
    required = dict(torch="2.5.1+cu124", cuda="12.4", onnxruntime="1.20.2", tensorrt="10.4.0",
                    tf32_override=None if allow_tf32 else "0", architecture="x86_64", device="NVIDIA L4")
    if any(k not in runtime or runtime[k] != v for k, v in required.items()) or set(fast) != {"det", "pose"}:
        raise ValueError("커널 탐색에 사용한 GPU·라이브러리 환경을 확인하세요.")
    for stage, info in fast.items():
        scope = config[stage + "_scope"]
        options = info["options"]
        size = config["maximum"]
        optimum, level = config["optimum"], config["optimization_level"]
        engine = info["runtime"]
        profile = [[n, *trt_accuracy.base.INPUT[stage]] for n in (1, optimum, size)]
        numbers = [options[k] for k in ("optimization_level", "workspace_mib", "optimum", "maximum")]
        numbers.append(info["inspected_batch"])
        if (any(type(v) is not int for v in numbers) or options["optimization_level"] != level
                or options["workspace_mib"] != 1024 or options["optimum"] != optimum
                or options["maximum"] != size or info["inspected_batch"] != optimum
                or info["profile"] != profile or any(type(x) is not int for row in info["profile"] for x in row)
                or info["engine_reused"] is not False
                or any(k not in engine or engine[k] != runtime[k]
                       for k in ("torch", "cuda", "tensorrt", "tf32_override", "architecture"))
                or engine["gpu"] != runtime["device"] or engine["onnx"] != "1.17.0"):
            raise ValueError("TensorRT 탐색 설정이나 실제 실행 프로파일이 다릅니다.")
        if scope is not None:
            policy = info["selective"]
            checker = trt_accuracy
            if scope in ("reghead", "clshead"):
                import trt_branches as checker
                actual = tuple(tuple(row) for row in policy["receipt"]["targets"])
                if stage != "det" or actual != checker.expected_targets(scope):
                    raise ValueError("검출 분기별 FP32 연산과 측정 기록이 다릅니다.")
            if (scope not in checker.SCOPES.get(stage, ())
                    or policy["policy_sha256"] != checker.policy_sha256(scope)
                    or type(policy["receipt"]["optimization_level"]) is not int
                    or policy["receipt"]["optimization_level"] != level):
                raise ValueError("선택 정밀도 검사에서 기록한 빌더 조건이 다릅니다.")
        elif "selective" in info:
            raise ValueError("단일 정밀도 후보에 선택 정밀도 결과가 포함됐습니다.")


def check_batches(data, maximum):
    trace = data["request_batches"]
    if len(trace) != len(data["records"]) or len(trace) != data["planned"]:
        raise ValueError("요청별 배치 집계의 길이가 다릅니다.")
    actual = Counter()
    for n, row in zip(trace, data["records"], strict=True):
        if type(n) is not int or not 0 <= n <= maximum or (row[1] == 200 and n == 0):
            raise ValueError("응답과 배치 크기 기록이 다릅니다.")
        if n:
            actual[n] += 1
    expected = refine.counts(data["batches"], maximum)
    served = {n: n * v for n, v in expected.items()}
    if any(count > served.get(n, 0) for n, count in actual.items()):
        raise ValueError("엔진이 처리한 장수보다 해당 크기에 속하는 응답이 많습니다.")
    if all(row[1] in (200, 503) for row in data["records"]) and actual != served:
        raise ValueError("거절한 요청 외에 대응하지 않는 배치 실행이 있습니다.")


def check_evidence(record):
    config, name = record["config"], record["task"]["name"]
    if config != suite.configurations()[name]:
        raise ValueError("측정 후보의 커널 탐색 설정이 다릅니다.")
    check_builder(config, record["runtime"], record["observed"]["placement"]["fast"])
    if "policy" in record["task"] and record["task"].get("stage") != "duration":
        check_batches(record["data"], config["maximum"])
    refine.check_evidence(record)


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
