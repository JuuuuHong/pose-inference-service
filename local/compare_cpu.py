"""같은 표본의 로컬 추론 기록만 비교한다. 요청 하나로 초당 처리량을 추정하지 않는다."""
import argparse
import json
from pathlib import Path


def read(path, profile, seed):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    if len(rows) != 2:
        raise ValueError(f"{path} 기록이 완전하지 않습니다.")
    batch, smoke = rows
    if (batch["profile"], batch["seed"], batch["batch"]) != (profile, seed, 1):
        raise ValueError(f"{path} 비교 조건이 다릅니다.")
    if (batch["device"] != "cpu" or batch["precision"] != "fp32" or batch.get("ms_per_image")
            or batch.get("native")):
        raise ValueError(f"{path} CPU FP32 일반 속도 비교용 기록이 아닙니다.")
    http = smoke["http_smoke"]
    return dict(n=batch["n"], seconds=batch["seconds"], wrong=batch["wrong"], threads=batch.get("threads"),
                runtime=batch.get("runtime"),
                http_passed=http["counts"]["ok"] == http["planned"] == 1,
                http_ms=http["p50_ms"])


def compare(directory, seeds, profile):
    pairs = []
    for seed in seeds:
        base, trial = [read(directory / f"trial-{seed}-{name}.log", name, seed) for name in ("base", profile)]
        if base["threads"] != trial["threads"] or base["runtime"] != trial["runtime"]:
            raise ValueError(f"시드 {seed} 실행 환경 또는 CPU 스레드 수가 일치하지 않습니다.")
        if base["n"] != trial["n"] or not base["http_passed"] or base["wrong"]:
            raise ValueError(f"시드 {seed} 기준 측정을 다시 확인하세요.")
        gain = round((1 - trial["seconds"] / base["seconds"]) * 100, 2)
        passed = not trial["wrong"] and trial["http_passed"] and trial["http_ms"] <= base["http_ms"] and gain > 0
        pairs.append(dict(seed=seed, base=base, trial=trial, reduction_percent=gain, passed=passed))
    return {"profile": profile, "comparisons": pairs, "repeatable_on_samples": (
        len(set(seeds)) >= 2 and all(pair["passed"] for pair in pairs))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[31, 71])
    parser.add_argument("--profile", choices=["fold", "layout", "both", "fused", "filtered", "compact", "postprocess", "direct"], default="both")
    args = parser.parse_args()
    print(json.dumps(compare(Path(__file__).parent / "results", args.seeds, args.profile), indent=2))
