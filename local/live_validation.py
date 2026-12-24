"""서비스 이미지의 실제 기동 기록, 할당량과 분리된 HTTP 검사를 로컬에서 대조한다."""
import argparse
import json
import os
from pathlib import Path
import re
import tempfile

import deployment_contract as contract
import dual_candidate
import live_bundle as bundle
import live_report as client
import live_trial as trial


def verify_host(manifest, spec, state, host):
    image = state["image"]
    expected = dict(mode="L4_container", bundle=trial.fingerprint(manifest), profile=manifest["profile"],
                    policy=manifest["policy"], device=state["device"], deadline_s=state["deadline_s"],
                    image=image, bytes=state["bytes"],
                    receipt=dict(group="trt-dual", files=len(spec["files"]), cases=len(spec["cases"]),
                                 checked_sha256=trial.fingerprint(spec)))
    trial.check(re.fullmatch("[a-f0-9]{64}", image.removeprefix("sha256:")) and image.startswith("sha256:")
                and re.fullmatch(r"NVIDIA L4, [0-9.]+", state["device"])
                and type(state["deadline_s"]) is int and 820 <= state["deadline_s"] <= 1200
                and type(state["bytes"]) is int and 0 < state["bytes"] <= trial.LIMIT
                and trial.fingerprint(state) == trial.fingerprint(host["state"]) == trial.fingerprint(expected),
                "지원하는 GPU·이미지·측정 설정과 다릅니다.")
    trial.check(set(host) == {"first", "last", "files", "state", "client_code"}
                and type(host["client_code"]) is int and host["client_code"] in (0, 2),
                "인증된 컨테이너 측정 결과가 필요합니다.")
    running = dict(running=True, oom=False, exit_code=0, cpus=trial.CPUS, memory_bytes=trial.MEMORY,
                   shm_bytes=2**30, tmpfs=sorted(trial.MOUNT.split(":")[1].split(",")), network="none",
                   user="10001:10001", readonly=True, privileged=False, all_caps_dropped=True)
    trial.check(trial.fingerprint(running) == trial.fingerprint(host["first"]) == trial.fingerprint(host["last"]),
                "컨테이너 CPU·메모리·권한 또는 시작·종료 상태가 다릅니다.")


def review(package, results):
    manifest = bundle.verify(package)
    trial.check(not results.is_symlink() and results.is_dir(), "일반 계측 디렉터리가 필요합니다.")
    spec = bundle._read(package / "image.json")
    state = client._read(results, "state.gz")
    host = client._read(results, "host.gz")
    verify_host(manifest, spec, state, host)
    files = host["files"]
    names = {"startup.gz", "summary.gz"} | {stage[0] + ".json.gz" for stage in client.live.stages()}
    trial.check(isinstance(files, dict) and set(files) in (names, {"startup.gz", "summary.gz"})
                and {p.name for p in results.glob("*.gz")} == set(files) | {"state.gz", "host.gz"},
                "HTTP 측정 원본·호스트 기록의 종류 또는 개수가 다릅니다.")
    with tempfile.TemporaryDirectory(dir=results.parent) as tmp:
        folder = Path(tmp)
        for name, digest in files.items():
            raw = results / name
            trial.check(raw.is_file() and not raw.is_symlink() and digest == bundle._digest(raw),
                        "부하 클라이언트의 원본과 회수 시점의 자료가 다릅니다.")
            # 원본과 별도로 전달받은 9개 파일만 기존 HTTP 재검사기에서 보도록 한다.
            os.link(raw, folder / name)
        summary = client._read(folder, "summary.gz")
        trial.check(summary["state"]["deadline_s"] == state["deadline_s"], "호스트와 부하 도구의 제한 시간이 다릅니다.")
        data = client.review(folder)
    measured = data["capture"]
    trial.check((host["client_code"] == 0) == (measured["schedule_ok"] and measured["probe_ok"]),
                "부하 도구 종료 코드와 시각·상태 검사 결과가 다릅니다.")
    profile, policy = state["profile"], state["policy"]
    text, images, _ = dual_candidate.render(profile, policy)
    deployment = contract.check(text, images, expected_env=dual_candidate.environment(profile, policy))
    trial.check(deployment["task_vcpu"] == trial.CPUS and deployment["task_memory_mib"] * 2**20 == trial.MEMORY,
                "태스크와 컨테이너 CPU 또는 메모리 상한이 다릅니다.")
    ready = measured["ready_s"]
    enough = ready is not None and ready <= deployment["planned_startup_limit_s"]
    return dict(mode="local_container_verification", bundle=state["bundle"], profile=profile,
                policy=policy, gpu=state["device"], image_bytes=state["bytes"], checked_files=len(files) + 2,
                environment=host["first"], deployment=deployment, startup_within_plan=enough,
                http=data, clean=enough and data["status"] == "clean", submission_authorized=False,
                notes=["L4 단일 호스트에서 시동부터 최초 정상 상태까지 측정했다. 이미지 다운로드와 VM 준비는 제외한다.",
                       "3 vCPU 상한의 서버와 독립 클라이언트가 같은 호스트의 코어 4개와 루프백을 공유한다.",
                       "실제 AWS의 네트워크·분배·교체와 공식 점수는 확인하지 않았다."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    result = review(args.package, args.results)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
    raise SystemExit(0 if result["clean"] else 1)
