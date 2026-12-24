"""검증한 한 후보를 동일 워커에서 직접 확인한 뒤 전체 37분의 고정 몫을 보낸다."""
import argparse
import asyncio
import base64
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
from types import SimpleNamespace

import l4_finish
import l4_flow
import l4_focus as focus
import l4_kernels
import l4_mixed
import l4_peaks
import l4_refine
import l4_routed
import l4_dual
import l4_tensor
import l4_branches
import l4_surge
import l4_reserve
import l4_sweep as sweep
import request_rate
import sustained_http as sustained


HERE = Path(__file__).resolve().parent
SUITE = "endurance"
SERIES = {s.SUITE: s for s in (focus, l4_refine, l4_finish, l4_mixed, l4_kernels, l4_peaks, l4_flow,
                                l4_routed, l4_dual, l4_tensor, l4_branches, l4_surge, l4_reserve)}
INTERVAL = 10
WORKER = 0
MAX_SECONDS = 2760
ARRIVAL = struct.Struct("<dbb")


def selection(source, policy):
    """계획에 실제로 포함된 전환 정책과 1,000장 직접 실행 한 쌍으로 제한한다."""
    if source not in SERIES:
        raise ValueError("연속 실행을 지원하지 않는 실험입니다.")
    suite = SERIES[source]
    transition = suite.tasks().get("transition-" + policy)
    if transition is None or transition["kind"] != "transition":
        raise ValueError("이전에 정의한 전환 정책을 지정하세요.")
    task = next(v for _, v in suite.tests(transition["name"]) if v["kind"] == "validation")
    config = suite.configurations()[transition["name"]]
    settings = dict(transition["policy"])
    # 일부 초기 ONNX 정책은 기본값 두 개를 생략하고 실행 공급자를 별도 키에 기록한다.
    if "backend" in settings and settings.pop("backend") != config.get("backend"):
        raise ValueError("정밀도 설정과 HTTP 정책의 모델이 다릅니다.")
    settings.setdefault("two_stage", False)
    settings.setdefault("admission_ms", 0)
    keys = {"batch", "queue", "prefetch", "two_stage", "overload_wait_ms", "admission_ms"}
    if suite is l4_reserve:
        keys.update(("strategy", "spare", "busy_wait_ms"))
        strategy = settings.get("strategy")
        limits = suite.runtime.STRATEGIES
        if (type(strategy) is not str or strategy not in limits
                or type(settings.get("spare")) is not type(limits[strategy]) or settings.get("spare") != limits[strategy]
                or settings.get("busy_wait_ms") != 8 or settings["batch"] != 4):
            raise ValueError("예비 경로의 혼잡 기준과 포화 대기 설정을 확인하세요.")
    if "busy_wait_ms" in settings:
        keys.add("busy_wait_ms")
        if (suite not in (l4_surge, l4_reserve) or type(settings["busy_wait_ms"]) is not int
                or settings["busy_wait_ms"] not in (0, 8) or settings["two_stage"] is not True
                or settings["prefetch"] is not False or settings["queue"] != 2
                or settings["overload_wait_ms"] != 0 or settings["admission_ms"] != 0):
            raise ValueError("가변 접수는 두 단계·초기 두 배치·평시 추가 대기 0인 전용 정책이 필요합니다.")
    if (set(settings) != keys
            or task["n"] != 1000 or task["batch"] != settings["batch"]):
        raise ValueError("이 정책으로는 직접 실행과 연속 측정 조건을 맞출 수 없습니다.")
    return suite, task, config, settings


def identity(manifest, source, policy, mock):
    if (manifest.get("suite") != SUITE or manifest["count"] != 1000
            or manifest["seed"] != sustained.SEED or manifest["onnx"] is not True):
        raise ValueError("1,000장 원본과 검증 대상 모델을 포함한 연속 실험 묶음이 필요합니다.")
    _, task, config, settings = selection(source, policy)
    stages = sustained.QUICK if mock else sustained.FULL
    plan = dict(schedule=sustained.describe(WORKER, stages), interval=INTERVAL, task=task, config=config)
    if source in ("branches", "surge", "reserve"):
        # 이전 실험은 기존 계획 식별자를 유지한다. 새 실험은 세부 접수 설정까지 계획에 묶는다.
        if "files" in manifest and f"l4_{source}.py" not in manifest["files"]:
            raise ValueError("이 묶음에는 선택한 연속 측정 실험이 없습니다.")
        plan["policy"] = settings
    return dict(mode="rehearsal" if mock else "L4", suite=SUITE, source=source, candidate=policy,
                policy=settings, worker_index=WORKER, seed=manifest["seed"], interval=INTERVAL,
                bundle=sweep.fingerprint(manifest), plan=sweep.fingerprint(plan))


class Arrivals:
    """실제 서버 도착 시각과 콜백이 반환한 한도만 원본에 남긴다. 예열 신호는 포함하지 않는다."""
    def __init__(self, model, policy, mock):
        self.raw = bytearray()
        self.wait = policy.get("busy_wait_ms")
        self.routes = request_rate.Routes("normal", "busy") if mock else None
        if not mock:
            model.set_admission(self.wait)
            self.observe = model.on_arrival

    def __call__(self, now):
        if self.routes is None:
            setting = self.observe(now)
        else:
            # 모의 모델에는 수요 감시기가 없다. 실제 서버로 보내는 모의 요청도 같은 기준으로 나눈다.
            mode = self.routes.arrival(now)
            setting = None if self.wait is None else ((1, self.wait) if mode == "busy" else (2, 0))
        queue, wait = (-1, -1) if setting is None else setting
        self.raw.extend(ARRIVAL.pack(now, queue, wait))
        return setting

    def encode(self, state):
        # 소수점 반올림으로 0.2초 경계를 바꾸지 않도록 콜백의 실수 비트열을 그대로 보존한다.
        return dict(events=base64.b64encode(self.raw).decode("ascii"),
                    sha256=hashlib.sha256(sweep.fingerprint(state).encode() + self.raw).hexdigest())


class _RehearsalBranch(sweep.Rehearsal):
    """예열과 배치 경로 선택은 실제 두 엔진 코드를 거치고 검출·좌표만 모의로 반환한다."""
    rule = "off"

    def __init__(self):
        self.reset_counters()

    def detect_people(self, images, mark=None):
        self.detected[len(images)] += 1
        return [SimpleNamespace(image=image) for image in images]

    def estimate_poses(self, rows, mark=None):
        self.posed[len(rows)] += 1
        return super().estimate_poses(rows)

    def reset_counters(self):
        self.detected, self.posed = Counter(), Counter()

    def execution(self, sizes):
        if self.detected != Counter(sizes) or self.detected != self.posed:
            raise ValueError("모의 경로의 실제 검출·관절 배치 수가 다릅니다.")
        # 모의 엔진에서는 실제 GPU 실행 근거를 생성하지 않는다.
        return {}


def trace_digest(state, data):
    """도착과 선택 원본을 묶음·워커·정책에 연결한다. 시간은 별도로 반올림하지 않는다."""
    return sweep.fingerprint(dict(state=state, arrivals=data["arrivals"], decisions=data["decisions"]))


def measure(folder, state, blobs, deadline):
    from l4_continuous import run
    suite, task, config, settings = selection(state["source"], state["candidate"])
    name, group = task["name"], config["group"]
    mock = state["mode"] == "rehearsal"
    if state["mode"] not in ("rehearsal", "L4") or sweep.fingerprint(settings) != sweep.fingerprint(state["policy"]):
        raise ValueError("실행 모드 또는 요청 접수 정책이 선택한 실험과 다릅니다.")
    stages = sustained.QUICK if mock else sustained.FULL
    if len(blobs) != 1000 or folder.exists() or folder.is_symlink():
        raise ValueError("사진 1,000장과 새 출력 경로가 필요합니다.")
    folder.mkdir(parents=True, mode=0o700)
    sweep.save(folder / "state.gz", state)
    start = time.monotonic()
    if not mock:
        if group in getattr(suite, "TF32_GROUPS", ()):
            os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        else:
            os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    runtime, cuda = sweep.device(mock)
    models, decode = suite.model_setup(group, blobs, mock, runtime)
    model, graphs, placement = models[name]
    startup = time.monotonic() - start
    print("연속 측정 모델 준비", name, round(startup, 3), flush=True)
    try:
        data, before = suite.measure(model, config, graphs, decode, blobs, task, cuda, deadline)
        shared = dict(state=state, config=config, runtime=runtime, placement=placement, startup_s=startup)
        direct = dict(shared, task=task, data=data, observed=before)
        if suite is l4_reserve and not mock:
            direct["reserve_trace_sha256"] = trace_digest(state, data)
        sweep.save(folder / "initial.gz", direct)
        del direct, data, before
        print("직접 측정 완료", task["n"], flush=True)
        seconds = sum(s[1] for s in stages)
        if deadline - time.monotonic() < seconds + (1 if mock else 15):
            raise TimeoutError("연속 측정을 끝낼 시간이 부족합니다.")
        arrivals = None
        if suite is l4_surge:
            # 전수 검사는 평시 설정을 사용한다. 이후 HTTP 작업자를 예열하기 전에만 정책을 바꾼다.
            arrivals = Arrivals(model, settings, mock)
            settings.pop("busy_wait_ms", None)
        elif suite is l4_reserve:
            # 30초 난수 전환에서 선택한 정책만 가져온다. 시간표와 사진 순서는 37분 고정 몫이다.
            if mock:
                model = suite.runtime.Engine(_RehearsalBranch(), _RehearsalBranch())
            model.configure(settings.pop("strategy"), settings.pop("busy_wait_ms"), trace=True)
            settings.pop("spare")
            arrivals = model.on_arrival
        sample = [decode(b) for b in blobs[:settings["batch"]]]
        initial, warm = {}, []

        def first():
            for n in range(1, len(sample) + 1):
                if settings["two_stage"]:
                    warm.append(model.detect_people(sample[:n]))
                else:
                    model(sample[:n])

        def second(_):
            for batch in warm:
                model.estimate_poses(batch)
            warm.clear()

        prepare = getattr(model, "measurement_warmup", None)
        if callable(prepare) and (not mock or suite is l4_reserve):
            workers = prepare(sample, settings["two_stage"])
            first, second = workers["warmup"], workers.get("pose_warmup")

        def reset():
            if not mock:
                cuda.synchronize()
                cuda.reset_peak_memory_stats()
                initial.update(focus.start_counts(model, config, graphs))
            print("HTTP 워커 예열 완료", seconds, flush=True)

        summary = asyncio.run(run(
            model, decode, blobs, folder=folder, state=state, deadline=deadline,
            worker_index=WORKER, stages=stages, interval=INTERVAL,
            warmup=first, pose_warmup=second if settings["two_stage"] else None, on_ready=reset,
            on_arrival=arrivals, **settings))
        # 실제 HTTP 집계가 끝났어도 실행 수 대조에 실패할 수 있다. 진단 파일은 채점에 쓰지 않는다.
        if not mock:
            sweep.save(folder / "http-only.gz", dict(shared, data=summary))
        observed = {}
        sizes = [int(k) for k, count in summary["batches"].items() for _ in range(count)]
        if not mock:
            cuda.synchronize()
            observed = focus.end_counts(model, config, graphs, initial, sizes)
            observed["peak_allocated_mib"] = round(cuda.max_memory_allocated() / 2**20, 1)
            if config.get("workers", 1) > 1:
                observed["stream"] = model.stream_info()
        raw = summary
        if suite is l4_reserve:
            # 서버 원본에만 요청별 시각과 배치 결정을 보존한다. 반환값과 로그는 집계만 남긴다.
            raw = dict(summary, arrivals=model.routes.times, decisions=model.routes.choices)
            shared["reserve_trace_sha256"] = trace_digest(state, raw)
            if mock:
                execution = model.execution(sizes)
                shared["reserve_mock"] = {k: v for k, v in execution.items() if k != "engines"}
        elif arrivals is not None:
            shared["arrival_trace"] = arrivals.encode(state)
        sweep.save(folder / "summary.gz", dict(shared, data=raw, observed=observed))
        return summary
    finally:
        if callable(close := getattr(model, "close", None)):
            close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=SERIES, required=True)
    p.add_argument("--policy", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearse", action="store_true")
    mode.add_argument("--run", action="store_true")
    p.add_argument("--seconds", type=int)
    args = p.parse_args()
    if args.run and not 2240 <= (args.seconds or 0) <= MAX_SECONDS:
        p.error(f"실제 측정은 --seconds 2240~{MAX_SECONDS}을 지정하세요.")
    if args.rehearse and args.seconds is not None:
        p.error("리허설은 시간을 지정하지 않습니다.")
    deadline = time.monotonic() + (60 if args.rehearse else args.seconds)
    import verify_bundle
    manifest = verify_bundle.verify(HERE)
    state = identity(manifest, args.source, args.policy, args.rehearse)
    blobs = [(HERE / "sample" / f"{i:04d}.jpg").read_bytes() for i in range(manifest["count"])]
    result = measure(HERE / "out" / state["mode"], state, blobs, deadline)
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if result["schedule_ok"] and not result["expired"] else 2


if __name__ == "__main__":
    sys.exit(main())
