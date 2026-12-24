"""기본 동작은 네트워크 없는 계획 확인이다. 승인된 경우에만 L4 함수를 한 번 호출한다."""
import argparse
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path
from zipfile import ZipFile

import batch_capacity
import l4_worker as worker
from practice_loadtool_v1 import loadtool
from verify_data import verify


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED = 233
REFERENCE_SHA = "0aee99f60b4ede108191c7daf91c96bd4d79a1ee002d4ab1ff4268ac70c8871b"
RESOURCES = dict(gpu="L4", cpu=(2.0, 2.0), memory=(8192, 8192), max_containers=1,
                 timeout=worker.TIMEOUT, startup_timeout=120, retries=0, scaledown_window=2,
                 single_use_containers=True, block_network=True)


def sample():
    verify()
    items, tolerance = loadtool.load_answers(HERE / "data/practice_answers_v1.jsonl",
                                            HERE / "data/coco_practice_v1/images")
    random.Random(SEED).shuffle(items)
    subset = items[:worker.COUNT]
    # 정답, 로컬 경로, 파일명은 원격 함수 인자로 전달하지 않는다.
    blobs = [loadtool.with_random_comment(path.read_bytes()) for path, _ in subset]
    return blobs, [expected for _, expected in subset], tolerance


def prepare(directory):
    # 빌드 컨텍스트를 별도로 만들어 저장소와 연습 정답 파일을 제외한다.
    source = ROOT / "inference"
    base, sep, _ = (source / "Dockerfile").read_text().partition("COPY docs/assets/reference_v1.zip")
    if not sep or base.count("FROM ") != 1:
        raise ValueError("추론 이미지의 빌드 단계를 다시 확인하세요.")
    archive = ROOT / "docs/assets/reference_v1.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError("기준 코드 해시가 달라졌습니다.")
    with ZipFile(archive) as z:
        (directory / "make_answers.py").write_bytes(z.read("reference_v1/make_answers.py"))
    for src in (source / "model.py", source / "simcc.py", HERE / "l4_worker.py"):
        (directory / src.name).write_bytes(src.read_bytes())
    dockerfile = directory / "Dockerfile"
    dockerfile.write_text(base.replace(" AS runtime", "") + """
WORKDIR /root
COPY make_answers.py model.py simcc.py l4_worker.py /root/
RUN python -c 'import model, simcc, l4_worker, rtmpose3d'
""")
    return dockerfile


def application(dockerfile, built_image=None):
    # 기준 컨테이너의 Python 3.10과 호환되는 빌더를 이 프로세스에서만 선택한다.
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
    import modal
    image = (modal.Image.from_id(built_image) if built_image else
             modal.Image.from_dockerfile(dockerfile, context_dir=dockerfile.parent, ignore=[]))
    # 기존 가중치와 패키지는 재사용하고 마지막 환경 설정만 동일한 빌더로 맞춘다.
    image = image.env({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    app = modal.App("pose-l4-pilot", include_source=False)
    pilot = app.function(image=image, **RESOURCES)(worker.run)
    return app, pilot


def score(row, answers, tolerance, runtime):
    size = row["batch"]
    n = len(answers)
    times = sorted(row["model_ms"])
    if (not times or size not in worker.BATCHES or len(times) * size != n
            or len(row["decode_ms"]) != len(times)):
        raise ValueError("불완전한 배치 측정값입니다.")
    errors = 0
    for (xy, xyz), answer in zip(row["predictions"], answers, strict=True):
        status, _ = loadtool.check_answer(dict(keypoints_2d=xy, keypoints_3d=xyz), answer, tolerance)
        errors += status != "ok"
    elapsed_ms = sum(times) + sum(row["decode_ms"])
    model = dict(samples=len(times), images_per_second=round(1000 * n / sum(times), 3),
                 **{f"p{q}_ms": round(loadtool.pct(times, q), 3) for q in (50, 95, 99)})
    result = dict(device="cuda:0", runtime=runtime, precision=row["precision"], profile=row["profile"],
                  folded=row["folded"], threads=2, seed=SEED, n=n, batch=size, partial_images=0,
                  wrong=errors, accuracy=1 - errors / n, full_batch_model=model, ms_per_image={},
                  images_over_model_deadline=size * sum(t > 1000 * loadtool.TIMEOUT_SEC for t in times),
                  peak_allocated_mib=row["peak_allocated_mib"], seconds=round(elapsed_ms / 1000, 4),
                  decode_ms_per_image=round(sum(row["decode_ms"]) / n, 3),
                  images_per_second=round(n * 1000 / elapsed_ms, 3))
    result["stage3_capacity_met"] = batch_capacity.summarize(result)["stage3_capacity_met"]
    return result


def report(raw, answers, tolerance, *, gcp=False):
    # 누락된 조합이 있으면 부분 결과임을 표시하고 예측 좌표는 기록하지 않는다.
    keys = [(r["profile"], r["precision"], r["batch"]) for r in raw["rows"]]
    configs = worker.GCP_CONFIGS if gcp else worker.CONFIGS
    planned = {(p, f, b) for p, f in configs for b in worker.BATCHES}
    if len(set(keys)) != len(keys) or not set(keys) <= planned:
        raise ValueError("중복되었거나 계획에 없는 결과입니다.")
    rows = [score(r, answers, tolerance, raw["runtime"]) for r in raw["rows"]]
    return dict(runtime=raw["runtime"], seconds=raw["seconds"], events=raw["events"],
                provider="gcp" if gcp else "modal", missing=sorted(planned.difference(keys)), results=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-once", action="store_true", help="크레딧 사용 승인 후 원격 측정 한 번 실행")
    parser.add_argument("--built-image", help="같은 코드의 빌드가 이미 끝났을 때 해당 Modal 이미지 재사용")
    args = parser.parse_args(argv)
    if args.built_image and not args.run_once:
        parser.error("기존 이미지 조회는 원격 실행에만 사용할 수 있습니다.")
    blobs, answers, tolerance = sample()
    with tempfile.TemporaryDirectory() as temp:
        dockerfile = prepare(Path(temp))
        print(json.dumps(dict(files=sorted(p.name for p in Path(temp).iterdir()), images=len(blobs),
                              jpeg_bytes=sum(map(len, blobs)), settings=RESOURCES,
                              configs=worker.CONFIGS, batches=worker.BATCHES), ensure_ascii=False))
        app, pilot = application(dockerfile, args.built_image)
        if not args.run_once:
            print("계획 확인 완료. 원격 빌드와 함수 호출 없음.")
            return
        import modal
        with modal.enable_output(), app.run():
            raw = pilot.remote(blobs)
    result = report(raw, answers, tolerance)
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output, prefix="l4-", suffix=".json", delete=False) as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
    print("집계 기록", f.name)
    for row in result["results"]:
        print(row["profile"], row["precision"], row["batch"], row["accuracy"], row["images_per_second"])
    if result["missing"]:
        raise SystemExit(f"미측정 조합 {result['missing']}. 자동으로 다시 호출하지 않습니다.")


if __name__ == "__main__":
    main()
