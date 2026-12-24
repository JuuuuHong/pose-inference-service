"""서비스 파일만 분리한 뒤 실제 JPEG와 연습 정답으로 루프백 HTTP 경로를 검증한다."""
import argparse
import asyncio
import json
from pathlib import Path
import random
import sys
import tempfile
import time

import aiohttp
from aiohttp.test_utils import TestServer

import ort_context
from practice_loadtool_v1 import loadtool


BACKENDS = ("cpu", "cpu-fixed", "cpu-ranked", "cpu-levels")


async def check(root, threads, seed, count, *, separate=False, backend="cpu"):
    if backend not in BACKENDS:
        raise ValueError("이 검사는 로컬 CPU 실행만 허용합니다.")
    sys.path.insert(0, str(root))
    import ort_service
    start = time.monotonic()
    app = ort_service.build_app(dict(ORT_BACKEND=backend, BATCH_SIZE="4", ORT_THREADS=str(threads),
                                     ORT_PIPELINE=str(int(separate))))
    startup = time.monotonic() - start
    modules = ["ort_service", "server", "batch_pixels", "native_cpu", "onnx_cpu", "onnx_bench",
               "onnx_export", "onnx_compact"]
    if backend != "cpu":
        modules.append("onnx_fixed")
    if backend in ("cpu-ranked", "cpu-levels"):
        modules.append("onnx_best")
    if backend == "cpu-levels":
        modules.append("ort_fastpath")
    for name in modules:
        if Path(sys.modules[name].__file__).resolve().parent != root.resolve():
            raise ValueError(f"빌드 폴더 밖에서 모듈을 읽었습니다. {name}")
    data = ort_context.HERE / "data"
    items, tol = loadtool.load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    random.Random(seed).shuffle(items)
    records = []
    async with TestServer(app, host="127.0.0.1") as server, aiohttp.ClientSession() as client:
        async with client.get(server.make_url("/health")) as response:
            if response.status != 200:
                raise RuntimeError("서비스가 준비되지 않았습니다.")
        for i, (path, target) in enumerate(items[:count]):
            body = loadtool.with_random_comment(path.read_bytes())
            await loadtool.one(client, server.make_url("/infer"), body, f"sample-{i}", start, records, target, tol)
    passed = sum(r[2] == "ok" for r in records)
    return dict(backend=backend, seed=seed, threads=threads, startup_seconds=round(startup, 3),
                sent=len(records), correct=passed, ok=passed == count,
                responses=[dict(ms=round(ms, 2), outcome=result, http=status, error=detail)
                           for _, ms, result, status, _, detail in records])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=233)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--backend", choices=BACKENDS, default="cpu")
    args = parser.parse_args()
    if not 1 <= args.count <= 1000:
        parser.error("1~1000장 사이의 값을 선택하세요.")
    with tempfile.TemporaryDirectory(dir=ort_context.HERE / "results") as temp:
        root = Path(temp)
        ort_context.stage(root)
        result = asyncio.run(check(root, args.threads, args.seed, args.count, separate=args.separate,
                                   backend=args.backend))
        result["separate_stages"] = args.separate
        print(json.dumps(result, allow_nan=False))
        return 0 if result["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
