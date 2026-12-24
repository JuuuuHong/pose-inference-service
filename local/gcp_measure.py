"""이미 할당된 L4 안에서 한 번만 실행한다. 정답 파일은 읽지 않는다."""
import gzip
import json
import os
from pathlib import Path

import l4_worker


def write_result(path, data):
    target = Path("out", path)
    tmp = target.with_suffix(".tmp")
    with gzip.open(tmp, "wt", compresslevel=1) as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
    tmp.replace(target)


def checkpoint(runtime, row):
    key = f"{row['profile']}-{row['precision']}-{row['batch']:02d}"
    write_result(key + ".json.gz", dict(runtime=runtime, row=row))
    fps = 1000 * l4_worker.COUNT / (sum(row["model_ms"]) + sum(row["decode_ms"]))
    print(f"완료 {key} 초당 {fps:.3f}장", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    Path("out").mkdir(exist_ok=False)
    images = [p.read_bytes() for p in sorted(Path("sample").glob("*.jpg"))]
    record = l4_worker.run(images, checkpoint=checkpoint)
    record.pop("rows")
    write_result("summary.json.gz", record)
