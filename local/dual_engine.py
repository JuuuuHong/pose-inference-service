"""검출 시작 시 결정한 실행 경로를 같은 배치의 관절 추론까지 유지한다."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from weakref import WeakKeyDictionary

if __package__:
    from . import request_rate
else:
    import request_rate


class _Batch:
    """원본 검출 결과는 호출자가 들고 있는 배치에만 남긴다."""
    __slots__ = ("rows", "__weakref__")

    def __init__(self, rows):
        self.rows = rows


@dataclass(eq=False, frozen=True, slots=True)
class _Tag:
    batch: _Batch
    index: int


class Engine:
    """검출 작업자와 관절 작업자가 서로 다른 배치를 동시에 처리할 수 있다."""

    def __init__(self, normal, busy):
        self._engines = dict(normal=normal, busy=busy)
        for engine in self._engines.values():
            if (getattr(engine, "rule", None) != "off" or any(not callable(getattr(engine, name, None))
                    for name in ("detect_people", "estimate_poses", "execution", "reset_counters"))):
                raise ValueError("재검사를 끈 독립된 두 추론 엔진이 필요합니다.")
        first, second = (getattr(e, "fast", e) for e in (normal, busy))
        if (normal is busy or first is second
                or getattr(first, "model", first) is getattr(second, "model", second)):
            raise ValueError("두 경로에서 같은 모델이나 전송 버퍼를 공유할 수 없습니다.")
        self.routes = request_rate.Routes("normal", "busy")
        self._lock = Lock()
        self._active = set()
        # 기한 만료로 호출자가 검출 결과를 버리더라도 원본이나 배치별 기록을 붙잡지 않는다.
        self._pending = WeakKeyDictionary()
        self._clear()

    def _clear(self):
        self._detected = {mode: Counter() for mode in self._engines}
        self._completed = {mode: Counter() for mode in self._engines}
        self._failures = 0

    def on_arrival(self, now):
        self.routes.arrival(now)

    def measurement_warmup(self, images, separate):
        """같은 작업자에서 서비스와 동일하게 양쪽 경로를 준비한다. 입력은 측정용 일반 사진이다."""
        def first():
            if separate:
                return [self.detect_people(images[:n]) for n in range(1, len(images) + 1)]
            for n in range(1, len(images) + 1):
                if len(self(images[:n])) != n:
                    raise RuntimeError("평시 또는 혼잡 시 예열 결과 수가 다릅니다.")

        def second(detections):
            for n, rows in enumerate(detections, 1):
                if len(self.estimate_poses(rows)) != n:
                    raise RuntimeError("예열 관절 좌표 수가 다릅니다.")

        return worker_warmup(self, len(images), separate, dict(warmup=first, pose_warmup=second))

    @contextmanager
    def _stage(self, name):
        # 추론 중에는 잠금을 놓아 새 도착 및 반대 단계의 진행을 막지 않는다.
        with self._lock:
            if name in self._active:
                self._failures += 1
                raise RuntimeError("같은 추론 단계의 동시 호출을 허용하지 않습니다.")
            self._active.add(name)
        try:
            yield
        except BaseException:
            with self._lock:
                self._failures += 1
            raise
        finally:
            with self._lock:
                self._active.remove(name)

    def detect_people(self, images, mark=None, *, backlog=None):
        with self._stage("det"):
            images = tuple(images)
            n = len(images)
            mode = self.routes.choose(n) if backlog is None else self.routes.choose(n, backlog=backlog)
            try:
                rows = tuple(self._engines[mode].detect_people(images, mark))
                identities = tuple(map(id, rows))
                if (len(rows) != n or len(set(identities)) != n
                        or any(image is None or getattr(row, "image", None) is not image
                               for row, image in zip(rows, images, strict=True))):
                    raise ValueError("원본 사진의 순서나 검출 개수가 다릅니다.")
                batch = _Batch(rows)
                tags = [_Tag(batch, i) for i in range(n)]
                with self._lock:
                    self.routes.complete(n, 0)
                    self._pending[batch] = (mode, identities)
                    self._detected[mode][n] += 1
                return tags
            except BaseException:
                self.routes.abort()
                raise

    def estimate_poses(self, detections, mark=None):
        with self._stage("pose"):
            tags = tuple(detections)
            if not tags or not isinstance(tags[0], _Tag):
                raise ValueError("검출 결과를 포함한 배치가 필요합니다.")
            batch = tags[0].batch
            n = len(tags)
            with self._lock:
                if not isinstance(batch, _Batch) or batch not in self._pending:
                    raise ValueError("다른 엔진의 검출 결과이거나 이미 처리한 배치입니다.")
                mode, identities = self._pending[batch]
                if (n != len(identities) or tuple(map(id, batch.rows)) != identities
                        or any(not isinstance(tag, _Tag) or tag.batch is not batch or tag.index != i
                               for i, tag in enumerate(tags))):
                    raise ValueError("검출 배치의 원소가 바뀌었거나 순서·개수가 다릅니다.")
                del self._pending[batch]
                rows, batch.rows = batch.rows, ()
            # 좌표 자체에는 식별자가 없으므로 입력 순서를 보존한 뒤 응답 개수를 대조한다.
            output = self._engines[mode].estimate_poses(rows, mark)
            if not isinstance(output, (tuple, list)) or len(output) != n:
                raise ValueError("검출 개수와 관절 추론 응답 수가 다릅니다.")
            with self._lock:
                self._completed[mode][n] += 1
            return output

    def __call__(self, images, mark=None):
        return self.estimate_poses(self.detect_people(images, mark), mark)

    def broken(self):
        """한쪽 경로라도 실행 오류로 다시 쓸 수 없으면 참이다. 서버는 이때 프로세스를 끝낸다."""
        checks = (getattr(engine, "broken", None) for engine in self._engines.values())
        return any(callable(check) and check() for check in checks)

    def _require_idle(self):
        if self._active or self._pending:
            raise RuntimeError("진행 중인 검출·관절 배치가 있습니다.")

    def reset_counters(self):
        with self._lock:
            self._require_idle()
            for engine in self._engines.values():
                engine.reset_counters()
            self.routes.reset()
            self._clear()

    def _check_routes(self, routes, sizes):
        request_rate.verify(routes, "normal", "busy", arrivals=routes["arrivals"], sizes=sizes, repeated=0)

    def execution(self, sizes):
        sizes = tuple(sizes)
        if any(type(n) is not int or not 1 <= n <= 32 for n in sizes):
            raise ValueError("실행한 배치 크기는 1~32 사이 정수여야 합니다.")
        with self._lock:
            self._require_idle()
            if (self._failures or self._detected != self._completed
                    or sum(self._completed.values(), Counter()) != Counter(sizes)):
                raise RuntimeError("실패했거나 누락된 추론 또는 배치 크기 불일치가 있습니다.")
            routes = self.routes.report()
            self._check_routes(routes, sizes)
            batches, engines = {}, {}
            for mode, engine in self._engines.items():
                counts = self._completed[mode]
                group = sorted(counts.elements())
                stats = routes["modes"][mode]
                if stats != dict(batches=len(group), images=sum(group), repeated=0):
                    raise RuntimeError("선택한 경로와 실제 처리한 배치가 다릅니다.")
                batches[mode] = dict(counts)
                # 빈 목록도 전달해 사용하지 않은 엔진의 실행 또는 전송 흔적을 검출한다.
                engines[mode] = engine.execution(group)
            return dict(routes=routes, batches=batches, engines=engines)


def worker_warmup(model, size, separate, workers):
    """실제 작업자에서 두 경로를 차례로 예열하고 요청을 받기 전에 도착량과 실행 수를 비운다."""
    sizes = tuple(range(1, size + 1))

    def finish():
        evidence = model.execution(sizes * 2)
        expected = {mode: dict.fromkeys(sizes, 1) for mode in request_rate.MODES}
        if (evidence["batches"] != expected or evidence["routes"]["arrivals"] != getattr(model, "trigger_count", request_rate.ENTER_COUNT)
                or evidence["routes"]["final"] != "busy"):
            raise RuntimeError("두 엔진의 부분 배치 예열 기록이 다릅니다.")
        model.reset_counters()
        clean = model.execution(())["routes"]
        if clean["arrivals"] or clean["entered"] or clean["left"] or clean["final"] != "normal":
            raise RuntimeError("예열한 엔진의 도착량이 초기화되지 않았습니다.")

    def warmup():
        model.reset_counters()
        normal = workers["warmup"]()
        # 리스너가 열리기 전, 전수 검사의 혼잡 경로와 같은 방식으로 한 번만 전환한다.
        for _ in range(getattr(model, "trigger_count", request_rate.ENTER_COUNT)):
            model.on_arrival(0.)
        busy = workers["warmup"]()
        if separate:
            return normal, busy
        finish()

    def pose_warmup(batches):
        # 검출 시 정한 경로가 관절 작업자까지 유지되어야 각 엔진의 기록이 일치한다.
        for batch in batches:
            workers["pose_warmup"](batch)
        finish()

    options = dict(warmup=warmup)
    if separate:
        options.update(detect=model.detect_people, pose_warmup=pose_warmup)
    return options
