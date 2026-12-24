"""이전 배치의 추론과 다음 요청의 CPU 검출 입력 변환을 겹친다."""
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass


@dataclass
class PreparedImage:
    image: object
    detection: object


class DetectionPipeline:
    """독립된 CPU 변환기 한 개만 운용한다. 두 모델은 기존 추론 스레드가 전담한다."""
    def __init__(self, model):
        self.model = model
        self.batch_pixels = getattr(model, "batch_pixels", False)
        if self.batch_pixels:
            if __package__:
                from .batch_pixels import prepare_pixels
            else:
                from batch_pixels import prepare_pixels
            self.transform = prepare_pixels
        else:
            self.transform = deepcopy(model.det_input)
        self.running = set()
        self.on_release = None

    def _released(self, reply):
        # 취소된 HTTP와 별개로, 전처리 스레드가 실제로 끝난 시점에 보류 요청을 깨운다.
        self.running.discard(reply)
        if self.on_release is not None:
            self.on_release()

    async def lifespan(self, app):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="det-input")
        try:
            yield
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.running.clear()

    def _prepare(self, image, deadline):
        if time.monotonic() >= deadline:
            raise asyncio.TimeoutError
        if self.batch_pixels:
            return PreparedImage(image, self.transform(image))
        data = self.transform(dict(img=image, img_id=0))
        # 불완전한 입력은 대기열에 넣기 전에 분리해 다른 요청의 배치를 보호한다.
        if (not isinstance(data, dict) or data.get("inputs") is None
                or not callable(getattr(data.get("data_samples"), "set_metainfo", None))):
            raise ValueError("검출 입력과 메타데이터가 필요합니다.")
        return PreparedImage(image, data)

    async def prepare(self, image, deadline, reply):
        loop = asyncio.get_running_loop()
        task = self.pool.submit(self._prepare, image, deadline)
        try:
            return await asyncio.wrap_future(task)
        except asyncio.CancelledError:
            # 접수 슬롯이 반환돼도 중단할 수 없는 CPU 작업은 종료까지 용량에 포함한다.
            if not task.cancel() and not task.done():
                self.running.add(reply)
                task.add_done_callback(lambda _: loop.call_soon_threadsafe(self._released, reply))
            raise

    def __call__(self, inputs):
        images, prepared = [], []
        for i, item in enumerate(inputs):
            # 일괄 경로의 메타데이터는 취소된 요청을 뺀 뒤 detector_batch가 직접 만든다.
            if not self.batch_pixels:
                item.detection["data_samples"].set_metainfo(dict(img_id=i))
            images.append(item.image)
            prepared.append(item.detection)
        return self.model(images, prepared=prepared)
