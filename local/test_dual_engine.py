"""GPU 없이 두 정밀도의 분리 실행·전환·누락 방지와 실제 어댑터 계약을 검사한다."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.util import find_spec
import json
from threading import Event
import unittest
from unittest.mock import patch
import weakref

if __package__:
    from .dual_engine import Engine
else:
    from dual_engine import Engine


@dataclass(eq=False)
class Image:
    value: int


@dataclass(eq=False)
class Row:
    image: Image


class Model:
    rule = "off"

    def __init__(self, name):
        self.name = name
        self.reset_counters()

    def reset_counters(self):
        self.det = Counter()
        self.pose = Counter()
        self.checked = []

    def detect_people(self, images, mark=None):
        self.det[len(images)] += 1
        if mark:
            mark("det")
        return [Row(im) for im in images]

    def estimate_poses(self, rows, mark=None):
        self.pose[len(rows)] += 1
        if mark:
            mark("pose")
        return [(self.name, row.image.value) for row in rows]

    def execution(self, sizes):
        self.checked.append(list(sizes))
        if self.det != Counter(sizes) or self.pose != self.det:
            raise RuntimeError("장치 실행량 불일치")
        return dict(name=self.name, batches=dict(self.det))


def burst(engine, start=0):
    for i in range(10):
        engine.on_arrival(start + i / 200)


class DualTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = Model("fp32"), Model("fast")
        self.engine = Engine(self.a, self.b)

    def test_independent_models_and_rules(self):
        for invalid in (None, self.a, object()):
            with self.assertRaises(ValueError):
                Engine(self.a, invalid)
        self.a.rule = "weak"
        with self.assertRaises(ValueError):
            Engine(self.a, self.b)
        self.a.rule = "off"
        self.a.fast = self.b.fast = object()
        with self.assertRaises(ValueError):
            Engine(self.a, self.b)

    def test_transition_and_inactive_mode_are_checked(self):
        self.engine.reset_counters()
        marks = []
        for start, rate in ((0, 21), (10, 24), (20, 21)):
            for i in range(rate * 10):
                self.engine.on_arrival(start + i / rate)
            output = self.engine([Image(start)], marks.append)
            self.assertEqual(output, [("fp32", start)])
        result = self.engine.execution([1] * 3)
        self.assertEqual(set(result), {"routes", "engines", "batches"})
        self.assertEqual(result["routes"]["arrivals"], 660)
        self.assertEqual(result["routes"]["entered"], 0)
        self.assertEqual(result["batches"], dict(normal={1: 3}, busy={}))
        self.assertEqual(self.b.checked, [[]])
        self.assertEqual(marks, ["det", "pose"] * 3)
        json.dumps(result, allow_nan=False)
        self.b.det[1] += 1
        with self.assertRaisesRegex(RuntimeError, "장치 실행량"):
            self.engine.execution([1] * 3)

    def test_route_is_captured_at_detection_entry(self):
        def change(stage):
            self.assertEqual(stage, "det")
            burst(self.engine)

        first = self.engine.detect_people([Image(7), Image(9)], mark=change)
        second = self.engine.detect_people([Image(2)])
        self.engine.on_arrival(1.)
        self.assertEqual(self.engine.estimate_poses(second), [("fast", 2)])
        self.assertEqual(self.engine.estimate_poses(first), [("fp32", 7), ("fp32", 9)])
        self.engine([Image(i) for i in range(3)])
        result = self.engine.execution(iter([3, 1, 2]))
        self.assertEqual(result["batches"], dict(normal={2: 1, 3: 1}, busy={1: 1}))
        self.assertEqual(result["routes"]["modes"]["busy"], dict(batches=1, images=1, repeated=0))
        self.assertEqual((result["routes"]["entered"], result["routes"]["left"]), (1, 1))
        self.assertEqual(self.a.checked, [[2, 3]])
        self.assertEqual(self.b.checked, [[1]])
        self.engine.reset_counters()
        self.assertEqual(self.engine.execution([])["routes"]["arrivals"], 0)
        self.assertEqual(result["routes"]["arrivals"], 11)

    def test_workers_can_overlap_but_cannot_reset_mid_batch(self):
        entered, release = Event(), Event()

        def hold(name):
            self.assertEqual(name, "pose")
            entered.set()
            self.assertTrue(release.wait(3))

        first = self.engine.detect_people([Image(11)])
        with ThreadPoolExecutor(max_workers=2) as pool:
            worker = pool.submit(self.engine.estimate_poses, first, hold)
            try:
                self.assertTrue(entered.wait(2))
                burst(self.engine)
                next_batch = pool.submit(self.engine.detect_people, [Image(12)])
                second = next_batch.result(2)
                for action in (self.engine.reset_counters, lambda: self.engine.execution([1, 1])):
                    with self.assertRaises(RuntimeError):
                        action()
            finally:
                release.set()
            self.assertEqual(worker.result(2), [("fp32", 11)])
            self.assertEqual(pool.submit(self.engine.estimate_poses, second).result(2), [("fast", 12)])
        self.assertEqual(self.engine.execution([1, 1])["batches"], dict(normal={1: 1}, busy={1: 1}))

    def test_invalid_and_duplicate_tags_do_not_consume_valid_batches(self):
        first = self.engine.detect_people([Image(1), Image(2)])
        second = self.engine.detect_people([Image(3), Image(4)])
        other = Engine(Model("a"), Model("b"))
        with self.assertRaises(ValueError):
            other.estimate_poses(first)
        for tags in ([], [object()], first[:1], first[::-1], [first[0], first[0]], [first[0], second[1]]):
            with self.assertRaises(ValueError):
                self.engine.estimate_poses(tags)
        self.assertEqual(self.engine.estimate_poses(first), [("fp32", 1), ("fp32", 2)])
        with self.assertRaises(ValueError):
            self.engine.estimate_poses(first)
        self.assertEqual(self.engine.estimate_poses(second), [("fp32", 3), ("fp32", 4)])
        self.assertEqual(self.a.pose, {2: 2})
        with self.assertRaises(RuntimeError):
            self.engine.execution([2, 2])
        self.engine.reset_counters()
        self.engine.execution([])

    def test_reentrant_detection_does_not_abort_the_active_ticket(self):
        def again(stage):
            with self.assertRaisesRegex(RuntimeError, "동시 호출"):
                self.engine.detect_people([Image(0)])

        pending = self.engine.detect_people([Image(7)], again)
        with self.assertRaises(RuntimeError):
            self.engine.reset_counters()
        self.assertEqual(self.engine.estimate_poses(pending), [("fp32", 7)])
        with self.assertRaises(RuntimeError):
            self.engine.execution([1])
        self.engine.reset_counters()
        self.engine.execution([])

    def test_expired_or_consumed_batches_release_images(self):
        image = Image(1)
        ref = weakref.ref(image)
        pending = self.engine.detect_people([image])
        with self.assertRaises(RuntimeError):
            self.engine.execution([1])
        del pending, image
        self.assertIsNone(ref())
        with self.assertRaises(RuntimeError):
            self.engine.execution([])
        self.engine.reset_counters()
        image = Image(2)
        ref = weakref.ref(image)
        tags = self.engine.detect_people([image])
        self.engine.estimate_poses(tags)
        del image
        self.assertIsNone(ref())
        self.engine.execution([1])

    def test_detection_or_pose_error_invalidates_execution_until_reset(self):
        for fn in ("detect_people", "estimate_poses"):
            with patch.object(self.a, fn, side_effect=ArithmeticError):
                with self.assertRaises(ArithmeticError):
                    self.engine([Image(3)])
            # 실패한 검출의 경로 선택은 해제되어 다음 요청을 처리할 수 있어야 한다.
            self.assertEqual(self.engine([Image(4)]), [("fp32", 4)])
            with self.assertRaises(RuntimeError):
                self.engine.execution([1])
            self.engine.reset_counters()
            self.engine.execution([])

    def test_order_count_and_size_validation(self):
        images = [Image(0), Image(1)]
        for rows in ([], [Row(images[0])], [Row(images[1]), Row(images[0])]):
            with patch.object(self.a, "detect_people", return_value=rows), self.assertRaises(ValueError):
                self.engine.detect_people(images)
            self.engine.reset_counters()
        # 예열처럼 같은 사진을 두 번 넣어도 두 검출 결과를 각각 반환해야 한다.
        with patch.object(self.a, "detect_people", return_value=[Row(images[0])] * 2), self.assertRaises(ValueError):
            self.engine.detect_people([images[0]] * 2)
        self.engine.reset_counters()
        with patch.object(self.a, "estimate_poses", return_value=[]), self.assertRaises(ValueError):
            self.engine(images)
        with self.assertRaises(RuntimeError):
            self.engine.execution([2])
        self.engine.reset_counters()
        for batch in ([], [Image(1)] * 33):
            with self.assertRaises(ValueError):
                self.engine(batch)
        self.engine.reset_counters()
        self.engine(images)
        for sizes in ([True], [0], [2.0], [33]):
            with self.assertRaises(ValueError):
                self.engine.execution(sizes)
        for sizes in ([], [1, 1], [2, 2]):
            with self.assertRaises(RuntimeError):
                self.engine.execution(sizes)

    @unittest.skipUnless(find_spec("numpy"), "실제 정밀도 어댑터에는 NumPy가 필요합니다.")
    def test_actual_precision_fallback_with_synthetic_backend(self):
        if __package__:
            from .test_trt_precision import Double, photos, prediction
            from .trt_precision import PrecisionFallback
        else:
            from test_trt_precision import Double, photos, prediction
            from trt_precision import PrecisionFallback

        def adapter():
            fast = Double()
            fast.confidence = False
            return PrecisionFallback(fast, rule="off")

        model = Engine(adapter(), adapter())
        model.reset_counters()
        tagged = model.detect_people(photos(1, 2, 3))
        burst(model)
        self.assertEqual(model(photos(4)), [prediction(4)])
        self.assertEqual(model.estimate_poses(tagged), list(map(prediction, [1, 2, 3])))
        evidence = model.execution([1, 3])
        for mode, n in (("normal", 3), ("busy", 1)):
            stats = evidence["engines"][mode]["fallback"]
            self.assertEqual(stats["calls"]["completed"], n)
            self.assertEqual(stats["calls"]["repeated"], 0)
        model.reset_counters()
        model(photos(5))
        self.assertIsNone(model.execution([1])["engines"]["busy"]["fallback"]["retry_fraction"])


if __name__ == "__main__":
    unittest.main()
