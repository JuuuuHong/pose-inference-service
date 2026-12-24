"""GPU·가중치 없이 재검사 순서와 캠페인별 실행 증거를 검증한다."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from importlib.util import find_spec
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

if __package__:
    from . import peak_runtime as runtime
else:
    import peak_runtime as runtime

if find_spec("numpy"):
    import numpy as np


class _Graph:
    def __init__(self, sizes):
        self.allowed_batches = sizes
        self.captured_batches = self.failed_batches = ()
        self.replays = dict.fromkeys(sizes, 0)


class _Model:
    def __init__(self, device, precision, profile, *, batch_pixels, graph_batches, pose_graph_batches,
                 preconvert_half):
        self.direct = profile == "direct" and device == "cuda:0"
        self.batch_pixels = batch_pixels
        self.half = precision == "fp16"
        self.folded = 2
        self.half_stats = {"saved_bytes": 64} if preconvert_half else None
        self.det_graph = _Graph(graph_batches)
        self.pose_graph = _Graph(pose_graph_batches)
        self.calls = []
        self.signals = None
        self.refs = []

    def warmup(self, sizes):
        if self.half != hasattr(self.pose_graph, "collect"):
            raise AssertionError("통계는 FP16 예열 전에만 설치해야 합니다.")
        for graph in (self.det_graph, self.pose_graph):
            graph.captured_batches = sizes
            for k in sizes:
                graph.replays[k] += 1

    @contextmanager
    def collect(self):
        self.signals = {}
        try:
            yield self.signals
        finally:
            self.signals = None

    def detect(self, images, mark, *, prepared, return_scores):
        ids = [int(im[0, 0, 0]) for im in images]
        self.calls.append(("det", ids, prepared is not None, return_scores))
        self.det_graph.replays[len(images)] += 1
        if mark:
            mark("det_forward")
        boxes = [(i, self.half) for i in ids]
        if not return_scores:
            return boxes
        scores = np.tile([.9, .1], (len(ids), 1))
        self.refs.append(weakref.ref(scores))
        return boxes, scores

    def estimate_poses(self, images, boxes, mark, *, return_scores):
        ids = [int(im[0, 0, 0]) for im in images]
        self.calls.append(("pose", ids, return_scores))
        self.pose_graph.replays[len(images)] += 1
        if mark:
            mark("pose_forward")
        output = [np.asarray([i, det, self.half]) for i, det in boxes]
        self.refs.extend(map(weakref.ref, output))
        if not return_scores:
            return output
        self.signals.update({s: np.zeros(len(images)) for s in runtime.peak_policy.SIGNALS})
        self.signals["near_xy"][:] = [2 * (i % 2) for i in ids]
        scores = np.full((len(images), 133), .9)
        self.refs.extend(map(weakref.ref, (*self.signals.values(), scores)))
        return output, scores


def _prepare():
    def install(model):
        model.pose_graph.collect = model.collect

    graph = SimpleNamespace(install=install)
    with ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, {"model": SimpleNamespace(Model=_Model), "peak_graph": graph}))
        if __package__:
            stack.enter_context(patch.object(sys.modules[__package__], "peak_graph", graph, create=True))
        return runtime.prepare()


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.fast, self.reference, self.placement = _prepare()
        self.execution = dict(rule="balanced", images=9, completed=9, selected=3, recomputed=3, failures=0,
                              batches={"1": 1, "4": 2}, graph_replays={
                                  p + "-" + s: {"1": 1, "2": 0, "3": 0, "4": 2} if p == "fp16" else {"1": 3}
                                  for p in ("fp16", "fp32") for s in ("det", "pose")})

    def test_preparation_and_json(self):
        self.assertIs(runtime.Engine.batch_pixels, True)
        for model, sizes in ((self.fast, (1, 2, 3, 4)), (self.reference, (1,))):
            for graph in (model.det_graph, model.pose_graph):
                self.assertEqual(graph.captured_batches, sizes)
                with self.assertRaises(RuntimeError):
                    graph.forward(None)
        packet = json.loads(json.dumps([self.placement, self.execution]))
        runtime.check_evidence(*packet, [4, 1, 4], "balanced")

    def test_warmup_incomplete(self):
        with patch.object(_Model, "warmup", lambda *args: None), self.assertRaises(RuntimeError):
            _prepare()

    def test_tampered_evidence(self):
        cases = [
            ("fp16", "half", False), ("fp16", "converted_bytes", 0), ("fp32", "converted_bytes", 1),
            ("fp16", "signals", []), ("fp32", "captured_batches", "pose", [True]),
            ("fp16", "captured_batches", "det", [1, 2, 4]), ("fp32", "direct", False),
            ("images", 10), ("completed", 0), ("selected", 10), ("recomputed", 0), ("failures", False),
            ("rule", "margin"), ("batches", "1", True), ("graph_replays", "fp16-pose", "2", False),
            ("graph_replays", "fp32-det", "1", 2), ("graph_replays", "fp32-pose", "1", 3.0)]
        for *path, value in cases:
            with self.subTest(path=path):
                placement, execution = deepcopy((self.placement, self.execution))
                node = placement if path[0] in placement else execution
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                with self.assertRaises(ValueError):
                    runtime.check_evidence(placement, execution, [4, 4, 1], "balanced")
        for rule in ("off", "unknown"):
            with self.assertRaises(ValueError):
                runtime.check_evidence(self.placement, dict(self.execution, rule=rule), [4, 4, 1], rule)
        with self.assertRaises(ValueError):
            runtime.check_evidence(self.placement, self.execution, [4, 4, True], "balanced")


def _images(n):
    return [np.full((2, 2, 3), i, np.uint8) for i in range(n)]


@unittest.skipUnless(find_spec("numpy"), "사진 모의 입력에는 NumPy가 필요합니다.")
class EngineTests(unittest.TestCase):
    def setUp(self):
        self.fast, self.reference, self.placement = _prepare()
        self.engine = runtime.Engine(self.fast, self.reference, "balanced")

    def test_order_and_fresh_retry(self):
        marks = []
        output = self.engine(_images(4), marks.append, prepared=[1] * 4)
        self.assertEqual([r.tolist() for r in output], [[0, 1, 1], [1, 0, 0], [2, 1, 1], [3, 0, 0]])
        self.assertEqual(self.fast.calls, [("det", [0, 1, 2, 3], True, True), ("pose", [0, 1, 2, 3], True)])
        self.assertEqual(self.reference.calls, [("det", [1], False, False), ("pose", [1], False),
                                               ("det", [3], False, False), ("pose", [3], False)])
        self.assertEqual(marks, ["det_forward", "pose_forward", "confidence_select"]
                         + ["retry_det_forward", "retry_pose_forward"] * 2)
        for n in (1, 2, 3):
            self.engine(_images(n))
        data = self.engine.execution([1, 2, 3, 4])
        self.assertEqual((data["images"], data["selected"], data["recomputed"]), (10, 4, 4))
        runtime.check_evidence(self.placement, json.loads(json.dumps(data)), [4, 1, 2, 3], "balanced")
        self.engine.reset_counters()
        self.engine(_images(1))
        self.assertEqual(self.engine.execution([1])["selected"], 0)
        with self.assertRaises(ValueError):
            self.engine.execution([1, 2])

    def test_off_collects_and_never_retries(self):
        model = runtime.Engine(self.fast, self.reference, "off")
        with runtime.peak_policy.observe() as rows:
            model(_images(2))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][3], 2.)
        self.assertEqual(self.reference.calls, [])
        evidence = model.execution([2])
        runtime.check_evidence(self.placement, evidence, [2], "off")

    def test_no_request_storage_or_reuse(self):
        for _ in range(2):
            batch = _images(4)
            refs = list(map(weakref.ref, batch))
            self.engine(batch)
            del batch
            self.assertIsNone(self.fast.signals)
            self.assertTrue(all(r() is None for r in (*refs, *self.fast.refs, *self.reference.refs)))
        self.assertEqual(self.engine.execution([4, 4])["selected"], 4)

    def test_failures_abort_and_unwind_guard(self):
        with patch.object(self.reference, "estimate_poses", side_effect=RuntimeError("관절 오류")):
            with self.assertRaisesRegex(RuntimeError, "관절 오류"):
                self.engine(_images(2))
        with self.assertRaises(ValueError):
            self.engine.execution([2])
        self.engine.reset_counters()
        self.engine(_images(2))
        self.assertEqual(self.engine.execution([2])["recomputed"], 1)
        self.reference.pose_graph.replays[1] += 1
        with self.assertRaises(ValueError):
            self.engine.execution([2])

    def test_shared_guard(self):
        other = runtime.Engine(self.fast, self.reference, "off")

        def mark(name):
            if name == "pose_forward":
                with self.assertRaises(RuntimeError):
                    other(_images(1))
                with self.assertRaises(RuntimeError):
                    self.engine.reset_counters()

        self.engine(_images(1), mark)
        self.assertEqual(self.engine.execution([1])["images"], 1)

    def test_malformed_mask_and_batch(self):
        for mask in (np.ones(1), np.ones((1, 1), bool), np.ones(2, bool)):
            with patch.object(runtime.peak_policy, "select", return_value=mask), self.assertRaises(ValueError):
                self.engine(_images(1))
        with self.assertRaises(ValueError):
            self.engine(_images(5))
        with self.assertRaises(ValueError):
            self.engine(_images(1), prepared=[])
        with self.assertRaises(ValueError):
            runtime.Engine(self.fast, self.reference, "unknown")
        self.assertEqual(self.reference.calls, [])


if __name__ == "__main__":
    unittest.main()
