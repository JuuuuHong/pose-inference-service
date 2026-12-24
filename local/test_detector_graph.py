"""CPU에서 실제 일반 추론과 모의 CUDA의 고정 버퍼, 스트림, 오류 처리를 확인한다."""
import sys
import unittest
from contextlib import nullcontext
from copy import copy
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch


AVAILABLE = find_spec("torch") is not None
if AVAILABLE:
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
    from detector_graph import DetectorGraph


class FakeInput:
    is_cuda = True
    device = "cuda:0"

    def __init__(self, value, size=3, shape=(3, 640, 640)):
        self.shape = (size, *shape)
        self.dtype = torch.float32
        self.value = value

    def is_contiguous(self):
        return True

    def clone(self):
        return copy(self)

    def copy_(self, other):
        self.value = other.value


def fake_cuda():
    cuda = Mock()
    for method in (cuda.device, cuda.stream, cuda.graph):
        method.return_value = nullcontext()
    return cuda


@unittest.skipUnless(AVAILABLE, "로컬 PyTorch 가상 환경에서 실행하세요.")
class DetectorGraphTests(unittest.TestCase):
    def setUp(self):
        self.cuda = fake_cuda()
        replace = patch.object(torch, "cuda", self.cuda)
        replace.start()
        self.addCleanup(replace.stop)
        self.forward = Mock(side_effect=lambda x: ((x,), (x,)))
        self.detector = DetectorGraph(self.forward, (4, 3))
        self.graph = self.cuda.CUDAGraph.return_value

    def test_cpu_eager_without_gradient_or_cuda(self):
        x = torch.ones((1, 3, 2, 2), requires_grad=True)
        y = DetectorGraph(lambda t: t + 1, [1])(x)
        self.assertTrue(torch.equal(y, torch.full_like(x, 2)))
        self.assertFalse(y.requires_grad)
        self.assertFalse(self.cuda.mock_calls)

    def test_reject_invalid_or_unbounded_sizes(self):
        for sizes in ([True], [0], [1.5], [17], [3, 3], range(1, 8)):
            with self.assertRaises(ValueError):
                DetectorGraph(self.forward, sizes)

    def test_outer_autocast_never_captures_detector_head(self):
        with patch.object(torch, "is_autocast_enabled", return_value=True):
            x = FakeInput(1)
            self.assertIs(self.detector(x)[0][0], x)
            self.assertFalse(self.cuda.mock_calls)

    def test_capture_once_replay_even_first_and_copy_following_inputs(self):
        self.assertEqual(self.detector.allowed_batches, (3, 4))
        original = FakeInput(42)
        raw = self.detector(original)
        self.assertIsNot(raw[0][0], original)
        self.assertEqual(raw[0][0].value, 42)
        self.graph.replay.assert_called_once_with()
        self.assertEqual(self.detector.captured_batches, (3,))
        self.assertEqual(self.forward.call_count, 4)
        caller, side = self.cuda.current_stream.return_value, self.cuda.Stream.return_value
        side.wait_stream.assert_called_once_with(caller)
        caller.wait_stream.assert_called_once_with(side)
        self.cuda.graph.assert_called_once_with(self.graph, stream=side)
        self.assertIs(self.detector(FakeInput(99)), raw)
        self.assertEqual(raw[0][0].value, 99)
        self.assertEqual(original.value, 42)
        self.assertEqual(self.forward.call_count, 4)
        self.assertEqual(self.graph.replay.call_count, 2)
        self.assertEqual(self.detector.replays, {3: 2, 4: 0})

    def test_unknown_batch_shape_type_or_stream_stays_eager(self):
        self.detector(FakeInput(1))
        wrong_shape, wrong_type, other_device = FakeInput(2), FakeInput(3), FakeInput(4)
        wrong_shape.shape = (3, 3, 480, 640)
        wrong_type.dtype = torch.float16
        other_device.device = "cuda:1"
        for value in (FakeInput(0, size=2), wrong_shape, wrong_type, other_device):
            self.assertIs(self.detector(value)[0][0], value)
        self.cuda.current_stream.return_value = Mock()
        new_stream = FakeInput(5)
        self.assertIs(self.detector(new_stream)[0][0], new_stream)
        self.graph.replay.assert_called_once_with()
        self.cuda.CUDAGraph.assert_called_once_with()

    def test_capture_failure_disables_only_failed_batch(self):
        self.cuda.graph.side_effect = [RuntimeError("캡처 불가"), nullcontext()]
        first = FakeInput(1)
        with self.assertLogs(level="WARNING"):
            self.assertIs(self.detector(first)[0][0], first)
        self.cuda.current_stream.return_value.wait_stream.assert_called_once()
        second = FakeInput(2)
        self.assertIs(self.detector(second)[0][0], second)
        self.detector(FakeInput(3, size=4))
        self.assertEqual(self.detector.failed_batches, (3,))
        self.assertEqual(self.detector.captured_batches, (4,))
        self.graph.replay.assert_called_once_with()

    def test_replay_failure_never_returns_previous_output(self):
        self.detector(FakeInput(1))
        self.graph.replay.side_effect = RuntimeError("실행 실패")
        with self.assertRaisesRegex(RuntimeError, "실행 실패"):
            self.detector(FakeInput(2))
        self.assertEqual(self.detector.captured_batches, ())
        self.assertEqual(self.detector.failed_batches, (3,))
        self.assertEqual(self.detector.replays[3], 1)
        third = FakeInput(3)
        self.assertIs(self.detector(third)[0][0], third)


if __name__ == "__main__":
    unittest.main()
