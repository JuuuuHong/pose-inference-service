"""여러 호스트가 함께 있을 때만 드러나는 전환·접수 규칙의 약속을 가상 시각 재생으로 확인한다."""
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

AVAILABLE = all(find_spec(key) is not None for key in ("numpy", "torch", "onnx", "cv2", "aiohttp"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import pace_replay as replay
    from fused_service import Pace


@unittest.skipUnless(AVAILABLE, "수치 환경이 필요합니다.")
class ReplayTests(unittest.TestCase):
    def ask(self, before, rate, hosts, seconds, arrive=None, **rule):
        with patch.multiple(Pace, **(rule or dict(FULL=Pace.FULL))):
            rows, modes = replay.replay([(3, before), (seconds + 1, rate)], hosts, arrive=arrive or replay.even)
        return replay.summary(rows, hosts, 4, 4 + seconds), modes

    def test_two_hosts_carry_the_third_stage_without_turning_requests_away(self):
        """세 대 가운데 하나를 잃으면 한 대에 초당 83건이 온다. 처리할 수 있는 양이므로 503이 거의 없어야 한다."""
        for arrive, limit in ((replay.even, .002), (replay.irregular, .015)):
            with self.subTest(arrive=arrive.__name__):
                now, _ = self.ask(83.3, 166.7, 2, 25, arrive)
                self.assertLess(now["rejected"], limit)
                # 혼잡이면 늘 골라 받던 규칙은 같은 부하에서 처리할 수 있는 요청을 거절한다.
                before, _ = self.ask(83.3, 166.7, 2, 25, arrive, FULL=(30, .5))
                self.assertGreater(before["rejected"], .01)
                # 다시 계산하는 시간을 L4에서 겹쳐 돌 때의 값으로 늘려도 마찬가지다.
                with patch.object(replay, "EXACT", .045):
                    slower, _ = self.ask(83.3, 166.7, 2, 25, arrive)
                self.assertLess(slower["rejected"], limit + .01)

    def test_every_host_leaves_the_steady_mode_when_the_fleet_is_overloaded(self):
        """여덟 대가 혼잡할 때 보통 방식에 남는 호스트가 없어야 한다. 들어가는 기준을 높이면 몇 대가 남아 덜 답한다."""
        now, modes = self.ask(166.7, 1666.7, 8, 6)
        self.assertGreater(min(now["each"]), 115)
        self.assertLess(now["ms"][2], 45)
        self.assertTrue(all(host["rush"] > 8 * host["steady"] for host in modes))
        higher, _ = self.ask(166.7, 1666.7, 8, 6, RUSH=(42, .3))
        self.assertLess(min(higher["each"]), 110)

    def test_three_hosts_answer_every_request_of_the_third_stage(self):
        run, _ = self.ask(16.7, 166.7, 3, 20, replay.irregular)
        self.assertEqual(run["rejected"], 0)


if __name__ == "__main__":
    unittest.main()
