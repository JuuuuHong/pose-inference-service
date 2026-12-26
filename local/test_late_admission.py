"""혼잡 때 검출을 곧 시작할 수 있는 요청만 접수하는 동작을 루프백 HTTP로 확인한다."""
import asyncio
from collections import Counter
from concurrent.futures import Future
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp.test_utils import TestClient, TestServer


# 공용 서버가 이미 로드된 환경에서도 이 시험과 같은 묶음에 있는 사본을 검사한다.
spec = spec_from_file_location("late_server", Path(__file__).resolve().parents[1] / "inference/server.py")
server = module_from_spec(spec)
spec.loader.exec_module(server)


def answer(i):
    return [[i, 1]] * 133, [[i, 1, 2]] * 133


class LateTests(unittest.TestCase):
    def test_batch_share_must_be_one_to_four(self):
        for value in (0, 5, 3., "3", True, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                server.Late(value)
        self.assertEqual((server.Late(1).batch, server.Late(4).batch), (1, 4))

    def test_lead_shrinks_slowly_and_grows_fast_only_under_demand(self):
        late = server.Late(3)
        start = late.lead
        late.feedback(3)
        self.assertAlmostEqual(late.lead, start - late.DOWN)
        # 덜 찼어도 거절한 요청이 없었다면 수요가 모자란 것이므로 그대로 둔다.
        late.feedback(1)
        self.assertAlmostEqual(late.lead, start - late.DOWN)
        late.turned_away = 4
        late.feedback(2)
        self.assertAlmostEqual(late.lead, start - late.DOWN + late.UP)
        self.assertEqual(late.turned_away, 0)
        # 한 번 늘리는 폭이 줄이는 폭보다 훨씬 커야 덜 찬 배치가 드물게 유지된다.
        self.assertGreaterEqual(late.UP / late.DOWN, 10)

    def test_lead_stays_within_bounds(self):
        late = server.Late(2)
        for _ in range(2000):
            late.feedback(2)
        self.assertAlmostEqual(late.lead, late.LOW)
        for _ in range(200):
            late.turned_away = 1
            late.feedback(0)
        self.assertAlmostEqual(late.lead, late.HIGH)


class ClockTests(unittest.TestCase):
    def test_tracks_the_running_batch_and_the_line_behind_it(self):
        clock = server.StageClock(.03)
        self.assertEqual((clock.head(), clock.until()), (0., 0.))
        clock.enter(3, 10.)
        self.assertAlmostEqual(clock.head(), 10.03)
        clock.enter(2, 10.01)
        self.assertAlmostEqual(clock.head(), 10.03)
        self.assertAlmostEqual(clock.until(), 10.06)
        clock.leave(10.05)
        # 첫 실측은 그대로 쓰고, 뒤에 선 배치는 앞 배치가 끝난 때부터 돈다.
        self.assertAlmostEqual(clock.cost[3], .05)
        self.assertAlmostEqual(clock.head(), 10.08)
        clock.leave(10.07)
        self.assertAlmostEqual(clock.cost[2], .02)
        self.assertEqual((clock.head(), clock.until(), len(clock.sizes)), (0., 0., 0))

    def test_follows_measurements_gradually_and_skips_unmeasured_batches(self):
        clock = server.StageClock(.03)
        clock.enter(3, 0.)
        clock.leave(.04)
        clock.enter(3, 1.)
        clock.leave(1.08)
        self.assertAlmostEqual(clock.cost[3], .05)
        clock.enter(3, 2.)
        clock.leave(9., measured=False)
        self.assertAlmostEqual(clock.cost[3], .05)
        clock.enter(1, 9.)
        clock.leave(9.5, measured=False)
        self.assertNotIn(1, clock.cost)
        self.assertAlmostEqual(clock.expected(1), .03)


class GateTests(unittest.TestCase):
    def slot(self):
        batcher = server.Batcher(lambda rows: [answer(i) for i in rows], batch_size=4, pending_batches=2,
                                 detect=list)
        batcher.worker = SimpleNamespace(done=lambda: False)
        return server.PendingAdmission(batcher, None, 0)

    def test_policy_switches_keep_the_tuned_lead(self):
        slot = self.slot()
        b = slot.batcher
        self.assertFalse(slot.closed(time.monotonic()))
        b.det.cost[3] = b.pose.cost[3] = .07
        slot.adjust(("late", 3))
        late = b.late
        self.assertEqual((late.batch, slot.limit, b.overload_wait, b.slots()), (3, b.capacity, 0., 3))
        # 평시 엔진으로 잰 단계별 시간은 버린다.
        self.assertEqual((b.det.cost, b.pose.cost), ({}, {}))
        late.lead = .007
        b.det.cost[3] = .02
        slot.adjust((2, 0))
        self.assertIsNone(b.late)
        self.assertFalse(slot.closed(time.monotonic()))
        slot.adjust(("late", 3))
        self.assertIs(b.late, late)
        self.assertEqual((b.late.lead, b.det.cost), (.007, {}))
        b.det.cost[3] = .02
        slot.adjust(("late", 3))
        self.assertEqual(b.det.cost, {3: .02})
        slot.adjust(("late", 2))
        self.assertIsNot(b.late, late)
        self.assertEqual(b.late.batch, 2)
        slot.adjust((1, 8))
        self.assertIsNone(b.late)
        self.assertEqual((slot.limit, b.overload_wait, b.slots()), (8, .008, 2))

    def test_policy_that_only_watches_arrivals_ends_late_mode(self):
        slot = self.slot()
        b = slot.batcher
        slot.adjust(("late", 1))
        b.det.enter(1, time.monotonic() + 60)
        self.assertTrue(slot.closed(time.monotonic()))
        slot.adjust(None)
        self.assertIsNone(b.late)
        self.assertFalse(slot.closed(time.monotonic()))
        self.assertEqual((slot.limit, b.overload_wait, b.slots()), (b.capacity, 0., 2))

    def test_invalid_late_policies(self):
        slot = self.slot()
        for value in (("late", 0), ("late", 5), ("late", 3.), ("late", "3"), ("late", True), ("late",),
                      ("late", 3, 0), ("early", 3), ["late", 3]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                slot.adjust(value)
        self.assertIsNone(slot.batcher.late)

    def test_gate_counts_only_requests_still_waiting_for_a_batch(self):
        slot = self.slot()
        b = slot.batcher
        slot.adjust(("late", 3))
        now = 100.
        b.det.default = .05
        b.det.enter(3, now)
        b.late.lead = .01
        # 검출이 끝나려면 멀었으면 자리가 비어 있어도 받지 않는다.
        self.assertTrue(slot.closed(now))
        self.assertTrue(slot.closed(now + .0399))
        self.assertEqual(b.late.turned_away, 2)
        self.assertFalse(slot.closed(now + .04))
        # 돌고 있는 요청은 다음 배치 몫으로 세지 않는다.
        replies = [Future() for _ in range(6)]
        b.active.update(replies[:5])
        b.running.update(replies[:3])
        self.assertFalse(slot.closed(now + .04))
        b.active.add(replies[5])
        self.assertTrue(slot.closed(now + .04))
        # 답이 정해졌거나 취소된 요청도 다음 배치의 자리를 차지하지 않는다.
        replies[5].cancel()
        self.assertFalse(slot.closed(now + .04))
        # 검출 작업자가 비어 있으면 몫이 남는 한 바로 받는다.
        b.det.leave(now + .01)
        self.assertFalse(slot.closed(now + .01))
        self.assertEqual(b.late.turned_away, 3)

    def test_request_that_is_not_ready_in_time_stops_holding_the_only_place(self):
        slot = self.slot()
        b = slot.batcher
        slot.adjust(("late", 1))
        b.late.lead = .01
        stuck, ready = Future(), Future()
        b.active.add(stuck)
        b.arriving[stuck] = 100.
        # 방금 받은 요청은 준비될 때까지 자리를 지킨다.
        self.assertTrue(slot.closed(100.))
        self.assertTrue(slot.closed(100. + .01 * b.late.PATIENCE - .001))
        # 본문이 늦게 오는 연결처럼 오래 준비되지 않으면 다른 요청을 받는다.
        self.assertFalse(slot.closed(100. + .01 * b.late.PATIENCE + .001))
        # 준비를 마치고 기다리는 요청은 오래됐어도 자리를 지킨다.
        b.active.add(ready)
        self.assertTrue(slot.closed(200.))

    def test_later_shares_are_prepared_only_when_they_will_start_within_the_lead(self):
        slot = self.slot()
        b = slot.batcher
        slot.adjust(("late", 1))
        b.det.cost[1] = .012
        b.det.enter(1, 100.)
        b.late.lead = .015
        first, second = Future(), Future()
        b.active.add(first)
        b.arriving[first] = 100.
        # 앞선 요청의 검출까지 끝나려면 22ms가 남았다.
        self.assertTrue(slot.closed(100.002))
        # 그 시각까지 15ms가 안 남았으면 앞선 요청이 아직 준비 중이어도 다음 요청을 함께 준비한다.
        self.assertFalse(slot.closed(100.0095))
        b.active.add(second)
        b.arriving[second] = 100.0095
        self.assertTrue(slot.closed(100.0095))
        # 본문이나 디코딩이 오래 걸려 lead가 길어지면 여러 몫을 겹쳐 준비한다.
        b.late.lead = .04
        self.assertFalse(slot.closed(100.002))

    def test_next_batch_waits_for_the_oldest_pose_only_when_every_slot_is_taken(self):
        slot = self.slot()
        b = slot.batcher
        slot.adjust(("late", 3))
        b.det.default, b.pose.default = .03, .05
        self.assertEqual(b.next_start(), 0.)
        b.inflight["k"] = 0.
        b.pose.enter(3, 100.)
        # 관절만 돌고 검출 작업자는 비어 있다. 다음 배치는 지금 바로 시작할 수 있다.
        self.assertEqual(b.next_start(), 0.)
        b.inflight["k+1"] = 0.
        b.det.enter(3, 100.)
        # 자리가 하나 남아 있으므로 도는 검출이 끝나면 다음 배치를 시작한다.
        self.assertAlmostEqual(b.next_start(), 100.03)
        b.inflight["k+2"] = 0.
        b.det.enter(3, 100.)
        # 세 자리가 다 찼다. 줄 선 검출까지 끝나고, 가장 앞선 배치의 관절 추론도 끝나야 다음 배치를 묶는다.
        self.assertAlmostEqual(b.next_start(), 100.06)
        b.pose.default = .09
        self.assertAlmostEqual(b.next_start(), 100.09)
        # 방금 넘긴 배치도 자리를 차지한 것으로 센다.
        del b.inflight["k+2"]
        b.det.leave(100.01, measured=False)
        self.assertAlmostEqual(b.next_start(), 100.04)
        b.handoff = 1
        self.assertAlmostEqual(b.next_start(), 100.09)

    def test_only_a_full_share_is_lined_up_behind_the_running_batch(self):
        slot = self.slot()
        b = slot.batcher
        slot.adjust(("late", 3))
        # 검출 작업자가 비어 있으면 바로 묶는다.
        self.assertFalse(b.held())
        b.det.enter(3, 100.)
        self.assertTrue(b.held())
        for i in range(2):
            b.queue.put_nowait(i)
        self.assertTrue(b.held())
        # 몫이 다 찼으면 도는 배치 뒤에 미리 세운다.
        b.queue.put_nowait(2)
        self.assertFalse(b.held())
        # 넘기는 중이거나 이미 뒤에 선 배치가 있으면 더 세우지 않는다.
        b.handoff = 1
        self.assertTrue(b.held())
        b.handoff = 0
        b.det.enter(3, 100.)
        self.assertTrue(b.held())
        b.det.leave(100.01, measured=False)
        self.assertFalse(b.held())


class LateServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.release = threading.Semaphore(0)
        self.started = threading.Semaphore(0)
        self.pose_release = None
        self.pose_started = threading.Semaphore(0)
        self.batches = []
        self.poses = []
        self.mode = ("late", 3)

        def detect(rows):
            self.batches.append(list(rows))
            self.started.release()
            if not self.release.acquire(timeout=5):
                raise RuntimeError("시험이 검출을 풀어 주지 않았습니다.")
            return list(rows)

        def predict(rows):
            self.poses.append(list(rows))
            self.pose_started.release()
            if self.pose_release is not None and not self.pose_release.acquire(timeout=5):
                raise RuntimeError("시험이 관절 추론을 풀어 주지 않았습니다.")
            return [answer(i) for i in rows]

        self.app = server.create_app(predict, lambda blob: blob[-1], on_arrival=lambda now: self.mode,
                                     batch_size=4, pending_batches=2, detect=detect)
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()
        self.b = self.app[server.BATCHER]

    async def asyncTearDown(self):
        for gate in (self.release, self.pose_release):
            if gate is not None:
                for _ in range(16):
                    gate.release()
        await self.client.close()

    def send(self, i):
        return asyncio.create_task(self.client.post("/infer", data=b"\xff\xd8" + bytes([i]),
                                                    headers={"X-Request-Id": str(i)}))

    async def began(self, gate=None):
        self.assertTrue(await asyncio.to_thread((gate or self.started).acquire, True, 2))

    async def settle(self, condition):
        for _ in range(400):
            if condition():
                return
            await asyncio.sleep(.005)
        self.fail("기다린 상태에 도달하지 못했습니다.")

    async def share(self):
        # 다음 배치 몫 세 장이 준비되면 도는 배치 뒤에 바로 세운다. 그럴 때까지 기다린다.
        await self.settle(lambda: len(self.b.det.sizes) == 2 and not self.b.queue.qsize())

    def far(self):
        # 도는 배치가 한참 뒤에야 끝난다고 보게 한다.
        for clock in (self.b.det, self.b.pose):
            clock.cost.clear()
            clock.default = 60

    def near(self):
        # 도는 배치가 지금 끝난다고 보게 한다.
        for clock in (self.b.det, self.b.pose):
            clock.cost.clear()
            clock.default = 0

    async def test_admits_one_batch_share_only_when_detection_is_about_to_finish(self):
        first = self.send(1)
        await self.began()
        late = self.b.late
        self.assertEqual(self.batches, [[1]])
        # 검출이 한참 남았다고 보면 자리가 있어도 바로 거절한다.
        self.far()
        for i in (2, 3):
            self.assertEqual((await asyncio.wait_for(self.send(i), 1)).status, 503)
        self.assertEqual((self.b.stats["turned_away"], late.turned_away), (2, 2))
        # 곧 끝난다고 보면 다음 배치 몫 세 장까지 받아 도는 배치 뒤에 세운다.
        self.near()
        lead = late.lead
        held = [self.send(i) for i in (4, 5, 6)]
        await self.share()
        # 검출이 비기 전에 몫이 다 찼으므로 접수 시작을 조금 늦춘다. 세워 둔 배치의 검출은 아직 시작하지 않았다.
        self.assertAlmostEqual(late.lead, lead - late.DOWN)
        self.assertEqual((self.batches, len(self.b.inflight)), ([[1]], 2))
        # 세워 둔 배치가 끝날 때가 멀면 그다음 몫은 아직 받지 않는다.
        self.far()
        self.assertEqual((await asyncio.wait_for(self.send(7), 1)).status, 503)
        self.release.release()
        await self.began()
        self.assertEqual(self.batches, [[1], [4, 5, 6]])
        self.release.release()
        for task, i in zip([first, *held], (1, 4, 5, 6)):
            response = await asyncio.wait_for(task, 2)
            self.assertEqual(response.status, 200)
            body = await response.json()
            self.assertEqual((body["request_id"], body["keypoints_2d"][0]), (str(i), [i, 1]))
        await self.settle(lambda: not self.b.inflight)
        self.assertEqual((len(self.b.det.sizes), len(self.b.pose.sizes), self.b.handoff), (0, 0, 0))
        self.assertEqual((len(self.b.active), len(self.b.running)), (0, 0))
        self.assertEqual((self.b.stats["rejected"], self.b.stats["turned_away"], self.b.stats["batch_3"]), (3, 3, 1))

    async def test_underfilled_batch_after_refusals_opens_the_gate_earlier(self):
        first = self.send(1)
        await self.began()
        late = self.b.late
        self.far()
        self.assertEqual((await asyncio.wait_for(self.send(2), 1)).status, 503)
        self.near()
        second = self.send(3)
        await self.settle(lambda: self.b.queue.qsize() == 1)
        lead = late.lead
        self.release.release()
        await self.began()
        self.assertEqual(self.batches, [[1], [3]])
        self.assertAlmostEqual(late.lead, lead + late.UP)
        self.release.release()
        for task in (first, second):
            self.assertEqual((await asyncio.wait_for(task, 2)).status, 200)

    async def test_full_share_starts_without_waiting_for_requests_still_being_prepared(self):
        self.mode = ("late", 1)
        first = self.send(1)
        await self.began()
        self.release.release()
        self.assertEqual((await asyncio.wait_for(first, 2)).status, 200)
        # 본문이 오지 않는 연결이 준비 중으로 남아 있어도 한 장이 준비되면 바로 묶는다.
        self.b.preparing += 1
        try:
            with patch.object(server.Late, "FILL", 3):
                second = self.send(2)
                self.assertTrue(await asyncio.to_thread(self.started.acquire, True, 1))
        finally:
            self.b.preparing -= 1
        self.release.release()
        self.assertEqual((await asyncio.wait_for(second, 2)).status, 200)
        self.assertEqual(self.batches, [[1], [2]])

    async def test_ready_request_keeps_its_turn_however_long_it_waits(self):
        self.mode = ("late", 1)
        first = self.send(1)
        await self.began()
        self.near()
        # 둘째는 도는 배치 뒤에 서고, 셋째는 준비를 마치고 큐에서 차례를 기다린다.
        second = self.send(2)
        await self.settle(lambda: len(self.b.det.sizes) == 2)
        third = self.send(3)
        await self.settle(lambda: self.b.queue.qsize() == 1)
        self.b.det.default = self.b.late.lead * 1.01
        self.b.det.started = 0.
        await asyncio.sleep(self.b.late.lead * (self.b.late.PATIENCE + 1))
        # 준비가 늦는 요청이 아니므로 오래 기다렸어도 차례를 새 요청에 넘기지 않는다.
        self.assertEqual((await asyncio.wait_for(self.send(4), 1)).status, 503)
        for _ in range(3):
            self.release.release()
        for task in (first, second, third):
            self.assertEqual((await asyncio.wait_for(task, 2)).status, 200)
        self.assertEqual(self.batches, [[1], [2], [3]])

    async def test_leaving_late_mode_restores_queued_batches(self):
        first = self.send(1)
        await self.began()
        self.assertIsNotNone(self.b.late)
        self.mode = (2, 0)
        # 평시로 돌아오면 검출이 한참 남았어도 거절하지 않고, 검출이 도는 동안에도 다음 배치를 미리 묶어 뒤에 세운다.
        self.far()
        second = self.send(2)
        await self.settle(lambda: len(self.b.det.sizes) == 2)
        self.assertIsNone(self.b.late)
        self.assertEqual(self.b.stats["rejected"], 0)
        self.release.release()
        await self.began()
        self.release.release()
        for task in (first, second):
            self.assertEqual((await asyncio.wait_for(task, 2)).status, 200)
        await self.settle(lambda: not self.b.inflight)
        self.assertEqual(self.batches, [[1], [2]])

    async def test_batch_cancelled_before_it_starts_frees_the_detector(self):
        loop = asyncio.get_running_loop()
        reply = loop.create_future()
        reply.cancel()
        job = server.Job(9, time.monotonic(), time.monotonic() + 5, reply)
        self.b.handoff += 1
        self.b.moved.clear()
        await self.b.process([job], handed=True)
        self.assertEqual((self.b.handoff, self.b.moved.is_set(), len(self.b.det.sizes), self.batches),
                         (0, True, 0, []))

    async def test_stage_times_are_learned_per_batch_size(self):
        first = self.send(1)
        await self.began()
        await asyncio.sleep(.05)
        self.release.release()
        self.assertEqual((await asyncio.wait_for(first, 2)).status, 200)
        self.assertGreaterEqual(self.b.det.cost[1], .045)
        self.assertLess(self.b.det.cost[1], 1)
        self.assertLess(self.b.pose.cost[1], .045)
        self.assertEqual((self.b.det.until(), self.b.pose.until()), (0., 0.))

    async def test_failed_or_expired_batches_are_left_out_of_the_stage_times(self):
        original = self.b.detect

        def broken(rows):
            if rows == [1]:
                raise RuntimeError("검출 실패")
            return original(rows)

        self.b.detect = broken
        with self.assertLogs(level="ERROR"):
            self.assertEqual((await asyncio.wait_for(self.send(1), 2)).status, 503)
        await self.settle(lambda: not self.b.inflight)
        # 실패한 배치가 쓴 시간은 한 배치의 소요 시간이 아니다.
        self.assertEqual((self.b.det.cost, self.b.pose.cost, self.b.stats["batch_errors"]), ({}, {}, 1))
        # 도는 배치 뒤에서 기다리다 기한이 지난 두 장짜리 배치는 모델을 돌리지 않고 건너뛴다.
        first = self.send(2)
        await self.began()
        loop = asyncio.get_running_loop()
        jobs = [server.Job(9, time.monotonic(), time.monotonic() + .05, loop.create_future()) for _ in range(2)]
        task = asyncio.create_task(self.b.process(jobs))
        await self.settle(lambda: len(self.b.det.sizes) == 2)
        await asyncio.sleep(.08)
        self.release.release()
        await asyncio.wait_for(task, 2)
        self.assertEqual((await asyncio.wait_for(first, 2)).status, 200)
        await self.settle(lambda: not self.b.inflight)
        self.assertEqual((self.b.stats["expired_before_detection"], self.batches), (2, [[2]]))
        # 한 장짜리 배치의 시간만 배웠다. 건너뛴 두 장짜리 배치의 시간은 어림에 없다.
        self.assertEqual((set(self.b.det.cost), len(self.b.det.sizes)), ({1}, 0))

    async def test_failed_or_expired_pose_is_left_out_of_the_pose_stage_time(self):
        boom = self.b.predict

        def broken(rows):
            if rows == [1]:
                raise RuntimeError("관절 추론 실패")
            return boom(rows)

        self.b.predict = broken
        with self.assertLogs(level="ERROR"):
            self.release.release()
            self.assertEqual((await asyncio.wait_for(self.send(1), 2)).status, 503)
        await self.settle(lambda: not self.b.inflight)
        # 검출은 끝까지 돌았으므로 검출 시간만 배운다.
        self.assertEqual((set(self.b.det.cost), self.b.pose.cost, len(self.b.pose.sizes)), ({1}, {}, 0))
        # 앞 배치의 관절 추론 뒤에서 기다리다 기한이 지난 두 장짜리 배치는 관절 모델을 돌리지 않고 건너뛴다.
        self.pose_release = threading.Semaphore(0)
        self.release.release()
        first = self.send(2)
        await self.began(self.pose_started)
        loop = asyncio.get_running_loop()
        jobs = [server.Job(9, time.monotonic(), time.monotonic() + .15, loop.create_future()) for _ in range(2)]
        self.release.release()
        task = asyncio.create_task(self.b.process(jobs))
        await self.settle(lambda: len(self.b.pose.sizes) == 2)
        await asyncio.sleep(.2)
        self.pose_release.release()
        await asyncio.wait_for(task, 2)
        self.assertEqual((await asyncio.wait_for(first, 2)).status, 200)
        await self.settle(lambda: not self.b.inflight)
        self.assertEqual((self.b.stats["expired_before_pose"], self.poses), (2, [[2]]))
        # 한 장짜리 배치의 관절 시간만 배웠다.
        self.assertEqual((set(self.b.pose.cost), len(self.b.pose.sizes)), ({1}, 0))

    async def test_slow_pose_holds_back_the_fourth_batch(self):
        self.pose_release = threading.Semaphore(0)
        first = self.send(1)
        await self.began()
        self.near()
        second = self.send(2)
        await self.settle(lambda: self.b.queue.qsize() == 1)
        self.release.release()
        await self.began(self.pose_started)
        await self.began()
        # 첫 배치는 관절 추론 중, 둘째 배치는 검출 중이다.
        self.assertEqual((self.batches, self.poses), ([[1], [2]], [[1]]))
        third = self.send(3)
        await self.settle(lambda: self.b.queue.qsize() == 1)
        self.release.release()
        await self.began()
        fourth = self.send(4)
        await self.settle(lambda: self.b.queue.qsize() == 1)
        self.release.release()
        await self.settle(lambda: len(self.b.pose.sizes) == 3)
        # 검출 작업자가 비었어도 첫 배치의 관절 추론이 끝나기 전에는 넷째 배치를 묶지 않는다.
        await asyncio.sleep(.05)
        self.assertEqual((self.batches, self.b.queue.qsize(), len(self.b.inflight)), ([[1], [2], [3]], 1, 3))
        # 그동안은 다음 배치의 예상 시작이 첫 배치의 관절 추론이 끝나는 때다.
        self.far()
        self.assertEqual((await asyncio.wait_for(self.send(5), 1)).status, 503)
        self.pose_release.release()
        await self.began()
        self.assertEqual(self.batches, [[1], [2], [3], [4]])
        for _ in range(3):
            self.pose_release.release()
        self.release.release()
        for task in (first, second, third, fourth):
            self.assertEqual((await asyncio.wait_for(task, 2)).status, 200)


class MetricsTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_counts_join_the_periodic_line(self):
        batcher = server.Batcher(list)
        # 모델 쪽 집계가 실패해도 서버의 집계는 남는다.
        for report, extra in ((lambda: dict(rush=3), dict(rush=3)), (lambda: 1 / 0, dict(report_errors=1))):
            batcher.report, batcher.stats["ok"] = report, 2
            with (patch.object(server.asyncio, "sleep", AsyncMock(side_effect=[None, asyncio.CancelledError])),
                  self.assertLogs(level="INFO") as logs, self.assertRaises(asyncio.CancelledError)):
                await batcher.metrics()
            self.assertIn(str(dict(ok=2, **extra)), logs.output[0])
            self.assertFalse(batcher.stats)


class LateLoadTests(unittest.IsolatedAsyncioTestCase):
    async def load(self, policy, detect_s, pose_s):
        sizes, waits, peak = Counter(), [], dict(det=0, flight=0, models=0)
        running = []

        def detect(rows):
            sizes[len(rows)] += 1
            running.append("det")
            peak["models"] = max(peak["models"], len(running))
            time.sleep(detect_s)
            running.remove("det")
            return list(rows)

        def predict(rows):
            running.append("pose")
            peak["models"] = max(peak["models"], len(running))
            time.sleep(pose_s)
            running.remove("pose")
            return [answer(i % 250) for i in rows]

        app = server.create_app(predict, lambda blob: blob[-1], on_arrival=lambda now: policy,
                                batch_size=4, pending_batches=2, detect=detect,
                                on_timing=lambda status, row: waits.append(row["queue"]) if status == 200 else None)
        async with TestClient(TestServer(app)) as client:
            b = app[server.BATCHER]
            enter = b.det.enter

            def watched(size, now):
                enter(size, now)
                peak["det"] = max(peak["det"], len(b.det.sizes))
                peak["flight"] = max(peak["flight"], len(b.inflight))

            b.det.enter = watched
            results = Counter()

            async def send(i):
                response = await client.post("/infer", data=b"\xff\xd8" + bytes([i % 250]),
                                             headers={"X-Request-Id": str(i)})
                results[response.status] += 1
                if response.status == 200:
                    body = await response.json()
                    self.assertEqual((body["request_id"], body["keypoints_2d"][0]), (str(i), [i % 250, 1]))

            tasks = []
            for i in range(400):
                tasks.append(asyncio.create_task(send(i)))
                await asyncio.sleep(.002)
            await asyncio.gather(*tasks)
            self.assertEqual(sum(results.values()), 400)
            self.assertEqual(set(results), {200, 503})
            self.assertEqual((len(b.det.sizes), len(b.pose.sizes), b.handoff, len(b.active), len(b.running)),
                             (0, 0, 0, 0, 0))
            waits.sort()
            return results, sizes, peak, waits[len(waits) // 2]

    async def test_saturated_arrivals_fill_batches_with_at_most_one_lined_up(self):
        results, sizes, peak, wait = await self.load(("late", 3), .03, .01)
        # 검출 한 번이 30ms이므로 0.8초 남짓 동안 배치 세 장짜리가 스무 번쯤 돈다.
        self.assertGreaterEqual(results[200], 45)
        self.assertGreaterEqual(sizes[3], sizes[1] + sizes[2])
        self.assertEqual(sizes[4], 0)
        # 도는 검출 뒤에는 한 배치까지만 세운다.
        self.assertEqual(peak["det"], 2)
        # 받은 요청이 배치에 들어가기까지 기다린 시간은 검출 한 번보다 짧다.
        self.assertLess(wait, 30)

    async def test_slower_pose_sets_the_pace_without_a_growing_line(self):
        results, sizes, peak, wait = await self.load(("late", 3), .01, .03)
        self.assertGreaterEqual(results[200], 45)
        self.assertGreaterEqual(sizes[3], sizes[1] + sizes[2])
        self.assertLessEqual(peak["det"], 2)
        self.assertEqual(peak["flight"], 3)
        # 관절 추론이 느려도 받은 요청은 관절 한 번보다 오래 기다리지 않고 배치에 들어간다.
        self.assertLess(wait, 30)

    async def test_single_picture_shares_keep_both_workers_busy(self):
        results, sizes, peak, wait = await self.load(("late", 1), .012, .006)
        # 검출 한 번이 12ms이므로 0.8초 남짓이면 예순 장 안팎이 돈다.
        self.assertGreaterEqual(results[200], 50)
        self.assertEqual(set(sizes), {1})
        self.assertEqual((peak["det"], peak["models"]), (2, 2))
        self.assertLess(wait, 12)


class SlowBodyTests(unittest.IsolatedAsyncioTestCase):
    async def test_decoding_left_behind_by_a_finished_request_does_not_hold_a_turn(self):
        gate = threading.Event()

        def decode(blob):
            if blob[-1] == 1:
                gate.wait(5)
            return blob[-1]

        app = server.create_app(lambda rows: [answer(i) for i in rows], decode, on_arrival=lambda now: ("late", 1),
                                batch_size=4, pending_batches=2, detect=list, timeout=.3)
        async with TestClient(TestServer(app)) as client:
            b = app[server.BATCHER]
            # 검출 한 번이 lead보다 길면 차지한 차례 하나로도 접수가 닫힌다.
            b.det.default = 2 * server.Late.START
            try:
                self.assertEqual((await client.post("/infer", data=b"\xff\xd8\x01", headers={"X-Request-Id": "1"})).status, 504)
                # 응답은 제한 시간으로 끝났고 디코딩만 아직 돌고 있다.
                self.assertEqual((len(b.active), len(b.detached_decodes)), (1, 1))
                b.det.cost.clear()
                self.assertEqual((await client.post("/infer", data=b"\xff\xd8\x02", headers={"X-Request-Id": "2"})).status, 200)
            finally:
                gate.set()

    async def test_connections_that_never_send_their_body_do_not_block_the_only_place(self):
        app = server.create_app(lambda rows: [answer(i) for i in rows], lambda blob: blob[-1],
                                on_arrival=lambda now: ("late", 1), batch_size=4, pending_batches=2, detect=list)
        async with TestClient(TestServer(app)) as client:
            b, writers = app[server.BATCHER], []
            for i in range(4):
                _, writer = await asyncio.open_connection(client.host, client.port)
                writers.append(writer)
                writer.write(b"POST /infer HTTP/1.1\r\nHost: test\r\nX-Request-Id: slow\r\n"
                             b"Content-Length: 1000\r\n\r\n\xff\xd8")
                await writer.drain()
                for _ in range(200):
                    if len(b.arriving) > i:
                        break
                    await asyncio.sleep(.005)
                self.assertEqual((len(b.arriving), len(b.active)), (i + 1, i + 1))
                # 기다려 줄 시간이 지나면 멈춘 연결이 몇 개든 다른 요청을 받는다.
                await asyncio.sleep(b.late.lead * b.late.PATIENCE + .02)
                response = await asyncio.wait_for(client.post("/infer", data=b"\xff\xd8\x07",
                                                              headers={"X-Request-Id": "ok"}), 2)
                self.assertEqual(response.status, 200)
            for writer in writers:
                writer.close()
            for _ in range(200):
                if not b.active:
                    break
                await asyncio.sleep(.005)
            # 끊긴 연결은 기록에도 남지 않는다.
            self.assertEqual((len(b.arriving), len(b.active), b.preparing), (0, 0, 0))

    async def test_connection_stuck_before_the_rush_does_not_block_it(self):
        state = dict(mode=(2, 0))
        app = server.create_app(lambda rows: [answer(i) for i in rows], lambda blob: blob[-1],
                                on_arrival=lambda now: state["mode"], batch_size=4, pending_batches=2, detect=list)
        async with TestClient(TestServer(app)) as client:
            b = app[server.BATCHER]
            _, writer = await asyncio.open_connection(client.host, client.port)
            writer.write(b"POST /infer HTTP/1.1\r\nHost: test\r\nX-Request-Id: slow\r\n"
                         b"Content-Length: 1000\r\n\r\n\xff\xd8")
            await writer.drain()
            for _ in range(200):
                if b.active:
                    break
                await asyncio.sleep(.005)
            self.assertEqual(len(b.active), 1)
            await asyncio.sleep(server.Late.START * server.Late.PATIENCE + .02)
            # 평시에 받은 요청도 받은 때부터 센다. 혼잡으로 바뀐 때부터 세거나 아예 세지 않으면 여기서 거절한다.
            state["mode"] = ("late", 1)
            for i in range(3):
                response = await asyncio.wait_for(client.post("/infer", data=b"\xff\xd8\x07",
                                                              headers={"X-Request-Id": "ok"}), 2)
                self.assertEqual(response.status, 200)
            writer.close()
            for _ in range(200):
                if not b.active:
                    break
                await asyncio.sleep(.005)
            self.assertEqual((len(b.arriving), len(b.active), b.preparing), (0, 0, 0))


class LateChurnTests(unittest.IsolatedAsyncioTestCase):
    async def test_changing_policies_and_dropped_clients_leave_nothing_stuck(self):
        """접수 방식이 수시로 바뀌고 요청이 중간에 끊겨도 작업자가 멈추지 않고, 끝나면 남은 상태가 없다."""
        modes = [("late", 3), (2, 0), ("late", 1), ("late", 2), (1, 0), ("late", 4)]
        state = dict(mode=modes[0])
        running = []

        def detect(rows):
            running.append("det")
            time.sleep(.003)
            running.remove("det")
            return list(rows)

        def predict(rows):
            running.append("pose")
            time.sleep(.001)
            running.remove("pose")
            return [answer(i % 250) for i in rows]

        app = server.create_app(predict, lambda blob: int.from_bytes(blob[2:], "big"),
                                on_arrival=lambda now: state["mode"], batch_size=4, pending_batches=2, detect=detect)
        async with TestClient(TestServer(app)) as client:
            b = app[server.BATCHER]
            results = Counter()

            async def send(i):
                call = client.post("/infer", data=b"\xff\xd8" + i.to_bytes(2, "big"),
                                   headers={"X-Request-Id": str(i)})
                try:
                    # 일곱 건에 한 건은 답을 기다리지 않고 끊는다.
                    response = await asyncio.wait_for(call, .004 if i % 7 == 0 else 5)
                except asyncio.TimeoutError:
                    results["dropped"] += 1
                    return
                results[response.status] += 1
                if response.status == 200:
                    body = await response.json()
                    self.assertEqual((body["request_id"], body["keypoints_2d"][0]), (str(i), [i % 250, 1]))

            tasks = []
            for i in range(1, 1201):
                if i % 40 == 0:
                    state["mode"] = modes[i // 40 % len(modes)]
                tasks.append(asyncio.create_task(send(i)))
                await asyncio.sleep(.0008)
            await asyncio.wait_for(asyncio.gather(*tasks), 20)
            self.assertEqual(sum(results.values()), 1200)
            self.assertLessEqual(set(results), {200, 503, "dropped"})
            self.assertGreater(results[200], 100)
            for _ in range(400):
                if not (b.inflight or b.active or b.preparing):
                    break
                await asyncio.sleep(.005)
            self.assertEqual((len(b.det.sizes), len(b.pose.sizes), b.handoff, len(b.inflight), len(b.active),
                              len(b.running), b.preparing, b.queue.qsize(), len(b.arriving)), (0,) * 9)
            self.assertEqual((b.errors, b.stats["batch_errors"], b.worker.done(), running), (0, 0, False, []))
            # 어느 방식으로 끝났든 다음 요청은 바로 처리된다.
            for mode in (("late", 3), (2, 0)):
                state["mode"] = mode
                response = await asyncio.wait_for(client.post("/infer", data=b"\xff\xd8\x00\x05",
                                                              headers={"X-Request-Id": "last"}), 5)
                self.assertEqual(response.status, 200)
            self.assertEqual((await client.get("/health")).status, 200)


if __name__ == "__main__":
    unittest.main()
