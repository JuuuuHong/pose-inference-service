"""정상 속도, 유입 급증, 회복 및 전환 중 배치 보존을 검사한다."""
from copy import deepcopy
from threading import Thread
import unittest

from request_rate import Routes, verify


class RateTest(unittest.TestCase):
    def setUp(self):
        self.r = Routes("margin", "off")

    def push(self, start, n, rate):
        for i in range(n):
            self.r.arrival(start + i / rate)

    def test_transition(self):
        for start, rate in ((0, 21), (10, 24), (20, 21)):
            self.push(start, 10 * rate, rate)
            self.assertEqual(self.r.choose(4), "margin")
            self.r.complete(4, 1)
        summary = self.r.report()
        self.assertEqual((summary["entered"], summary["left"]), (0, 0))
        verify(summary, "margin", "off", arrivals=660, sizes=[4] * 3, repeated=3)

    def test_flood(self):
        self.push(0, 2090, 209)
        self.assertEqual(self.r.choose(3), "off")
        self.r.complete(3, 0)
        self.push(10, 7500, 750)
        self.assertEqual(self.r.choose(4), "off")
        self.r.complete(4, 0)
        self.push(20, 2, 2)
        self.assertEqual(self.r.choose(1), "margin")
        self.r.complete(1, 1)
        self.assertEqual((self.r.report()["entered"], self.r.report()["left"]), (1, 1))
        verify(self.r.report(), "margin", "off", arrivals=9592, sizes=(3, 4, 1), repeated=1)

    def test_cross_thread(self):
        self.assertEqual(self.r.choose(4), "margin")
        writer = Thread(target=self.push, args=(0, 200, 500))
        writer.start()
        writer.join()
        for action in (self.r.reset, self.r.report, lambda: self.r.choose(4)):
            with self.assertRaises(RuntimeError):
                action()
        self.r.complete(4, 2)
        self.assertEqual(self.r.choose(3), "off")
        self.r.arrival(1)
        self.r.complete(3, 0)
        summary = self.r.report()
        self.assertEqual(summary["modes"]["normal"], dict(batches=1, images=4, repeated=2))
        self.assertEqual(summary["modes"]["busy"], dict(batches=1, images=3, repeated=0))
        verify(summary, "margin", "off", arrivals=201, sizes=(4, 3), repeated=2)
        self.r.reset()
        self.assertEqual(self.r.report()["arrivals"], 0)
        self.assertEqual(summary["arrivals"], 201)

    def test_sparse_after_burst(self):
        self.push(0, 10, 100)
        for t in (.211, .4, .58):
            self.r.arrival(t)
            self.assertEqual(self.r.report()["final"], "busy")
        self.r.arrival(.61)
        self.assertEqual(self.r.report()["final"], "normal")
        self.push(.611, 9, 500)
        self.assertEqual(self.r.report()["entered"], 2)
        verify(self.r.report(), "margin", "off", arrivals=23, sizes=(), repeated=0)

    def test_bad_inputs(self):
        for x in (None, True, float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                self.r.arrival(x)
        self.r.arrival(1)
        with self.assertRaises(ValueError):
            self.r.arrival(.9)
        for x in (False, 33, -1, 0):
            with self.assertRaises(ValueError):
                self.r.choose(x)
        with self.assertRaises(ValueError):
            self.r.complete(1, 0)
        self.r.choose(2)
        for args in ((2, True), (1, 0), (2, 3)):
            with self.assertRaises(ValueError):
                self.r.complete(*args)
        self.r.abort()
        self.r.reset()
        self.push(0, 20, 750)
        self.r.choose(4)
        with self.assertRaises(ValueError):
            self.r.complete(4, 1)

    def test_inconsistent_totals(self):
        self.push(0, 20, 750)
        self.r.choose(4)
        self.r.complete(4, 0)
        original = self.r.report()
        for key, value in (("entered", True), ("left", 2), ("rules", {}), ("arrivals", 18),
                           ("final", "normal"), ("modes", {})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(dict(original, **{key: value}), "margin", "off", arrivals=20, sizes=(4,), repeated=0)
        for key in ("batches", "images", "repeated"):
            broken = deepcopy(original)
            broken["modes"]["busy"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(broken, "margin", "off", arrivals=20, sizes=(4,), repeated=0)

    def test_quiet_direct(self):
        self.assertEqual(self.r.choose(2), "margin")
        self.r.complete(2, 1)
        verify(self.r.report(), "margin", "off", arrivals=0, sizes=[2], repeated=1)


if __name__ == "__main__":
    unittest.main()
