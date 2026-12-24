"""측정 실행 없이 시간 모형·순서·현재 채점기에 필요한 검사 묶음을 대조한다."""
import json
import unittest

import l4_plan as plan
import l4_score
import l4_sweep as sweep
import plan_review as review


def ideal_rows(jobs):
    """모두 성공할 때의 검사 조합만 채점기와 대조하는 메모리 안의 단위 시험 자료."""
    rows = {}
    for job in jobs:
        t = job.task
        row = dict(t)
        if t["kind"] in ("screen", "validation"):
            row.update(correct=t["n"], accuracy=1, wrong=0, timeouts=0)
        if t["kind"] == "http":
            n = t["seconds"] * t["rps"]
            row.update(planned=n, sent=n, judged=n, correct=n, failed=0, wrong=0, http_503=0,
                       timeouts=0, success_rate=1, accuracy=1, schedule_ok=True,
                       ok_ms=[1], p50_ms=1, p95_ms=1, p99_ms=1)
        if t["kind"] == "transition":
            row["stages"] = [dict(stage=k, planned=r*s, correct=r*s, schedule_ok=True)
                             for k, (r, s) in zip(("before", "loss", "return"), plan.TRANSITION)]
        rows[job.key] = row
    return rows


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(review.PILOT.read_text())
        cls.cases = {a: review.build_groups(cls.raw, a) for a in review.CASES}
        cls.groups = cls.cases[review.Assumptions()]

    def test_pending_initial_plan_and_order(self):
        empty = review.OUT / "빈-계획"
        self.assertFalse(empty.exists())
        for scope in ("full", "native", "dynamic", "fixed", "ranked"):
            manifest = dict(onnx=scope != "native")
            if scope in ("dynamic", "fixed", "ranked"):
                manifest["suite"] = scope
            pending = sweep.pending_groups(empty, sweep.state_for(manifest, False))
            names = review.scopes(self.groups)[scope]
            self.assertEqual(list(pending), names)
            self.assertEqual(review.weights({n: self.groups[n] for n in names}),
                             {n: sweep.workload(n, ts, False) for n, ts in pending.items()})
            for name in names:
                self.assertEqual([j.task for j in self.groups[name]], pending[name])
            if scope in ("dynamic", "fixed", "ranked"):
                self.assertEqual(names[:2], [plan.ADAPTIVE, "core"])
                self.assertEqual(sum(len(pending[n]) for n in names), 238)
            self.assertEqual(set(names).intersection(plan.RANKED), set(plan.RANKED) if scope == "ranked" else set())

    def test_complete_plan_and_http_deadlines(self):
        inventory = review.inventory(review.trimmed(self.groups, "full"))
        self.assertEqual(inventory["count"], 306)
        self.assertEqual(inventory["kinds"], dict(screen=105, validation=13, http=174, transition=14))
        self.assertEqual((inventory["bundles"], inventory["requests"]), (188, 68748))
        self.assertEqual(review.RESPONSE_LIMIT, l4_score.TIMEOUT_SEC)
        self.assertAlmostEqual(inventory["last_send_sum_s"], 734.18567259057)
        self.assertAlmostEqual(inventory["all_last_responses_at_timeout_s"], 2614.18567259057)
        self.assertGreater(inventory["all_last_responses_at_timeout_s"], sweep.MAX_SECONDS)
        for jobs in self.groups.values():
            for j in jobs:
                if "policy" in j.task:
                    self.assertGreaterEqual(j.work, sweep.last_send(j.task))
                    self.assertLessEqual(j.work, sweep.last_send(j.task) + review.RESPONSE_LIMIT)

    def test_policy_coverage_matches_rank(self):
        for mode in (*review.SUITES, "b4", "short_two", "compact", "two_ort"):
            groups = review.trimmed(self.groups, mode)
            jobs = [j for group in groups.values() for j in group]
            stats = review.structure(jobs)
            ranked = l4_score.rank(ideal_rows(jobs))
            self.assertEqual(len(ranked), stats["ranked_sets"])
            self.assertEqual(sum(not x["blocked_by"] for x in ranked), stats["transition_sets"])
        self.assertEqual(review.structure(self.groups["core"])["transition_sets"], 1)

    def test_measured_and_interpolated_batches(self):
        p = review.pilot_summary(self.raw)
        self.assertEqual((p["rows"], p["groups"], p["images_per_row"]), (35, 7, 64))
        self.assertAlmostEqual(p["seconds"], p["timed_s"] + p["residual_per_group_s"] * 7)
        rows = {j.task["batch"]: j for j in self.groups[plan.ADAPTIVE] if j.task["kind"] == "validation"}
        for b in (1, 2, 4, 8):
            precision = "fp32" if b <= 2 else "fp16"
            self.assertAlmostEqual(rows[b].work, p["direct_ms"][precision][b] / b)
        fp16 = p["direct_ms"]["fp16"]
        self.assertAlmostEqual(rows[3].work, (333 * (fp16[2]+fp16[4]) / 2 + fp16[1]) / 1000)
        self.assertAlmostEqual(rows[3].last_batch_s, fp16[1] / 1000)
        first = self.groups[plan.ADAPTIVE][0]
        self.assertAlmostEqual(first.batch_s, fp16[1] / 1000)

    def test_early_admission_bound(self):
        fp16 = review.pilot_summary(self.raw)["direct_ms"]["fp16"]
        cases = review.arrival_bound(750, 2, 8, fp16[1])
        self.assertEqual(cases["rejects_before_first"], 58)
        self.assertAlmostEqual(cases["first_completion_limit_ms"], 8 / .75)
        self.assertGreater(cases["min_rps_by_last_send"], 746)
        self.assertGreater(cases["min_rps_by_timeout"], 125)
        self.assertEqual(review.arrival_bound(100, 2, 8, 80)["rejects_before_first"], 0)
        self.assertEqual(review.arrival_bound(100, 2, 8, 80.1)["rejects_before_first"], 1)

    def test_cutoffs(self):
        first = review.Job("a", dict(kind="validation"), 0, 3, 0, 1, 1)
        self.assertEqual(review.consume([first], 3, 0), (2, 0))
        self.assertEqual(review.consume([first], 3.5, 0), (3, 1))
        transition = review.Job("b", dict(kind="transition"), 0, 30.25, 0)
        self.assertEqual(review.consume([transition], 29, 0), (0, 0))
        self.assertEqual(review.consume([transition], 31, 0), (30, 0))
        self.assertEqual(review.consume([transition], 32, 0), (30.25, 1))
        self.assertEqual(review.consume([first, transition], 32, 0), (3, 1))

    def test_time_shares_and_early_return(self):
        a = review.Assumptions()
        names = review.scopes(self.groups)["full"]
        r = review.evaluate(self.groups, names, a)
        core = r["groups"]["core"]
        loads = review.weights(review.trimmed(self.groups, "full"))
        self.assertAlmostEqual(core["cap_s"], sweep.time_share("core", loads, 1800))
        self.assertGreater(core["demand_s"], core["cap_s"])
        self.assertFalse(r["all_scheduled_saved"])
        self.assertGreater(r["unused_s"], 0)
        self.assertEqual(r["groups"]["cuda"]["next_missing"], "transition-cuda-q1-split")
        self.assertAlmostEqual(r["groups"]["trt-fp16"]["start_s"],
                               core["elapsed_s"] + r["groups"]["cuda"]["elapsed_s"])
        self.assertAlmostEqual(r["elapsed_s"] + r["unused_s"], 1800)
        self.assertEqual(review.evaluate(self.groups, names, a, budget=1)["count"], 0)

    def test_order_search_including_reduced_core(self):
        dynamic = review.order_review(self.cases, "dynamic")
        self.assertEqual(dynamic["orders_tested"], 24)
        self.assertEqual(dynamic["order"], (plan.ADAPTIVE, "core", "cuda", "trt-fp16"))
        self.assertTrue(all(x["count"] == 238 for x in dynamic["runs"].values()))
        self.assertGreater(min(dynamic["min_cap_slack_s"].values()), 30)
        b4 = review.order_review(self.cases, "b4")
        self.assertEqual(b4["inventory"]["count"], 240)
        self.assertEqual(b4["orders_tested"], 720)
        self.assertFalse(b4["runs"]["준비 지연"]["all_scheduled_saved"])
        # 고정 엔진의 부분 배치 패딩까지 포함하면 준비 지연 가정에서 총시간도 약 2.34초 초과한다.
        self.assertAlmostEqual(b4["runs"]["준비 지연"]["budget_margin_s"], -2.34, delta=.1)
        a = review.CASES[-1]
        front = review.scopes(self.cases[a])["dynamic_core_first"]
        interrupted = review.evaluate(self.cases[a], front, a)
        self.assertGreater(interrupted["budget_margin_s"], 0)
        self.assertFalse(interrupted["all_scheduled_saved"])
        two = review.order_review(self.cases, "short_two")
        self.assertEqual(two["inventory"]["count"], 166)
        self.assertEqual(two["inventory"]["transition_sets"], 14)
        self.assertTrue(all(x["all_scheduled_saved"] for x in two["runs"].values()))
        self.assertGreater(min(two["min_cap_slack_s"].values()), 15)

    def test_added_delay_threshold(self):
        a = review.CASES[-1]
        g = self.cases[a]
        orders = review.scopes(g)
        self.assertIsNone(review.tolerance(g, orders["full"], a))
        order = orders["dynamic"]
        loads = review.weights({n: g[n] for n in order})
        costs = {n: a.child_s + sum(j.demand for j in g[n]) for n in order}
        margin = review.tolerance(g, order, a)
        for n, extra in margin["one_group_extra_s"].items():
            adjusted = dict(costs)
            adjusted[n] += extra
            slack = review.min_slack(order, loads, adjusted, sweep.MAX_SECONDS - a.recovery_s)
            self.assertGreaterEqual(slack, 0)
            self.assertLess(slack, .00001)
        self.assertGreater(margin["per_http_bundle_extra_s"], 0)

    def test_ranked_order_preparation_and_limits(self):
        a = review.Assumptions()
        subset = review.trimmed(self.groups, "ranked")
        self.assertEqual(list(subset), [plan.ADAPTIVE, "core", "cuda-ranked", "trt-fp16-ranked"])
        stats = review.inventory(subset)
        self.assertEqual(stats["kinds"], dict(screen=81, validation=11, http=138, transition=8))
        self.assertEqual((stats["ranked_sets"], stats["transition_sets"]), (23, 8))
        result = review.evaluate(subset, list(subset), a)
        for name, assumed_setup in zip(plan.RANKED, (10, 80)):
            self.assertEqual([j.setup for j in subset[name]], [assumed_setup] + [0] * 25)
            details = result["groups"][name]
            self.assertAlmostEqual(details["startup_s"], assumed_setup)
            self.assertEqual(details["fixed_weight"], 129)
            self.assertEqual(details["child_deadline_s"] + 1, details["cutoff_s"])
            self.assertLessEqual(details["cap_s"], 600)
            self.assertEqual(sweep.time_share(name, {name: (129, 100)}, 1800), 600)
        self.assertGreater(result["groups"]["trt-fp16-ranked"]["cap_s"], 240)
        self.assertEqual(result["groups"]["cuda-ranked"]["requires"], "ort-ready")
        self.assertEqual(result["groups"]["trt-fp16-ranked"]["requires"], "trt-ready")
        selected = review.order_review(self.cases, "ranked")
        self.assertEqual(selected["order"], tuple(subset))
        self.assertEqual(selected["orders_tested"], 24)
        self.assertEqual(selected["complete_cases"], len(self.cases))

    def test_unpadded_ranked_and_fixed_shape(self):
        measured = review.af.measurements(self.raw)
        decode = measured["fp16_batch4_decode_ms"]
        for backend in ("cuda", "trt-fp16"):
            for pos in range(4):
                dynamic = self.groups[backend][pos]
                fixed = self.groups[backend+"-fixed"][pos]
                ranked = self.groups[backend+"-ranked"][pos]
                self.assertEqual(dynamic.batch_s, ranked.batch_s)
                padded_ms = measured["ms"]["fp16"][4] - (3-pos) * decode
                self.assertAlmostEqual(fixed.batch_s, padded_ms / 1000)
                self.assertGreaterEqual(fixed.batch_s, ranked.batch_s)

    def test_setup_failure_never_completes(self):
        names = review.scopes(self.groups)["ranked"]
        cases = review.install_failures(self.groups, names, review.Assumptions())
        self.assertEqual(cases["cuda_only"]["saved"], 212)
        self.assertEqual(cases["cuda_only"]["skipped"], ["trt-fp16-ranked"])
        self.assertEqual(cases["torch_only"]["saved"], 186)
        self.assertEqual(cases["torch_only"]["skipped"], list(plan.RANKED))
        self.assertFalse(any(case["all_scheduled_saved"] for case in cases.values()))

    def test_slow_engine_build_can_expire(self):
        a = review.CASES[-1]
        g = self.cases[a]
        names = review.scopes(g)["ranked"]
        stress = review.startup_sensitivity(g, names, a)
        cuda, trt = (stress[n] for n in plan.RANKED)
        self.assertEqual((cuda["assumed_s"], trt["assumed_s"]), (20, 160))
        self.assertAlmostEqual(cuda["guarded_limit_s"], 58.06, delta=.02)
        self.assertAlmostEqual(trt["guarded_limit_s"], 242.16, delta=.02)
        self.assertTrue(trt["tested_s"][240]["all_scheduled_saved"])
        self.assertFalse(trt["tested_s"][300]["all_scheduled_saved"])
        self.assertFalse(cuda["tested_s"][60]["all_scheduled_saved"])
        self.assertEqual(g["trt-fp16-ranked"][0].setup, 160)

    def test_wall_windows_and_prefix_budget(self):
        a = review.CASES[-1]
        groups = self.cases[a]
        names = review.scopes(groups)["ranked"]
        timeline = review.wall_windows(groups, names, a)
        self.assertEqual([r["count"] for r in timeline["prefix"].values()], [20, 186, 212, 238])
        self.assertEqual([r["transition_sets"] for r in timeline["prefix"].values()], [1, 2, 5, 8])
        self.assertEqual(timeline["guarded_minimum_s"], 1748)
        self.assertEqual(timeline["outside_allowance_s"], {35: 352, 40: 652, 45: 952})
        self.assertEqual(timeline["available_by_minutes"][45][5], sweep.MAX_SECONDS)
        self.assertFalse(timeline["checkpoints"][1500]["all_scheduled_saved"])
        self.assertTrue(timeline["checkpoints"][1800]["all_scheduled_saved"])
        for suite in review.SUITES:
            order = review.scopes(groups)[suite]
            budget = review.minimum_seconds(groups, order, a)
            if suite == "full":
                self.assertIsNone(budget)
            else:
                self.assertIsNotNone(review.tolerance(groups, order, a, budget))
                self.assertIsNone(review.tolerance(groups, order, a, budget-1))
                self.assertTrue(review.evaluate(groups, order, a, budget)["all_scheduled_saved"])
        for seconds in (0, -1, 2100, 2700, 1600.5):
            with self.assertRaises(ValueError):
                review.evaluate(groups, names, a, seconds)


if __name__ == "__main__":
    unittest.main()
