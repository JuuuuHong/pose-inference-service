"""가중치 없이 직접 추론 원본, 보류 분할, 재검사 근거와 회복·회귀 집계를 검증한다."""
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import peak_review as review


MANIFEST = dict(count=1000, seed=233, onnx=False, suite="peaks", files={})
STATE = review.suite.identity(MANIFEST, False)
ANSWER = dict(k2=[[0, 0]] * 133, k3=[[0, 0, 0]] * 133)
TOL = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25.)
DEFAULT = [.912345678, .9, .1, 0., 0., 0., 0., 0., 0.]


def _record(rule, rows, wrong):
    name = "peak-" + rule
    key, task = next(review.suite.tests(name))
    task = dict(task, n=len(rows))
    counts = Counter(review.focus.sizes_for(task, {}))
    selected = sum(review.peak_policy.decision(rule, row) for row in rows)
    placement, replays = {}, {}
    for precision, sizes in (("fp16", [1, 2, 3, 4]), ("fp32", [1])):
        fast = precision == "fp16"
        placement[precision] = dict(direct=True, batch_pixels=True, half=fast, folded=7,
                                    converted_bytes=100 if fast else 0,
                                    signals=list(review.peak_policy.SIGNALS) if fast else [],
                                    captured_batches=dict(det=sizes, pose=sizes))
        for stage in ("det", "pose"):
            replays[precision + "-" + stage] = {str(n): counts[n] if fast else selected for n in sizes}
    execution = dict(rule=rule, images=len(rows), completed=len(rows), failures=0, selected=selected,
                     recomputed=selected, graph_replays=replays, batches={str(k): n for k, n in counts.items()})
    observed = dict(execution=execution, placement=placement, startup_s=4., peak_allocated_mib=1000.)
    runtime = dict(device="NVIDIA L4", torch="2.1.2+cu121", cuda="12.1", tf32_override="0",
                   architecture="x86_64", cudnn=8902)
    # 3.5px와 25mm는 모두 등호를 포함한다. 3D는 한 점에 오차를 모아 누적 반올림을 피한다.
    predictions = [[[[3.500001 if i in wrong else 3.5, 0]] * 133,
                    [[0, 0, 3.325]] + [[0, 0, 0]] * 132] for i in range(len(rows))]
    data = dict(predictions=predictions, features=rows, model_ms=[1.] * sum(counts.values()),
                decode_ms=[0.] * sum(counts.values()))
    return dict(state=STATE, key=key, task=task, config=review.suite.configurations()[name],
                observed=observed, runtime=runtime, data=data)


class PeakReviewTests(unittest.TestCase):
    def test_axis_coverage_excludes_conflicted_changed_or_late_rows(self):
        rows = [[.9, .9, .1, .25, .2, .5, .3, 1., .5] for _ in range(7)]
        ids = set(range(len(rows)))
        control = review._Run(rows, set(), {0, 2, 3}, set(), ["a"] * 7)
        first = review._Run(rows, {0, 1, 2, 3, 5}, {1}, {3}, ["b"] * 7)
        changed = [r.copy() for r in rows]
        changed[4][0] += .001
        second = review._Run(changed, {0, 2, 4}, set(), set(), ["b", "b", "c", "b", "b", "b", "b"])
        proof = review._axis_coverage(dict(off=control, low=first, broad=second), ids)
        self.assertEqual(proof, dict(mode="overlap_only", selected=7, covered=3, unknown=4,
                                     conflicting_coordinates=1, selected_off_wrong=3, covered_off_wrong=1,
                                     recovered=1, regressed=1))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        review.sweep.save(self.folder / "state.gz", STATE)
        original = [self.folder / f"private-{i:04d}.jpg" for i in range(1000)]
        shuffled = original.copy()
        random.Random(233).shuffle(shuffled)
        self.items = [(p, ANSWER) for p in shuffled]
        random.Random(4191).shuffle(original)
        positions = {path: i for i, path in enumerate(shuffled)}
        self.holdout = [positions[p] for p in original[800:]]
        self.other = [positions[p] for p in original[:800]]
        for context in (patch.object(review.bundle, "verify", return_value=MANIFEST),
                        patch.object(review.bundle, "_items", return_value=(self.items, TOL))):
            context.start()
            self.addCleanup(context.stop)

    def save(self, record):
        path = self.folder / (record["key"] + ".json.gz")
        review.sweep.save(path, record)
        return path

    def test_full_direct_rescore_boundaries_drift_and_holdout(self):
        self.assertEqual(review._holdout(self.items), set(self.holdout))
        a, b, c, d, e = self.holdout[:5]
        x, y = self.other[:2]
        for rule in review.peak_policy.RULES:
            rows = [DEFAULT.copy() for _ in self.items]
            rows[a][0] = .350000001
            rows[b][3:] = [1.75, 0., 1.75, 0., 1.75, 0.]
            rows[c][0] = rows[x][0] = .35
            wrong = {a, b, d, x, y}
            if rule == "balanced":
                rows[a][0] = .35
                rows[e][1:3] = [.8, .2]
                wrong = {b, c, e, y}
            record = _record(rule, rows, wrong)
            record["data"]["model_ms"][:2] = [10000., 10000.001]
            self.save(record)
        # 대조 대상이 아닌 HTTP 파일에는 접근하지 않아야 한다.
        key = next(k for k, t in review.suite.tasks().items() if t["kind"] == "http")
        (self.folder / (key + ".json.gz")).write_bytes(b"ignored")
        result = review.collect(self.folder, self.folder)
        self.assertTrue(result["complete"])
        self.assertEqual(result["checked"], 8)
        full, hold = result["all"], result["holdout"]
        self.assertEqual((full["n"], full["off_wrong"], full["common_wrong_all"]), (1000, 5, 2))
        self.assertEqual((hold["n"], hold["off_wrong"], hold["common_wrong_all"]), (200, 3, 1))
        off = full["rules"]["off"]
        self.assertEqual((off["selected"], off["wrong"], off["missed_off_wrong"]), (0, 5, 5))
        row = full["rules"]["balanced"]
        expected = dict(selected=4, selected_off_wrong=3, missed_off_wrong=2, selected_off_correct=1,
                        recovered=3, regressed=2, recovered_selected=2, regressed_selected=1,
                        recovered_unselected=1, regressed_unselected=1, common_wrong=2, selected_still_wrong=1,
                        wrong=4, correct=996, timeouts=4, net_gain=1, changed_rows=2, changed_values=3,
                        changed_decisions=1)
        self.assertEqual({key: row[key] for key in expected}, expected)
        self.assertEqual({k: v for k, v in row["changed_by_feature"].items() if v},
                         dict(tenth=1, first=1, second=1))
        hold_row = hold["rules"]["balanced"]
        self.assertEqual((hold_row["wrong"], hold_row["recovered"], hold_row["regressed"]), (3, 2, 2))
        self.assertEqual((hold_row["selected"], hold_row["missed_off_wrong"]), (3, 1))
        self.assertEqual(hold_row["timeouts"], len(set(range(4, 8)) & set(self.holdout)))
        encoded = json.dumps(result, allow_nan=False)
        for raw in ("private-", ".jpg", "predictions", "features", "0.912345678", "3.500001"):
            self.assertNotIn(raw, encoded)

    def test_partial_missing_or_extra_direct_records(self):
        self.save(_record("balanced", [DEFAULT] * 1000, set()))
        with self.assertRaises(ValueError):
            review.collect(self.folder, self.folder, partial=True)
        self.save(_record("off", [DEFAULT] * 1000, set()))
        with self.assertRaises(ValueError):
            review.collect(self.folder, self.folder)
        result = review.collect(self.folder, self.folder, partial=True)
        self.assertFalse(result["complete"])
        self.assertEqual(result["checked"], 2)
        self.assertEqual(len(result["missing_rules"]), 6)
        self.assertEqual(result["all"]["rules"]["balanced"]["wrong"], 0)
        (self.folder / "extra.json.gz").write_bytes(b"extra")
        with self.assertRaises(ValueError):
            review.collect(self.folder, self.folder, partial=True)

    def test_reject_feature_count_policy_replay_coordinate_and_time_damage(self):
        packet = _record("balanced", [[.35, *DEFAULT[1:]], DEFAULT, DEFAULT, DEFAULT], {0})
        baseline = review._score(packet, packet["task"], [ANSWER] * 4, TOL)
        self.assertEqual((baseline.wrong, baseline.selected), ({0}, {0}))
        for *path, value in [
                ("data", "features", 0, 0, .35001), ("data", "features", 0, 3, 1.),
                ("data", "features", 0, 2, 2.), ("data", "features", 0, 5, float("inf")),
                ("data", "features", 1, None), ("data", "features", [DEFAULT]),
                ("observed", "execution", "recomputed", 0), ("observed", "execution", "rule", "off"),
                ("observed", "execution", "graph_replays", "fp32-pose", "1", 2),
                ("observed", "placement", "fp16", "signals", []),
                ("data", "predictions", 1, [[0], [0]]), ("data", "predictions", 1, 1, 0, 2, float("nan")),
                ("data", "model_ms", []), ("data", "decode_ms", [-1])]:
            with self.subTest(path=path):
                record = deepcopy(packet)
                node = record
                for item in path[:-1]:
                    node = node[item]
                node[path[-1]] = value
                with self.assertRaises(ValueError):
                    review._score(record, record["task"], [ANSWER] * 4, TOL)

    def test_reject_duplicate_sources_corrupt_gzip_duplicate_fields_and_symlinks(self):
        with self.assertRaises(ValueError):
            review._holdout(self.items[:-1] + self.items[:1])
        bad = self.folder / "corrupt.gz"
        for payload in (b"broken", gzip.compress(b'{"a":0,"a":1}'), gzip.compress(b"{}")[:-2]):
            bad.write_bytes(payload)
            with self.assertRaises(ValueError):
                review._read(bad)
        link = self.folder / "link.gz"
        link.symlink_to(self.folder / "state.gz")
        with self.assertRaises(ValueError):
            review._read(link)

    def test_reject_other_run_or_different_environment(self):
        for rule in ("off", "balanced"):
            self.save(_record(rule, [DEFAULT] * 1000, set()))
        changed = _record("balanced", [DEFAULT] * 1000, set())
        changed["runtime"]["cudnn"] += 1
        self.save(changed)
        with patch.object(review, "_score") as score:
            with self.assertRaises(ValueError):
                review.collect(self.folder, self.folder, partial=True)
            score.assert_called_once()
        review.sweep.save(self.folder / "state.gz", dict(STATE, mode="rehearsal"))
        with self.assertRaises(ValueError):
            review.collect(self.folder, self.folder, partial=True)


if __name__ == "__main__":
    unittest.main()
