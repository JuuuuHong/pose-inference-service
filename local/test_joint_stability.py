"""관절 후보 요약과 오답 확률 계산을 작은 합성 입력으로 검사한다."""
import sys
import unittest
from importlib.util import find_spec
from math import erf, sqrt
from pathlib import Path

AVAILABLE = find_spec("torch") is not None and find_spec("numpy") is not None
if AVAILABLE:
    import numpy as np
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import joint_stability as js

CFG = dict(z_range=2.1744869, root_z=5.14388)


def axes(batch=1):
    """관절마다 봉우리 하나만 있는 분포. 평평한 구간이 없도록 아주 완만한 기울기를 깐다."""
    result = []
    for size in (576, 768, 576):
        x = torch.arange(size).float()
        one = torch.exp(-((x - size // 2) / 6) ** 2) - 1e-6 * (x - size // 2).abs()
        result.append(one.expand(batch, 133, size).clone())
    return result


def by_axis(fields):
    """candidates와 같은 값을 축마다 따로 구하는 단순한 계산."""
    rows = []
    for axis in fields:
        best, first = axis.max(dim=-1)
        left = torch.cat((axis[..., :1] - 1, axis[..., :-1]), dim=-1)
        right = torch.cat((axis[..., 1:], axis[..., -1:] - 1), dim=-1)
        far = (torch.arange(axis.shape[-1]) - first[..., None]).abs() > js.FAR
        other, second = axis.masked_fill(~((axis > left) & (axis >= right) & far), -torch.inf).max(dim=-1)
        found = torch.isfinite(other)
        rows.append(torch.stack((torch.where(found, best - other, torch.inf).float(),
                                 torch.where(found, (first - second).abs(), 0).float(), first.float()), dim=-1))
    return torch.stack(rows, dim=2)


def bump(axis, photo, joint, where, height):
    x = torch.arange(axis.shape[-1]).float()
    axis[photo, joint] += height * torch.exp(-((x - where) / 6) ** 2)


@unittest.skipUnless(AVAILABLE, "torch와 numpy가 필요합니다.")
class Candidates(unittest.TestCase):
    def test_single_peak_has_no_rival(self):
        found = js.candidates(torch, axes(2)).numpy()
        self.assertEqual(found.shape, (2, 133, 3, 3))
        self.assertTrue(np.isinf(found[..., 0]).all() and (found[..., 1] == 0).all())
        self.assertEqual(found[0, 0, :, 2].tolist(), [288, 384, 288])

    def test_far_rival_and_near_rival(self):
        x, y, z = axes()
        bump(x, 0, 5, 100, .999)          # 188칸 떨어진 거의 같은 높이의 후보
        bump(y, 0, 5, 384 + 15, .9)        # 20칸 안쪽의 후보는 세지 않는다
        bump(z, 0, 7, 500, .5)
        found = js.candidates(torch, (x, y, z)).numpy()
        self.assertAlmostEqual(found[0, 5, 0, 0], .001, places=3)
        self.assertEqual(found[0, 5, 0, 1:].tolist(), [188, 288])
        self.assertTrue(np.isinf(found[0, 5, 1, 0]))
        self.assertAlmostEqual(found[0, 7, 2, 0], .5, places=2)
        self.assertEqual(found[0, 7, 2, 1], 212)

    def test_matches_plain_loop(self):
        torch.manual_seed(7)
        fields = [torch.rand(2, 133, size) for size in (576, 768, 576)]
        found = js.candidates(torch, fields).numpy()
        for axis, field in enumerate(fields):
            for photo in range(2):
                for joint in (0, 17, 132):
                    row = field[photo, joint].numpy()
                    first = int(row.argmax())
                    peaks = [k for k in range(len(row)) if abs(k - first) > js.FAR
                             and (k == 0 or row[k] > row[k - 1]) and (k == len(row) - 1 or row[k] >= row[k + 1])]
                    best = max(peaks, key=lambda k: (row[k], -k))
                    self.assertAlmostEqual(found[photo, joint, axis, 0], row[first] - row[best], places=6)
                    self.assertEqual(found[photo, joint, axis, 1:].tolist(), [abs(first - best), first])

    def test_rejects_other_shapes(self):
        for fields in (axes()[:2], [torch.zeros(1, 133, 576)] * 3):
            with self.assertRaises(ValueError):
                js.candidates(torch, fields)

    def test_all_axes_at_once_gives_identical_values(self):
        torch.manual_seed(11)
        cases = [axes(3), [torch.rand(4, 133, size) for size in (576, 768, 576)],
                 [torch.randn(1, 133, size) * 5 for size in (576, 768, 576)],
                 # 같은 값이 이어지는 평평한 구간과 양 끝의 봉우리
                 [torch.randint(0, 3, (2, 133, size)).float() for size in (576, 768, 576)]]
        edge = axes(2)
        for axis in edge:
            axis[0, 3, 0] = axis[0, 3].max() - 1e-4      # 첫 칸의 먼 후보
            axis[1, 9, -1] = axis[1, 9].max() - 1e-4     # 마지막 칸의 먼 후보
        cases.append(edge)
        for fields in cases:
            expected, actual = by_axis(fields), js.candidates(torch, fields)
            self.assertEqual((actual.shape, actual.dtype), (expected.shape, expected.dtype))
            self.assertTrue(torch.equal(actual, expected))
        found = js.candidates(torch, edge).numpy()
        self.assertEqual(found[0, 3, :, 1].tolist(), [288, 384, 288])
        self.assertEqual(found[1, 9, :, 1].tolist(), [287, 383, 287])


@unittest.skipUnless(AVAILABLE, "torch와 numpy가 필요합니다.")
class Probability(unittest.TestCase):
    def setUp(self):
        self.quiet = np.zeros((1, 133, 3, 3))
        self.quiet[..., 0] = np.inf
        self.quiet[..., 2] = 288
        self.box = np.array([[100., 50., 300., 450.]])

    def test_stable_photo_is_safe(self):
        self.assertLess(js.wrong_probability(self.quiet, self.box, CFG)[0], 1e-6)

    def test_many_coin_flips_are_unsafe(self):
        found = self.quiet.copy()
        found[0, :40, 0, 0], found[0, :40, 0, 1] = .00005, 300       # 관절 40개가 반반 확률로 300칸 이동
        self.assertGreater(js.wrong_probability(found, self.box, CFG)[0], .99)

    def test_one_distant_flip_follows_its_chance(self):
        found = self.quiet.copy()
        found[0, 3, 1, 0], found[0, 3, 1, 1] = .0003, 760            # y축 한 관절이 20% 확률로 거의 끝에서 끝으로
        box = np.array([[0., 0., 480., 640.]])                       # 자른 높이 800px → 791px 이동, 평균 5.9px
        chance = js.wrong_probability(found, box, CFG)[0]
        self.assertGreater(chance, .1)
        self.assertLess(chance, .4)
        found[0, 3, 1, 0] = .03                                      # 점수 차가 크면 거의 뒤집히지 않는다
        self.assertLess(js.wrong_probability(found, box, CFG)[0], .01)

    def test_depth_only_flips_count_in_3d(self):
        found = self.quiet.copy()
        found[0, :60, 2, 0], found[0, :60, 2, 1] = .0001, 250         # 깊이만 1.9m씩 흔들린다
        self.assertGreater(js.wrong_probability(found, self.box, CFG)[0], .99)

    @unittest.skipUnless(find_spec("cv2"), "좌표를 되돌리는 코드가 cv2를 함께 불러옵니다.")
    def test_distance_in_3d_follows_the_real_restoration(self):
        """세 축이 뒤집힐 때의 3D 이동 거리를 서비스가 쓰는 좌표 변환으로 구해 견준다. 2D 이동은 작아 3D로만 넘는다."""
        from native_cpu import restore_pose
        size = np.array([v[0] for v in js.crop_sizes(self.box)])
        first, jump, chance = np.array([200., 300., 400.]), np.array([4., 4., 5.]), js.FLIP[0]
        # 처음 위치를 사진 한가운데에 두면 깊이가 바뀌어도 x·y가 따라 움직이지 않는다.
        shape, cfg = (500, 400), dict(CFG, split=2., input_size=[288, 384, 288])
        center = np.array(shape) / 2 - (first[:2] / js.BINS[:2] - .5) * size

        def place(flips):
            return np.array(restore_pose(np.tile(first + jump * flips, (133, 1)), center, size, shape, cfg)[1])[0] * 1000
        cases = np.array(list(np.ndindex(2, 2, 2)))
        moved = np.array([np.linalg.norm(place(c) - place(0 * c)) for c in cases])
        weight = np.where(cases, chance, 1 - chance).prod(axis=1)
        mean = moved @ weight
        spread = sqrt((moved ** 2 @ weight - mean ** 2) / 133 + js.SPREAD[1] ** 2)
        expected = .5 * (1 - erf((js.TOLERANCE[1] - js.BASE[1] - mean) / spread / sqrt(2)))
        self.assertTrue(.3 < expected < .7, expected)
        found = self.quiet.copy()
        found[..., 0], found[..., 1], found[..., 2] = .00005, jump, first
        self.assertAlmostEqual(js.wrong_probability(found, self.box, CFG)[0], expected, delta=.01)

    def test_small_crop_moves_fewer_pixels(self):
        found = self.quiet.copy()
        found[0, :12, 0, 0], found[0, :12, 0, 1] = .0001, 200
        large = js.wrong_probability(found, np.array([[0., 0., 400., 600.]]), CFG)[0]
        small = js.wrong_probability(found, np.array([[0., 0., 40., 60.]]), CFG)[0]
        self.assertGreater(large, .9)
        self.assertLess(small, large)

    def test_crop_matches_pose_input(self):
        # 입력 준비(fast_jpeg._pose)와 같다. 상자를 1.25배 한 뒤 가로 3 : 세로 4에 맞춰 모자란 쪽을 늘린다.
        width, height = js.crop_sizes(np.array([[0., 0., 60., 100.], [0., 0., 300., 100.], [0., 0., 120., 100.]]))
        self.assertEqual(width.tolist(), [93.75, 375., 150.])
        self.assertEqual(height.tolist(), [125., 500., 200.])

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            js.wrong_probability(self.quiet[:, :100], self.box, CFG)
        with self.assertRaises(ValueError):
            js.wrong_probability(self.quiet, np.array([[10., 10., 10., 20.]]), CFG)
        with self.assertRaises(ValueError):
            js.wrong_probability(self.quiet, np.concatenate((self.box, self.box)), CFG)


if __name__ == "__main__":
    unittest.main()
