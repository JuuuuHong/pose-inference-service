"""가중치 없이 동점 순서를 검증한다. 기준 이미지에서 --reference로 원본 대조를 필수로 한다."""
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace


AVAILABLE = all(find_spec(name) is not None for name in ("numpy", "torch"))
REFERENCE = AVAILABLE and all(find_spec(name) is not None for name in ("mmdet", "mmcv", "make_answers"))
if AVAILABLE:
    import numpy as np
    import torch
    if __package__:
        from .tie_order import SIDES, detections, unpack_dense, person_box
    else:
        from tie_order import SIDES, detections, unpack_dense, person_box


def example(name, count=0):
    logits = [torch.full((1, 80, z, z), -20.) for z in SIDES]
    reg = [torch.full((1, 4, z, z), 3.) for z in SIDES]
    logits[0][0, 0, 1, 1:3] = 2
    if name == "low":
        logits[1][0, 1].reshape(-1)[121:121+count] = -4
    elif name == "empty":
        logits[0].fill_(-20)
    elif name == "iou":
        # 20×10 안에 13×10이 들어가면 IoU가 정확히 .65다. 클래스 79에서는 작은 차이가 반올림된다.
        logits[0][0, 79, 1, 1:3] = 2
        reg[0][0, :, 1, 1] = torch.tensor([8., 5., 12., 5.])
        reg[0][0, :, 1, 2] = torch.tensor([11., 5., 2. + count * 4e-6, 5.])
    elif name in ("threshold", "low_threshold"):
        # .001에서는 엄격한 초과, .3에서는 같은 값까지 허용한다.
        p = .001 if name == "low_threshold" else .3
        center = np.float32(np.log(p / (1 - p)))
        value = float(center + count * abs(np.spacing(center)))
        logits[1][0, 1].reshape(-1)[121:135] = -4
        if p == .001:
            logits[1][0, 1].reshape(-1)[135] = value
        else:
            logits[0][0, 0, 1, 1:3] = value
    elif name == "overlap":
        # 8픽셀 차이인 두 상자의 IoU가 경계 근처에 걸리도록 만든다.
        logits[0][0, 0].fill_(-20)
        logits[0][0, 0, 35, 30:32] = 2
        reg[0][0, :, 35, 30:32] = float(count)
    elif name == "invalid":
        reg[0][0, :, 1, 1] = 0
        logits[0][0, 0, 0, 0] = 6
        reg[0][0, 2, 0, 0] = -1
        logits[1][0, 1].reshape(-1)[121:121+count] = -4
    elif name == "round":
        logits[0][0, 0, 1, 1:3] = torch.tensor([25., 35.])
        logits[0][0, 1, 3, :count] = -5
    elif name in ("cap", "cap_tie"):
        values = 5 if name == "cap" else 2
        # 각 상자가 서로 겹치지 않아 300개 상한을 실제로 채울 수 있다.
        logits[1][0, 1].reshape(-1)[120:120+count] = values
    elif name == "split":
        # 같은 클래스에 꽉 차는 상자를 넣어 분할 경계에서 억제 후 순서를 비교한다.
        logits[1][0, 1:].reshape(-1)[:count-2] = -4
        reg[1].fill_(700)
    elif name == "pre":
        # 유효한 사람보다 점수가 높은 무효 상자를 레벨별 개수 한계만큼 만든다.
        reg[0].fill_(0)
        reg[0][0, :, 1, 1:3] = 3
        logits[0][0, 1:].reshape(-1)[:count] = 5
        logits[2][0, 0, 4, 4] = 1
    elif name == "random":
        rng = np.random.default_rng(count)
        for s, d, side in zip(logits, reg, SIDES, strict=True):
            cells = rng.choice(side ** 2, size=115, replace=False)
            y, x = np.divmod(cells, side)
            s[0, rng.integers(1, 8, len(y)), y, x] = torch.tensor(
                rng.choice([-7., -6.9, -4., 1., 2., 3.], size=len(y)), dtype=torch.float32)
            s[0, 0, y[:7], x[:7]] = 2
            d[0, :, y, x] = torch.tensor(rng.uniform(1, 125, (4, len(y))), dtype=torch.float32)
    else:
        raise ValueError("알 수 없는 합성 예시입니다.")
    return logits, reg


def cases():
    for name, values in (
            ("low", (0, 14, 15, 22, 30, 63, 298, 299)),
            ("empty", (0,)), ("iou", (-1, 0, 1)),
            ("threshold", range(-4, 5)), ("low_threshold", range(-4, 5)),
            ("overlap", (4, 18, 19, 24, 48)), ("invalid", (0, 15)), ("round", (0, 15, 22)),
            ("cap", (298, 299, 300, 301)), ("cap_tie", (298, 299, 300, 301)),
            ("split", (9999, 10000, 10001)), ("pre", (29998, 29999, 30000, 30001)),
            ("random", range(12))):
        for count in values:
            yield name, count


def packed(logits, reg):
    return torch.cat([torch.cat([t[0].flatten(1) for t in levels], dim=1) for levels in (logits, reg)])


@unittest.skipUnless(AVAILABLE, "NumPy와 PyTorch가 필요합니다.")
class TieOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_low_candidates_follow_runtime_sort(self):
        # LibTorch의 불안정 정렬은 빌드별로 달라 첫 번째 사람의 인덱스를 고정하지 않는다.
        for count in (14, 15, 22):
            values = torch.tensor([2., 2.] + [-4.] * count).sigmoid()
            winner = int(values.sort(descending=True).indices[0])
            np.testing.assert_array_equal(person_box(*example("low", count)), [5 + winner*8, 5, 11 + winner*8, 11])

    def test_global_and_per_level_caps(self):
        for n in (299, 300, 301):
            box = person_box(*example("cap", n))
            self.assertEqual(int(box[2] == 640), int(n >= 300))
        for n in (29998, 29999, 30000):
            box = person_box(*example("pre", n))
            self.assertEqual(int(box[2] == 131), int(n >= 30000))

    def test_invalid_and_overlapping(self):
        np.testing.assert_array_equal(person_box(*example("invalid")), [13, 5, 19, 11])
        self.assertEqual(len(detections(*example("overlap", 18))[0]), 2)
        self.assertEqual(len(detections(*example("overlap", 19))[0]), 1)

    def test_nms_at_float32_boundary(self):
        for count in (-1, 0, 1):
            _, labels, _ = detections(*example("iou", count))
            self.assertEqual((labels == 0).sum().item(), 1 if count == 1 else 2)
            self.assertEqual((labels == 79).sum().item(), 2)
        np.testing.assert_array_equal(person_box(*example("empty"), (421, 618)), [0, 0, 618, 421])

    def test_raw_layout_and_nonfinite(self):
        logits, reg = example("random", 17)
        raw = packed(logits, reg)
        result = detections(*unpack_dense(raw.numpy()))
        for a, b in zip(result, detections(logits, reg), strict=True):
            np.testing.assert_array_equal(a, b)
        for channel in (0, 78, 81):
            before = raw[channel, -1].item()
            raw[channel, -1] = torch.nan
            with self.assertRaises(ValueError):
                person_box(*unpack_dense(raw))
            raw[channel, -1] = before

    @unittest.skipUnless(REFERENCE, "기준 이미지의 MMDetection이 필요합니다.")
    def test_reference_head(self):
        import mmdet
        import mmcv
        from make_answers import pick_boxes
        from mmdet.models.dense_heads import RTMDetSepBNHead
        from mmengine.config import Config

        path = Path(mmdet.__file__).parent / ".mim/configs/rtmdet/rtmdet_x_8xb32-300e_coco.py"
        config = Config.fromfile(str(path)).model
        params = dict(config.bbox_head)
        del params["type"]
        # 특징 추출이나 합성곱은 실행하지 않으므로 파라미터 메모리만 줄인다.
        params.update(in_channels=4, feat_channels=4, stacked_convs=1)
        head = RTMDetSepBNHead(**params, test_cfg=config.test_cfg).eval()
        print("버전", torch.__version__, mmcv.__version__, mmdet.__version__, flush=True)
        total = 0
        for name, count in cases():
            with self.subTest(case=name, count=count), torch.inference_mode():
                inputs = example(name, count)
                shape = (421, 618) if name == "random" else (640, 640)
                scale = (640 / 618, 436 / 421) if name == "random" else (1., 1.)
                meta = dict(ori_shape=shape, img_shape=(640, 640), scale_factor=scale)
                row, = head.predict_by_feat(*inputs, batch_img_metas=[meta], rescale=True)
                box, = pick_boxes([SimpleNamespace(pred_instances=row)], [shape])
                # 복원은 ORT가 장치에서 복사한 것과 같은 채널 순서와 비연속 메모리 배치를 쓴다.
                restored = unpack_dense(packed(*inputs).numpy())
                actual = detections(*restored, scale)
                for a, b in zip(actual, (row.scores, row.labels, row.bboxes), strict=True):
                    np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(person_box(*restored, shape, scale), box)
                if name == "low" and count in (14, 15):
                    print("낮은 점수 후보 수", count, box.tolist(), flush=True)
                total += 1
        print("상자·점수·라벨·순서 일치", total, flush=True)

    def test_full_and_short_selection_match(self):
        if __package__:
            from . import tie_order as tie
        else:
            import tie_order as tie
        # 수천 개의 하위 점수가 PyTorch 동점 순서에 영향을 줄 수 있다.
        # 같은 두 사람의 상자가 겹치거나 떨어진 경우, 분할 경계 안팎을 모두 검사한다.
        for count in (9999, 10000, 10001, 24000):
            for gap in (0, 1, 8, 24, 79):
                with self.subTest(count=count, gap=gap):
                    scores = torch.full((count,), .02)
                    scores[:2] = .9
                    labels = torch.full((count,), 2, dtype=torch.long)
                    labels[:2] = 0
                    boxes = torch.tensor([[10., 20., 90., 120.]]).repeat(count, 1)
                    boxes[1, 0::2] += gap
                    selected = tie._first_alive(scores, labels, boxes)
                    alive = tie._batched_nms(scores, labels, boxes)
                    expected = int(alive[labels[alive] == 0][0])
                    if count >= 10000 and gap >= 24:
                        self.assertIsNone(selected)
                    else:
                        self.assertEqual(selected, expected)

    def test_cutoff_and_top_three_hundred(self):
        if __package__:
            from . import tie_order as tie
        else:
            import tie_order as tie
        for n in (9999, 10000):
            scores = torch.full((n,), .002)
            labels = torch.ones(n, dtype=torch.long)
            boxes = torch.tensor([[10., 20., 90., 120.]]).repeat(n, 1)
            self.assertEqual(tie._first_alive(scores, labels, boxes), -1)
            labels[0] = 0
            self.assertEqual(tie._first_alive(scores, labels, boxes), -1)
            scores[0] = .3
            scores[1:300] = .4
            self.assertEqual(tie._first_alive(scores, labels, boxes), 0)
            scores[300] = .4
            self.assertIsNone(tie._first_alive(scores, labels, boxes))


if __name__ == "__main__":
    if "--reference" in sys.argv:
        sys.argv.remove("--reference")
        if not REFERENCE:
            raise SystemExit("공식 헤드 대조에는 make_answers와 MMDetection이 설치된 기준 이미지가 필요합니다.")
    unittest.main(verbosity=2)
