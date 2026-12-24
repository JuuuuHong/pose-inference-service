"""가중치를 읽지 않고 네이티브 CPU의 박스 선택과 좌표 변환을 검증한다."""
import unittest

import cv2
import numpy as np

from native_cpu import decode_pose, detector_input, person_box, pose_input
from batch_pixels import resize_batch


DET = dict(threshold=.3, nms_pre=30000, max_per_img=300, iou=.65)
POSE = dict(split=2., input_size=[288, 384, 288], z_range=2.1744869, root_z=5.14388)


def level(*entries):
    """특징 맵 앞부분의 셀에만 점수와 좌·상·우·하 거리를 채운다."""
    count = max((cell for cell, *_ in entries), default=0) + 1
    scores = np.zeros((count, 3), np.float32)
    distances = np.zeros((count, 4), np.float32)
    for cell, label, score, edges in entries:
        scores[cell, label] = score
        distances[cell] = edges
    return scores, distances


def select(*levels, inverse=(1, 1), **overrides):
    scores, distances = zip(*levels)
    return person_box(scores, distances, [8, 16, 32][:len(levels)], np.float32(inverse * 2),
                      (320, 640, 3), {**DET, **overrides})


class DetectionChecks(unittest.TestCase):
    def test_batch_resize_preserves_every_pixel_and_image_order(self):
        rand = np.random.default_rng(2026)
        images = [rand.integers(256, size=(h, w, 3), dtype=np.uint8)
                  for h, w in ((618, 421), (421, 618), (640, 640), (331, 112), (59, 61), (20, 1))]
        pixels, shapes = resize_batch(images)
        self.assertTrue(pixels.flags.c_contiguous)
        for im, row, (height, width, h, w) in zip(images, pixels, shapes, strict=True):
            original, inverse = detector_input(im)
            np.testing.assert_array_equal(original, row)
            np.testing.assert_array_equal(inverse, np.float32([width / w, height / h] * 2))
        with self.assertRaises(ValueError):
            resize_batch([])

    def test_resize_padding_and_scale(self):
        for h, w, out_h, out_w in ((421, 618, 436, 640), (618, 421, 640, 436)):
            with self.subTest(h=h, w=w):
                image = np.full((h, w, 3), [7, 13, 19], np.uint8)
                padded, inverse = detector_input(image)
                self.assertEqual(padded.shape, (640, 640, 3))
                np.testing.assert_array_equal(padded[out_h - 1, out_w - 1], [7, 13, 19])
                np.testing.assert_array_equal(padded[-1, -1], [114] * 3)
                np.testing.assert_array_equal(inverse, np.float32([w / out_w, h / out_h] * 2))

    def test_empty_below_and_at_threshold(self):
        edges = (2, 3, 4, 5)
        person = np.float32(.3)
        below = np.nextafter(person, np.float32(0))
        other = (82, 1, .99, edges)
        for scene in (level(), level(other), level(other, (81, 0, below, edges))):
            np.testing.assert_array_equal(select(scene), [0, 0, 640, 320])
        exact = level(other, (81, 0, person, edges))
        np.testing.assert_array_equal(select(exact), [6, 5, 12, 13])

    def test_best_valid_person_across_strides(self):
        first = level((0, 0, .99, (3, 4, 0, 8)), (81, 0, .65, (2, 2, 2, 2)))
        # 두 번째 맵의 셀 43은 (48, 16)이다. 경계를 자른 뒤 원본의 축별 배율을 적용한다.
        second = level((43, 0, .8, (50, 8, 16, 24)))
        third = level((21, 0, .6, (12, 10, 6, 7)))
        np.testing.assert_array_equal(select(first, second, third, inverse=(.75, .5)), [0, 4, 48, 20])

    def test_preselection_is_per_level(self):
        a = level((81, 1, .99, (2, 2, 2, 2)), (82, 0, .90, (2, 2, 2, 2)))
        b = level((41, 0, .75, (3, 3, 3, 3)))
        np.testing.assert_array_equal(select(a, b, nms_pre=1), [13, 13, 19, 19])

    def test_other_classes_fill_limit_only_after_nms(self):
        first = (81, 1, .99, (4, 4, 12, 4))
        person = (83, 0, .80, (1, 2, 3, 4))
        # 셀 81, 82의 박스가 완전히 겹쳐도 클래스가 다르면 둘 다 남는다.
        for label, expected in ((1, [23, 6, 27, 12]), (2, [0, 0, 640, 320])):
            duplicate = (82, label, .95, (12, 4, 4, 4))
            result = select(level(first, duplicate, person), max_per_img=2)
            np.testing.assert_array_equal(result, expected)


class PoseChecks(unittest.TestCase):
    def test_portrait_padding_and_color(self):
        image = np.full((421, 618, 3), [1, 2, 3], np.uint8)
        crop, center, scale = pose_input(image, np.float32([11, 15, 108, 230]))
        self.assertEqual(crop.shape, (384, 288, 3))
        np.testing.assert_array_equal(center, [59.5, 122.5])
        np.testing.assert_array_equal(scale, [201.5625, 268.75])
        np.testing.assert_array_equal(crop[192, 144], [3, 2, 1])
        np.testing.assert_array_equal(crop[0, 0], [0, 0, 0])

    def test_affine_matches_mmpose_for_fractional_box(self):
        image = np.random.default_rng(879).integers(0, 256, (421, 618, 3), dtype=np.uint8)
        box = np.float32([33.491863, 95.41028, 234.35176, 188.32976])
        crop, center, scale = pose_input(image, box)
        # MMPose의 세 번째 점은 왼쪽 기준점 아래에 있다. 반대 방향을 쓰면 반올림이 달라진다.
        src = np.float32([[133.921814, 141.870026], [8.384384, 141.870026], [8.384384, 267.40747]])
        dst = np.float32([[144, 192], [0, 192], [0, 336]])
        expected = cv2.warpAffine(image, cv2.getAffineTransform(src, dst), (288, 384))
        np.testing.assert_array_equal(center, src[0])
        np.testing.assert_array_equal(scale, np.float32([251.07486, 334.76648]))
        np.testing.assert_array_equal(crop, expected[:, :, ::-1])

    def test_image_and_camera_coordinates(self):
        # 공식 카메라 중심은 비정방형 원본의 (높이, 너비)를 그대로 반으로 나눈다.
        center, scale = np.float32([240, 320]), np.float32([192, 256])
        axes = [np.zeros((133, width), np.float32) for width in (576, 768, 576)]
        for axis, mid, shifted in zip(axes, [288, 384, 288], [432, 192, 432]):
            axis[:, mid] = 1.
            axis[1, shifted] = 2.
        axes[0][2] = 0
        xy, xyz = decode_pose(axes, center, scale, (480, 640, 3), POSE)
        self.assertEqual(np.shape(xy), (133, 2))
        self.assertEqual(np.shape(xyz), (133, 3))
        self.assertEqual(xy[:3], [[240., 320.], [288., 256.], [143.67, 191.67]])
        self.assertEqual(xyz[:3], [[0., 0., 5.14388], [.26121, -.34866, 6.23112],
                                  [-.24918, -.33232, 2.96184]])


if __name__ == "__main__":
    cv2.setNumThreads(1)
    unittest.main()
