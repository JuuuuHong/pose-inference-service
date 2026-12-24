"""컨테이너에 설치된 실제 PyTorch와 MMDetection의 연산으로 경계 조건을 확인한다."""
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from mmcv.cnn import ConvModule
from mmdet.models.utils import filter_scores_and_topk
from mmengine.structures import InstanceData

sys.path.insert(0, "/app")
from evaluate import evaluate
from model import Model, _BatchNormXd, compact_boxes, filtered_config, fold_norms, reference


class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = Model("cpu", "fp32")
        cls.base_model = model
        cls.networks = model.det, model.pose
        cls.head = model.det.bbox_head
        cls.pose_head = model.pose.head

    def test_postprocess_keeps_reference_networks(self):
        det, pose = self.networks
        with (patch.object(reference, "load_models", return_value=self.networks),
              patch.object(self.head, "test_cfg", self.head.test_cfg),
              patch.object(self.pose_head, "decode", self.pose_head.decode),
              patch.object(det, "to") as change_det, patch.object(pose, "to") as change_pose,
              patch("model.fold_norms") as fold):
            original = self.pose_head.decode
            model = Model("cpu", "fp32", "postprocess")
            fold.assert_not_called()
            change_det.assert_not_called()
            change_pose.assert_not_called()
            self.assertIs(model.pick_boxes, compact_boxes)
            self.assertIsNot(self.pose_head.decode, original)
            self.assertAlmostEqual(self.head.test_cfg.score_thr, reference.DET_SCORE_THR)

    def test_compact_boxes_match_reference(self):
        def prediction(scores, labels):
            boxes = torch.arange(4 * len(scores), dtype=torch.float32).reshape(-1, 4)
            p = InstanceData(scores=torch.tensor(scores, dtype=torch.float32),
                             labels=torch.tensor(labels, dtype=torch.long), bboxes=boxes)
            return SimpleNamespace(pred_instances=p)

        results = [prediction([], []), prediction([.8, .3], [1, 0]),
                   prediction([.9, .29], [1, 0]), prediction([.2, .91, .91], [0, 0, 0]),
                   prediction([float("nan"), .7], [0, 0]), prediction([], [])]
        shapes = [(80 + i, 120 + i) for i in range(len(results))]
        np.testing.assert_array_equal(compact_boxes(results, shapes), reference.pick_boxes(results, shapes))
        np.testing.assert_array_equal(compact_boxes(results[:1], shapes[:1]), [[0, 0, 120, 80]])

    def test_direct_selection_and_fallback_match_head(self):
        from person import check_head, predict
        head = self.head
        shapes = ((8, 8), (4, 4), (2, 2))
        scores = [torch.full((7, head.cls_out_channels, h, w), -20.) for h, w in shapes]
        distances = [torch.full((7, 4, h, w), 3.) for h, w in shapes]
        # 빈 사진, 다른 클래스가 가장 높은 사진, 동점, 경계 점수, 잘린 박스, 후보 과다, 마지막 격자
        scores[0][1, 1, 4, 4] = 8
        scores[1][1, 0, 1, 2] = 6
        scores[0][2, 0, 2, 2:4] = 5
        scores[0][3, 0, 3, 2] = torch.logit(torch.tensor(.3))
        scores[0][4, 0, 0, 0] = 3
        scores[0][5, 0, 2, 4] = 3
        scores[0][5, 1:6] = 4
        scores[2][6, 0, 1, 1] = 2
        meta = [dict(ori_shape=(48, 60), img_shape=(64, 64), scale_factor=(64 / 60, 64 / 48))] * 7
        check_head(head, .3)
        results = head.predict_by_feat(scores, distances, batch_img_metas=meta, rescale=True)
        expected = reference.pick_boxes([SimpleNamespace(pred_instances=p) for p in results], [(48, 60)] * 7)
        with patch.object(head, "predict_by_feat", wraps=head.predict_by_feat) as original:
            actual = predict(head, (scores, distances), meta, compact_boxes)
            # 잘라낸 상자에도 넓이가 남는다. 동점, 임계값, 후보 과다만 전체 후처리로 간다.
            self.assertEqual(original.call_count, 3)
        np.testing.assert_array_equal(actual, expected)

    def test_graph_summary_avoids_only_irrelevant_backgrounds(self):
        from person import candidate_tensor, predict
        head = self.head
        scores = [torch.full((4, 80, side, side), -20.) for side in (8, 4, 2)]
        distances = [torch.full((4, 4, side, side), 3.) for side in (8, 4, 2)]
        # 낮은 배경, 강한 배경, 동점 사람, sigmoid 포화의 네 경우다.
        scores[0][:, 0, 1, 2] = 5
        scores[0][0, 1:6] = -.4
        scores[0][1, 1:6] = 6
        scores[0][2, 0, 2, 3] = 5
        scores[0][3, 0, 1, 2] = 100
        scores[0][3, 1:6] = 20
        meta = [dict(ori_shape=(64, 64), img_shape=(64, 64), scale_factor=(1., 1.))]*4
        outputs = (scores, distances)
        vanilla = candidate_tensor(outputs)
        observed = candidate_tensor(outputs, ranked=True)
        self.assertEqual(observed.shape, (4, 8))
        self.assertTrue(torch.equal(observed[:, [0, 1, 2, 4, 5, 6, 7]], vanilla[:, [0, 1, 2, 4, 5, 6, 7]]))
        self.assertEqual(observed[:, 3].tolist(), [1, 321, 2, 321])
        results = head.predict_by_feat(*outputs, batch_img_metas=meta, rescale=True)
        expected = reference.pick_boxes([SimpleNamespace(pred_instances=p) for p in results], [(64, 64)]*4)
        with (patch.object(head, "predict_by_feat", wraps=head.predict_by_feat) as full,
              patch("person.candidate_tensor", side_effect=AssertionError)):
            actual = predict(head, outputs, meta, compact_boxes, summary=observed)
            self.assertEqual(full.call_count, 3)
        np.testing.assert_array_equal(actual, expected)
        for bad in (observed[:-1], observed[:, :7], observed.half()):
            with self.assertRaises(ValueError):
                predict(head, outputs, meta, compact_boxes, summary=bad)
        model = Model.__new__(Model)
        model.det, model.pick_boxes = self.networks[0], compact_boxes
        model.det_graph = model._summarized_detector
        with patch.object(model, "_raw_detector", return_value=outputs):
            np.testing.assert_array_equal(model._direct_boxes(None, meta), expected)
            boxes, scores = model._direct_boxes(None, meta, return_scores=True)
            np.testing.assert_array_equal(boxes, expected)
            np.testing.assert_array_equal(scores, observed[:, :2].numpy())
        expected_scores = observed[:, :2].numpy().copy()
        _, scores = predict(head, outputs, meta, compact_boxes, summary=observed, return_scores=True)
        observed.zero_()
        np.testing.assert_array_equal(scores, expected_scores)

    def test_score_collection_is_optional_and_current_only(self):
        model = Model.__new__(Model)
        model.batch_pixels, model.half = True, False
        model.pose_graph = None
        samples = [SimpleNamespace(pred_instances=SimpleNamespace(
            transformed_keypoints=np.full((1, 133, 2), i, np.float32),
            keypoints=np.full((1, 133, 3), i, np.float32),
            keypoint_scores=np.full((1, 133), i / 2, np.float32))) for i in (1, 2)]
        model.pose = SimpleNamespace(predict=lambda *args: samples)
        images, boxes = [object(), object()], [object(), object()]
        with patch("batch_pixels.pose_batch", return_value=(None, None)):
            output, scores = model.estimate_poses(images, boxes, return_scores=True)
            self.assertEqual(output, model.estimate_poses(images, boxes))
            self.assertEqual(scores.shape, (2, 133))
            samples[0].pred_instances.keypoint_scores.fill(0)
            np.testing.assert_array_equal(scores[0], np.full(133, .5))
            np.testing.assert_array_equal(scores[1], np.full(133, 1.))
            with self.assertRaises(ValueError):
                model.estimate_poses(images, boxes[:1])
            with self.assertRaises(ValueError):
                model.estimate_poses(images[:1], boxes[:1])
        with self.assertRaises(ValueError):
            self.base_model.detect(images, return_scores=True)

    def test_grouped_detection_scores_return_in_input_order(self):
        model = Model.__new__(Model)
        model.direct, model.batch_pixels = True, False
        model.det = SimpleNamespace(data_preprocessor=lambda rows, training: rows)
        inputs = [dict(inputs=torch.zeros((3, side, side)),
                       data_samples=SimpleNamespace(metainfo={"image": i}))
                  for i, side in enumerate((16, 32, 16, 32, 16))]
        def dummy(inputs, meta, *, return_scores):
            ids = [v["image"] for v in meta]
            return (ids, np.asarray([[i, i + .5] for i in ids])) if return_scores else ids
        model._direct_boxes = dummy
        boxes, peaks = model.detect([None] * 5, prepared=inputs, return_scores=True)
        self.assertEqual(boxes, list(range(5)))
        self.assertEqual(boxes, model.detect([None] * 5, prepared=inputs))
        np.testing.assert_array_equal(peaks, [[i, i + .5] for i in range(5)])

    def test_direct_ties_preserve_background_candidates_until_original_nms(self):
        from person import check_head, predict
        head = self.head
        with patch.object(head, "test_cfg", filtered_config(head)), self.assertRaises(ValueError):
            check_head(head, .3)
        # 15개의 낮은 배경 후보가 있으면 CPU 정렬에서 동점 두 사람의 순서가 바뀔 수 있다.
        # 어느 쪽인지 가정하지 않고, 실제로 설치된 공식 후처리의 결과에 맞춘다.
        for backgrounds in (0, 14, 15, 22, 30, 63, 298, 299):
            with self.subTest(backgrounds=backgrounds):
                scores = [torch.full((1, head.cls_out_channels, h, h), -20.) for h in (80, 40, 20)]
                distances = [torch.full((1, 4, h, h), 3.) for h in (80, 40, 20)]
                scores[0][0, 0, 1, 1:3] = 2
                scores[1][0, 1].flatten()[121:121+backgrounds] = -4
                meta = [dict(ori_shape=(640, 640), img_shape=(640, 640), scale_factor=(1., 1.))]
                pred, = head.predict_by_feat(scores, distances, batch_img_metas=meta, rescale=True)
                expected = reference.pick_boxes([SimpleNamespace(pred_instances=pred)], [(640, 640)])
                with patch.object(head, "predict_by_feat", wraps=head.predict_by_feat) as original:
                    actual = predict(head, (scores, distances), meta, compact_boxes)
                    original.assert_called_once()
                np.testing.assert_array_equal(actual, expected)

    def test_prepared_length_checked_before_inference(self):
        model = Model.__new__(Model)
        with self.assertRaises(ValueError):
            model.detect([np.zeros((4, 4, 3), np.uint8)], prepared=[])

    def test_batch_pixels_matches_both_official_preprocessors(self):
        from batch_pixels import check_detector, check_pose, detector_batch, pose_batch
        from mmdet.utils import get_test_pipeline_cfg
        from mmengine.dataset import pseudo_collate
        model = self.base_model
        check_detector(get_test_pipeline_cfg(model.det.cfg.copy()))
        check_pose(model.pose)
        rng = np.random.default_rng(740)
        images = [rng.integers(256, size=(*hw, 3), dtype=np.uint8)
                  for hw in ((421, 618), (640, 640), (618, 421))]
        boxes = [np.float32(v) for v in ([33.491863, 95.41028, 234.35176, 188.32976],
                                          [0, 0, 640, 640], [7.3, 55.1, 311.1, 604.2])]
        det = [model.det_input(dict(img=im, img_id=i)) for i, im in enumerate(images)]
        expected = model.det.data_preprocessor(pseudo_collate(det), training=False)
        pixels, meta = detector_batch(images, model.det.data_preprocessor)
        self.assertTrue(torch.equal(pixels, expected["inputs"]))
        self.assertTrue(pixels.is_contiguous())
        self.assertEqual(meta, [s.metainfo for s in expected["data_samples"]])
        data = []
        for im, box in zip(images, boxes, strict=True):
            sample = dict(img=im, bbox=box[None], bbox_score=np.ones(1, np.float32))
            sample.update(model.pose.dataset_meta)
            data.append(model.pose_input(sample))
        expected = model.pose.data_preprocessor(pseudo_collate(data), training=False)
        pixels, samples = pose_batch(images, boxes, model.pose)
        self.assertTrue(torch.equal(pixels, expected["inputs"]))
        # 같은 SimCC 결과로 공식 복원 경로의 2D·3D 출력까지 확인한다.
        axes = tuple(torch.randn(3, 133, bins) for bins in (576, 768, 576))
        def restore(targets):
            return model.pose.add_pred_to_datasample(model.pose.head.decode(axes), None, targets)
        for a, b in zip(restore(samples), restore(expected["data_samples"]), strict=True):
            for field in ("keypoints", "transformed_keypoints"):
                np.testing.assert_array_equal(getattr(a.pred_instances, field), getattr(b.pred_instances, field))

    def test_reject_unsupported_pixel_inputs(self):
        from batch_pixels import pose_batch, resize_batch
        with self.assertRaises(ValueError):
            Model("cpu", "fp32", "base", batch_pixels=True)
        for im in (np.zeros((5, 5, 4), np.uint8), np.zeros((5, 5, 3)), np.zeros((0, 1, 3), np.uint8)):
            with self.assertRaises(ValueError):
                resize_batch([im])
        for boxes in ([], [[5, 2, 5, 6]], [[1, 0, np.inf, 2]]):
            with self.assertRaises(ValueError):
                pose_batch([np.zeros((4, 4, 3), np.uint8)], boxes, self.base_model.pose)

    def test_graph_only_enabled_for_cuda_direct(self):
        for device, profile in (("cpu", "direct"), ("cuda:0", "base")):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                Model(device, "fp32", profile, graph_batches=(3,))
        self.assertIsNone(self.base_model.det_graph)

    def test_half_candidates_keep_the_detector_head_untouched(self):
        from half_weights import _candidates

        det, pose = self.networks
        candidates = dict(_candidates(det, pose))
        self.assertTrue({"det.backbone", "det.neck", "pose.backbone"} <= set(candidates.values()))
        self.assertFalse(set(candidates).intersection(det.bbox_head.modules()))
        self.assertTrue(all(p.dtype == torch.float32 for p in det.bbox_head.parameters()))

    def test_pose_graph_and_half_conversion_require_compatible_modes(self):
        self.assertIsNone(self.base_model.pose_graph)
        self.assertIsNone(self.base_model.half_stats)
        # 잘못된 설정이면 모델이나 장치를 실제로 열기 전에 거절해야 한다.
        with patch.object(reference, "load_models", side_effect=AssertionError) as load:
            for device, profile, graph in (("cpu", "direct", ()), ("cuda:0", "base", ()),
                                            ("cuda:0", "direct", (1,))):
                with self.assertRaisesRegex(ValueError, "torch.compile"):
                    Model(device, "fp32", profile, graph_batches=graph, compile_features=True)
            for device, profile, packed in (("cpu", "direct", True), ("cuda:0", "base", True),
                                             ("cuda:0", "direct", False)):
                with self.assertRaisesRegex(ValueError, "관절 그래프"):
                    Model(device, "fp32", profile, pose_graph_batches=(3,), batch_pixels=packed)
            for device, precision, profile in (("cpu", "fp16", "direct"), ("cuda:0", "fp32", "direct"),
                                                ("cuda:0", "fp16", "base")):
                with self.assertRaisesRegex(ValueError, "FP16"):
                    Model(device, precision, profile, preconvert_half=True)
            load.assert_not_called()

    @torch.no_grad()
    def test_pose_graph_cpu_matches_official_predict(self):
        from batch_pixels import pose_batch
        from model import decode_jpeg
        from pose_graph import PoseGraph
        from simcc import install

        pose = self.base_model.pose
        folder = Path(__file__).parent / "data/coco_practice_v1/images"
        images = [decode_jpeg(p.read_bytes()) for p in sorted(folder.glob("*.jpg"))[:2]]
        boxes = [np.float32(crop) * np.float32([w, h, w, h]) for (h, w, _), crop in zip(
            (im.shape for im in images), ((0., 0., 1., 1.), (.13, .07, .81, .92)), strict=True)]
        pixels, original = pose_batch(images, boxes, pose)
        inputs, samples = pose_batch(images, boxes, pose)
        self.assertTrue(torch.equal(pixels, inputs))
        # 실제 특징만 한 번 계산하고 두 경로의 헤드, 디코더와 좌표 복원은 각각 실행한다.
        features = pose.extract_feat(pixels)
        with patch.object(pose, "extract_feat", return_value=features) as extract:
            expected = pose.predict(pixels, original)
            with patch.object(pose.head, "decode", pose.head.decode):
                install(pose.head)
                graph = PoseGraph(pose, [2], False)
                self.assertTrue(graph.compact_simcc)
                actual = graph(inputs, samples)
            self.assertEqual(extract.call_count, 2)
            self.assertIs(extract.call_args.args[0], inputs)
        self.assertEqual(graph.replays, {2: 0})
        self.assertEqual(len(actual), 2)
        for a, b in zip(actual, expected, strict=True):
            for field, dims in (("transformed_keypoints", 2), ("keypoints", 3)):
                found = getattr(a.pred_instances, field)
                self.assertEqual(found.size, 133 * dims)
                self.assertTrue(np.isfinite(found).all())
                np.testing.assert_array_equal(found, getattr(b.pred_instances, field))

    def test_graph_warmup_uses_allowed_sizes(self):
        model = Model.__new__(Model)
        model.pose_graph = None
        model.det_graph = SimpleNamespace(allowed_batches=(1, 3, 4), captured_batches=(1, 3, 4),
                                          failed_batches=())
        with patch.object(Model, "__call__") as warmup, patch.object(model, "detect") as detect:
            model.warmup()
        self.assertEqual(len(warmup.call_args.args[0]), 1)
        self.assertEqual([len(c.args[0]) for c in detect.call_args_list], [3, 4])

    def test_warmup_of_overlapping_graph_sizes_runs_each_detector_once(self):
        model = Model.__new__(Model)
        model.pose_graph = SimpleNamespace(allowed_batches=(1, 2, 3), captured_batches=(1, 2, 3),
                                           failed_batches=())
        model.det_graph = SimpleNamespace(allowed_batches=(1, 3, 4), captured_batches=(1, 3, 4),
                                          failed_batches=())
        with patch.object(Model, "__call__") as warmup, patch.object(model, "detect") as detect:
            model.warmup()
        self.assertEqual([len(c.args[0]) for c in warmup.call_args_list], [1, 2, 3])
        self.assertEqual([len(c.args[0]) for c in detect.call_args_list], [4])

    def test_prefetch_matches_official_transform_on_real_jpeg(self):
        from model import decode_jpeg
        from pipeline import DetectionPipeline
        image_dir = Path(__file__).parent / "data/coco_practice_v1/images"
        images = [decode_jpeg(path.read_bytes()) for path in sorted(image_dir.glob("*.jpg"))[:2]]
        original = self.base_model
        pipeline = DetectionPipeline(original)
        inputs = [pipeline._prepare(image, time.monotonic() + 10) for image in images]
        # 모델 호출 직전에 순서를 바꿔도 이미지 ID와 공식 변환 결과가 일치해야 한다.
        def compare(batch, *, prepared):
            for i, (image, actual) in enumerate(zip(batch, prepared, strict=True)):
                expected = original.det_input(dict(img=image, img_id=i))
                self.assertTrue(torch.equal(actual["inputs"], expected["inputs"]))
                self.assertEqual(actual["data_samples"].metainfo, expected["data_samples"].metainfo)
            return len(prepared)
        pipeline.model = compare
        self.assertEqual(pipeline(list(reversed(inputs))), 2)

    def test_compact_pose_matches_installed_decoder(self):
        from simcc import install
        head = self.pose_head
        torch.manual_seed(9)
        axes = tuple(torch.randn(3, 133, bins) for bins in (576, 768, 576))
        axes[0][0, 0] = 0
        axes[1][2, 3, 4:7] = 20
        expected = head.decode(axes)
        with patch.object(head, "decode", head.decode):
            install(head)
            found = head.decode(axes)
        for actual, original in zip(found, expected, strict=True):
            for field in ("keypoints", "keypoints_simcc", "keypoint_scores"):
                np.testing.assert_array_equal(getattr(actual, field), getattr(original, field))

    def test_filter_boundary_and_fallback(self):
        head = self.head
        filtered = filtered_config(head)
        self.assertEqual(head.test_cfg.score_thr, .001)
        self.assertEqual(head.test_cfg.nms_pre, filtered.nms_pre)
        self.assertEqual(head.test_cfg.max_per_img, filtered.max_per_img)
        self.assertEqual(head.test_cfg.nms, filtered.nms)
        threshold = np.float32(reference.DET_SCORE_THR)
        below = np.nextafter(threshold, np.float32(0))
        above = np.nextafter(threshold, np.float32(1))
        boxes = torch.tensor([[1., 2., 7., 8.], [4., 5., 9., 9.]])
        # 1열은 사람이고 2열은 더 높은 점수가 나와도 선택하면 안 되는 다른 종류다.
        for scores, expected in (
            ([[below, .99], [.1, .2]], [0, 0, 20, 10]),
            ([[threshold, .99], [below, .2]], boxes[0]),
            ([[threshold, .99], [above, .2]], boxes[1]),
            ([[.0, .0], [.0, .0]], [0, 0, 20, 10]),
        ):
            for cfg in (head.test_cfg, filtered):
                values, labels, indices, _ = filter_scores_and_topk(
                    torch.tensor(scores, dtype=torch.float32), cfg.score_thr, cfg.nms_pre)
                pred = InstanceData(scores=values, labels=labels, bboxes=boxes[indices])
                box, = reference.pick_boxes([SimpleNamespace(pred_instances=pred)], [(10, 20)])
                np.testing.assert_array_equal(box, expected)

    def test_shared_weights_with_distinct_normalizations(self):
        torch.manual_seed(13)
        blocks = torch.nn.ModuleList([ConvModule(3, 4, 1, norm_cfg=dict(type="BN")) for _ in range(2)])
        blocks[1].conv = blocks[0].conv
        blocks[1].bn = _BatchNormXd(4)
        blocks[1].bn.running_mean.fill_(1.)
        blocks[1].bn.running_var.fill_(2.)
        sample = torch.rand(2, 3, 8, 8)
        self.assertEqual(fold_norms(blocks, True), 0)
        blocks.eval()
        before = [layer(sample) for layer in blocks]
        self.assertEqual(fold_norms(blocks), 1)
        self.assertEqual(fold_norms(blocks, True), 1)
        self.assertEqual(fold_norms(blocks, True), 0)
        for layer, expected in zip(blocks, before, strict=True):
            torch.testing.assert_close(layer(sample), expected)

    def test_ignore_non_adjacent_layers(self):
        layer = ConvModule(3, 4, 1, norm_cfg=dict(type="BN"), order=("conv", "act", "norm")).eval()
        self.assertEqual(fold_norms(layer, True), 0)

    def test_incomplete_batch_is_scored_separately(self):
        image = next((Path(__file__).parent / "data/coco_practice_v1/images").glob("*.jpg"))
        xy, xyz = [[0, 0]] * 133, [[0, 0, 0]] * 133
        items = [(image, dict(k2=xy, k3=xyz))] * 3
        tolerance = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25.)

        def predict(images, mark):
            # 마지막에 한 장만 남은 배치의 오답도 정확도와 최대 오차에 들어가야 한다.
            positions = xy if len(images) == 2 else [[4, 0]] * 133
            return [(positions, xyz) for _ in images]

        result = evaluate(predict, items, tolerance, 2)
        self.assertEqual(result["full_batch_model"]["samples"], 1)
        self.assertEqual(result["partial_images"], 1)
        self.assertEqual(result["wrong"], 1)
        self.assertEqual(result["max_mean_px"], 4.)
        self.assertIsNone(result["peak_allocated_mib"])
        self.assertIsNone(evaluate(predict, items, tolerance, 4)["full_batch_model"])
        with patch("evaluate.TIMEOUT_SEC", 0):
            slow = evaluate(predict, items, tolerance, 2)
            self.assertEqual(slow["images_over_model_deadline"], 3)
            self.assertEqual(slow["wrong"], 1)


if __name__ == "__main__":
    unittest.main()
