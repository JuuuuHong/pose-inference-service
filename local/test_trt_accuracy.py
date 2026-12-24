"""CUDA 실행 없이 고정된 두 전처리와 초기 합성곱의 그래프 경계를 검사한다."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

if __package__:
    from . import test_trt_selective as fixture, trt_accuracy as policy
else:
    import test_trt_selective as fixture
    import trt_accuracy as policy


def changed_crop(xy, reference):
    """기존 기록의 2D 좌표만 비교한다. False일 때는 검출 상자가 같다고 단정할 수 없다.

    같은 관절 입력의 x, y는 각각 576칸, 768칸이며 무효 위치 -1도 가능하다.
    두 축의 칸 간격은 같다. 두 결과가 같은 격자라면 대응하는 점의 이동은
    0이거나 적어도 한 칸이다. 좌표 반올림과 계산 오차에 0.02px의 여유를 둔다.
    """
    def units(points):
        if len(points) != 133:
            raise ValueError("전체 133개 관절을 같은 순서로 비교해야 합니다.")
        return [(round(x * 100), round(y * 100)) for x, y in points]

    left, right = units(xy), units(reference)
    x, y = zip(*(left + right))
    width, height = max(x) - min(x) - 2, max(y) - min(y) - 2
    # 이동량과 간격 하한을 0.01px 정수 단위에서 교차 곱으로 비교한다.
    for a, b in zip(left, right):
        for u, v in zip(a, b):
            d = abs(u - v)
            if d > 2 and ((d + 2) * 576 < width or (d + 2) * 768 < height):
                return True
    return False


def crop_evidence(predictions, answers, distances, tolerance):
    """l4_errors.distances 결과와 같은 순서의 전체 예측 및 연습 정답을 받는다."""
    total = different = wrong = both = 0
    for (xy, _), ref, (px, mm) in zip(predictions, answers, distances, strict=True):
        moved = changed_crop(xy, ref["k2"])
        failed = px > tolerance["keypoints_2d_px"] or mm > tolerance["keypoints_3d_mm"]
        total += 1
        different += moved
        wrong += failed
        both += moved and failed
    return dict(count=total, changed_crop=different, wrong=wrong, wrong_and_changed=both)


def with_front(name="det"):
    net = fixture.detector() if name == "det" else fixture.pose()
    # 합성 그래프에서 합성곱 개수를 맞추던 세 개를 실제 입력부의 연결로 교체한다.
    body = net.layers[3:]
    net.layers = []
    h, w, _ = policy.base.INPUT[name]
    chw = (3, h, w)
    pixels = net.add("IDENTITY", "/Transpose_output_0", (h, w, 3), net.get_input(0))
    x = net.add("SHUFFLE", "/Cast_output_0", chw, pixels)
    for op, param in [("Sub", "mean"), ("Div", "std")]:
        constant = net.add("CONSTANT", param, (3, 1, 1))
        x = net.add("ELEMENTWISE", f"/{op}_output_0", chw, x, constant)
    for suffix, channels in [("", 40), ("_1", 40), ("_2", 80)]:
        spatial = (channels, h // 2, w // 2)
        x = net.add("CONVOLUTION", f"/Conv{suffix}_output_0", spatial, x)
        sig = net.add("ACTIVATION", f"/Sigmoid{suffix}_output_0", spatial, x)
        x = net.add("ELEMENTWISE", f"/Mul{suffix}_output_0", spatial, x, sig)
    net.layers.extend(body)
    net.get_layer = net.layers.__getitem__
    return net


def build(net, scope="stemhead"):
    return policy.configure(fixture.TRT, net, fixture.config(), net.name, scope,
                            source_sha256=policy.SOURCE[net.name])


class FrontTests(unittest.TestCase):
    def test_shared_grid_allows_integer_steps_and_rounding(self):
        # 무효 위치부터 끝 칸까지 x·y 모두 0.5px 간격을 사용한다.
        ref = [(-.5, -.5), (287.5, 383.5)] + [(103.5, 63.)] * 131
        for x in (103.5, 103.52, 103.98, 104.0, 98.0):
            with self.subTest(x=x):
                self.assertFalse(changed_crop(ref[:-1] + [(x, 63.)], ref))
        self.assertTrue(changed_crop(ref[:-1] + [(103.53, 63.)], ref))
        self.assertTrue(changed_crop(ref[:-1] + [(103.5, 62.6)], ref))
        with self.assertRaises(ValueError):
            changed_crop(ref[:-1], ref)

    def test_crop_evidence_separates_disagreement_from_exceeding_tolerance(self):
        ref = [(0, 0), (576, 768)] + [(0, 0)] * 131
        moved = [(0.2, 0)] + ref[1:]
        predictions = [(xy, None) for xy in [ref, moved, ref, moved]]
        distances = [(0, 0), (3.5, 25), (4, 15), (1, 30)]
        answer = [dict(k2=ref)] * 4
        tol = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)
        self.assertEqual(crop_evidence(predictions, answer, distances, tol),
                         dict(count=4, changed_crop=2, wrong=2, wrong_and_changed=1))
        with self.assertRaises(ValueError):
            crop_evidence(predictions, answer[:-1], distances, tol)

    def test_all_front_settings_and_engine_inspection(self):
        for name, choices in policy._EXTRA.items():
            for scope, tail in choices.items():
                with self.subTest(name=name, scope=scope):
                    net = with_front(name)
                    prior = with_front(name).build(tail)
                    receipt = build(net, scope)
                    count = 11 if scope.startswith("stem") else 2
                    self.assertEqual(receipt.targets[count:], prior.targets)
                    self.assertEqual(sum(l.precision_is_set for l in net.layers), len(receipt.targets))
                    self.assertEqual(receipt.targets[0][-1], "/Sub_output_0")
                    self.assertEqual(receipt.targets[1][-1], "/Div_output_0")
                    self.assertEqual(receipt.scope, scope)
                    engine, ctx, _ = fixture.engine_for(receipt)
                    audit = policy.inspect(fixture.TRT, engine, ctx, receipt)
                    self.assertTrue(audit["complete_io_evidence"])
                    self.assertFalse(audit["accumulation_verified"])
                    self.assertEqual(audit["scope"], scope)
                    self.assertEqual(audit["fp32_targets"], len(receipt.targets))

    def test_unchanged_scopes_and_policy_digest(self):
        base_digest = sha256(Path(policy.base.__file__).read_bytes()).hexdigest()
        for name, choices in policy.base.SCOPES.items():
            for scope in choices:
                net = with_front(name)
                expected = with_front(name).build(scope)
                self.assertEqual(build(net, scope), expected)
                self.assertEqual(policy.policy_sha256(scope), base_digest)
                engine, ctx, _ = fixture.engine_for(expected)
                self.assertEqual(policy.inspect(fixture.TRT, engine, ctx, expected),
                                 policy.base.inspect(fixture.TRT, engine, ctx, expected))
        combined = policy.policy_sha256("stemhead")
        self.assertNotEqual(combined, base_digest)
        with patch.object(Path, "read_bytes", side_effect=[b"other policy", b"x"]):
            self.assertNotEqual(combined, policy.policy_sha256("stemhead"))

    def test_invalid_name_digest_and_scope_leave_network_clean(self):
        net = with_front()
        with self.assertRaises(ValueError):
            build(net, "stemdense")
        with self.assertRaises(ValueError):
            policy.configure(fixture.TRT, net, fixture.config(), "det", "stemhead", source_sha256="a" * 64)
        with self.assertRaises(ValueError):
            policy.configure(fixture.TRT, net, fixture.config(), "other", "stemhead", source_sha256="x")
        self.assertFalse(any(l.precision_is_set for l in net.layers))

    def test_dimensions_operation_edges_and_duplicate_labels(self):
        for fault in ("dims", "wrong_op", "wire", "duplicate", "missing", "type"):
            with self.subTest(fault=fault):
                net = with_front("pose")
                key = "/Div_output_0"
                layer = next(l for l in net.layers if l.name == key)
                if fault == "dims":
                    net.tensors[key].shape = (-1, 3, 384, 384)
                elif fault == "wrong_op":
                    layer.type = "SCALE"
                elif fault == "wire":
                    layer.inputs[0] = net.tensors["/Cast_output_0"]
                elif fault == "duplicate":
                    net.layers.append(layer)
                elif fault == "missing":
                    net.layers.remove(layer)
                else:
                    net.tensors[key].dtype = "half"
                with self.assertRaises(ValueError):
                    build(net)
                self.assertFalse(any(l.precision_is_set for l in net.layers))

    def test_refused_constraint_is_an_error(self):
        net = with_front()
        layer = next(l for l in net.layers if l.name == "/Sub_output_0")
        layer.set_output_type = lambda *args: None
        with self.assertRaises(RuntimeError):
            build(net)

    def test_fused_unknown_missing_and_conflicting_io(self):
        r = build(with_front())
        engine, ctx, rows = fixture.engine_for(r)
        with self.assertRaises(ValueError):
            policy.inspect(fixture.TRT, engine, ctx, replace(r, targets=r.targets[1:]))
        with self.assertRaises(ValueError):
            policy.inspect(fixture.TRT, engine, ctx, replace(r, targets=r.targets[:11]))
        rows[1]["Name"] += " + other"
        rows[2] = fixture.entry(rows[2]["Name"], "PointWise", "Half")
        with self.assertRaises(RuntimeError):
            policy.inspect(fixture.TRT, engine, ctx, r)
        audit = policy.inspect(fixture.TRT, engine, ctx, r, strict=False)
        self.assertFalse(audit["complete_io_evidence"])
        self.assertEqual(audit["inconclusive"]["/Sub_output_0"], "fused_or_unknown")
        self.assertEqual(audit["conflicting_io"]["/Div_output_0"], "fp16")

    def test_fp16_normalization_order_on_uint8_domain(self):
        # 실제 빌더의 커널 정밀도는 알 수 없다. 단계별 반올림 순서만 비교하는 산술 검사다.
        def cast(x, fmt):
            return struct.unpack(fmt, struct.pack(fmt, x))[0]

        def half(x):
            return cast(x, "e")

        def single(x):
            return cast(x, "f")

        for mean, std, changed in [(103.53, 57.375, 180), (116.28, 57.12, 176), (123.675, 58.395, 120)]:
            mean, std = single(mean), single(std)
            original = [single(single(x - mean) / std) for x in range(256)]
            early = [half(half(x - half(mean)) / half(std)) for x in range(256)]
            late = list(map(half, original))
            self.assertEqual(sum(a != b for a, b in zip(early, late)), changed)
            self.assertLess(sum(abs(a - b) for a, b in zip(original, late)),
                            sum(abs(a - b) for a, b in zip(original, early)))


if __name__ == "__main__":
    unittest.main()
