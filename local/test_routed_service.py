"""서비스의 부하 관측, 모델 프로필, 초기화 경로를 측정 계획과 대조한다."""
from importlib.util import find_spec
import unittest
from unittest.mock import Mock, patch

import l4_routed
import routed_service as service


class ServiceTest(unittest.TestCase):
    def test_entrypoints(self):
        expected = {k: v for k, v in l4_routed.tasks().items() if k.startswith("transition-")}
        with patch.object(service, "load") as load, patch.object(service, "create_app") as create:
            for name, config in service.runtime.profiles().items():
                model, forward = Mock(), Mock()
                load.return_value = model, forward, len, {"warmup": len}
                for suffix, policy in service.runtime.policies(name):
                    env = dict(ROUTED_PROFILE=name, ROUTED_POLICY=suffix, ROUTED_BACKEND=config["group"])
                    task = expected.pop(f"transition-{name}-{suffix}")
                    self.assertEqual(task["policy"], policy)
                    self.assertEqual(service.configure(env), (name, config, policy))
                    self.assertIs(service.build_app(env), create.return_value)
                    load.assert_called_with(name, config, policy["two_stage"])
                    self.assertEqual(create.call_args.args, (forward, len))
                    self.assertEqual(create.call_args.kwargs, dict(on_arrival=model.on_arrival,
                        batch_size=policy["batch"], pending_batches=policy["queue"],
                        admission_ms=0, adaptive_wait=True, wait_ms=2, overload_wait_ms=0,
                        overload_window_ms=100, warmup=len))
                    self.assertEqual(env["NVIDIA_TF32_OVERRIDE"], "0")
        self.assertFalse(expected)

    def test_no_independent_overrides(self):
        env = dict(ROUTED_PROFILE="blend-head", ROUTED_POLICY="split", ROUTED_BACKEND="trt-blend")
        with patch.object(service, "load") as load:
            for k, v in (("ROUTED_BACKEND", "adaptive-pose"), ("ROUTED_POLICY", "bogus"),
                         ("ROUTED_PROFILE", "route-margin"), ("MAX_PENDING_BATCHES", "0"),
                         ("ORT_BACKEND", "cuda"), ("MATH_PROFILE", "math-spatial"), ("PORT", "80"),
                         ("BATCH_SIZE", "8"), ("TWO_STAGE", "0"), ("ORT_PIPELINE", "0"),
                         ("NVIDIA_TF32_OVERRIDE", "1"), ("WAIT_MS", "7"), ("RATE_SWITCH", "1")):
                with self.subTest(key=k), self.assertRaises(ValueError):
                    service.build_app(dict(env, **{k: v}))
            load.assert_not_called()

    @unittest.skipUnless(all(find_spec(k) is not None for k in ("numpy", "cv2", "torch")), "모델 의존성 필요")
    def test_trt_workers(self):
        import ort_service
        config = service.runtime.profiles()["blend-strong"]
        for split in (False, True):
            model = Mock()
            model.fast.peak_features = True
            model.reference.side_effect = lambda sample: sample
            model.execution.return_value = {"routes": {"arrivals": 0, "modes": {"busy": {"images": 0}}}}
            model.side_effect = model.detect_people.side_effect = model.estimate_poses.side_effect = lambda x: x
            with patch.object(ort_service, "_load_kernel", return_value=model):
                actual, fn, _, kwargs = service._trt("blend-strong", config, split)
                self.assertIs(actual, model)
                self.assertIs(fn, model.estimate_poses if split else model)
                batches = kwargs["warmup"]()
                self.assertEqual(bool(kwargs.get("detect")), split)
                if split:
                    self.assertEqual(list(map(len, batches)), [1, 2, 3, 4])
                    kwargs["pose_warmup"](batches)
                model.execution.assert_called_once()
                self.assertEqual(model.reset_counters.call_count, 2)
                self.assertEqual([len(c.args[0]) for c in model.reference.call_args_list], [1, 2])
        model.fast.peak_features = False
        with patch.object(ort_service, "_load_kernel", return_value=model), self.assertRaises(RuntimeError):
            service._trt("blend-strong", config, True)


if __name__ == "__main__":
    unittest.main()
