PYTHON ?= .venv/bin/python
IMAGE := motiphysio-service:local
CPU_THREADS ?= 4
CPU_PASSIVE ?= 0
LIMIT ?= 4
BATCH ?= 1 4
SEED ?= 31
PROFILES ?= base fold layout both
PROFILE ?= filtered
HTTP_BURST ?= 1
NATIVE_PYTHON := local/results/native-env/bin/python
NATIVE_GRAPH := local/results/native-graphs
NATIVE_MODE ?= packed
NATIVE_THREADS ?= 8
ONNX_PYTHON := local/results/onnx-env/bin/python
ONNX_THREADS ?= 2
MODAL_PYTHON := local/results/modal-env/bin/python
RATES ?= 1 2 4
LOAD_SECONDS ?= 5
QUEUE ?= 1
BENCH_DEVICE ?= cpu
BENCH_PRECISION ?= fp32
DETECTOR_GRAPH ?= 0
POSE_GRAPH ?= 0
PRECONVERT_HALF ?= 0
COMPILE_FEATURES ?= 0
DEVICE_IMAGE := $(if $(filter 1,$(COMPILE_FEATURES)),motiphysio-compile:local,$(IMAGE))
BATCH_PIXELS ?= 0
MODEL_ARGS := $(if $(filter 1,$(DETECTOR_GRAPH)),--detector-graph) $(if $(filter 1,$(BATCH_PIXELS)),--batch-pixels) \
  $(if $(filter 1,$(POSE_GRAPH)),--pose-graph) $(if $(filter 1,$(PRECONVERT_HALF)),--preconvert-half) \
  $(if $(filter 1,$(COMPILE_FEATURES)),--compile-features)
OVERLOAD_WAIT_MS ?= 0
DEVICE_FLAGS := $(if $(filter cuda:0,$(BENCH_DEVICE)),--gpus device=0)
L4_DIR ?= local/results/l4-fixed/pilot
L4_SUITE ?= full
LOAD_ARGS := --seed $(SEED) --rps $(RATES) --duration $(LOAD_SECONDS) --queue $(QUEUE) --overload-wait-ms $(OVERLOAD_WAIT_MS) \
  $(if $(word 2,$(BATCH)),--sweep,--batch) $(BATCH)
RUN_LOCAL := docker run --rm --pull never --platform linux/amd64 --network none --read-only \
  $(if $(filter 1,$(CPU_PASSIVE)),-e OMP_WAIT_POLICY=PASSIVE -e KMP_BLOCKTIME=0) \
  -e OMP_NUM_THREADS=$(CPU_THREADS) -e MKL_NUM_THREADS=$(CPU_THREADS) --cap-drop ALL --tmpfs /tmp:rw,nosuid,nodev,size=2g --shm-size 1g \
  -v "$(CURDIR)/local/evaluate.py:/check/evaluate.py:ro" \
  -v "$(CURDIR)/local/device_options.py:/check/device_options.py:ro" \
  -v "$(CURDIR)/local/practice_loadtool_v1:/check/practice_loadtool_v1:ro" \
  -v "$(CURDIR)/local/data/coco_practice_v1/images:/check/data/coco_practice_v1/images:ro" \
  -v "$(CURDIR)/local/data/practice_answers_v1.jsonl:/check/data/practice_answers_v1.jsonl:ro"

.PHONY: check compare image image-local image-check cpu compile-image compile-check compile-graph-check math-image-local math-check
check:
	$(PYTHON) -m unittest discover -s local -v
	$(PYTHON) local/verify_data.py
	$(PYTHON) local/policy_kit/template_check.py exam/template.yaml exam/images.json
	$(PYTHON) local/candidate.py
	$(PYTHON) -B local/deployment_contract.py

# 이 경로는 로컬 검사만 수행한다. GPU나 배포 명령은 포함하지 않는다.
.PHONY: l4-preflight l4-pack l4-rehearse ort-service-check ort-image ort-image-local ort-cuda-image ort-cuda-image-local
ort-service-check:
	$(ONNX_PYTHON) -B local/check_ort_service.py

ort-image:
	$(PYTHON) -B local/ort_context.py --build

ort-image-local:
	$(PYTHON) -B local/ort_context.py --build --local-runtime

ort-cuda-image:
	$(PYTHON) -B local/ort_context.py --build --cuda-only

ort-cuda-image-local:
	$(PYTHON) -B local/ort_context.py --build --cuda-only --local-runtime

.PHONY: ort-images-local
ort-images-local:
	$(PYTHON) -B local/ort_context.py --build --both --local-runtime

l4-pack:
	$(PYTHON) -B local/l4_session.py pack "$(L4_DIR)" --onnx --suite "$(L4_SUITE)"

l4-rehearse:
	$(PYTHON) -B local/l4_session.py rehearse "$(L4_DIR)"

l4-preflight:
	$(MAKE) image-local
	$(MAKE) check native-check onnx-check cpu-check
	$(PYTHON) -B local/check_service.py
	$(MAKE) ort-service-check
	$(PYTHON) -B local/check_transition.py
	@if [ ! -e "$(L4_DIR)/manifest.json" ]; then $(MAKE) l4-pack; fi
	$(MAKE) l4-rehearse

compare:
	$(PYTHON) local/simulate.py --gpu-rps 30
	$(PYTHON) local/simulate.py --gpu-rps 30 --min-workers 2
	$(PYTHON) local/simulate.py --gpu-rps 30 --min-workers 2 --boot-seconds 600

image:
	docker build --platform linux/amd64 -t $(IMAGE) -f inference/Dockerfile .

# 공식 가중치가 포함된 로컬 런타임에 현재 서비스 소스를 얹는다.
image-local:
	docker image inspect motiphysio-runtime:local >/dev/null
	sed -n '/^FROM runtime AS service/,$$p' inference/Dockerfile | sed '1s/^FROM runtime /FROM motiphysio-runtime:local /' | \
		docker build --platform linux/amd64 --network none --pull=false -f - -t $(IMAGE) .
	$(MAKE) image-check

image-check:
	@$(PYTHON) -B -c 'from pathlib import Path; from hashlib import sha256; print("\n".join(sha256(p.read_bytes()).hexdigest()+"  /app/"+p.name for p in sorted(Path("inference").glob("*.py"))))' | \
		docker run --rm -i --platform linux/amd64 --network none --pull never --read-only --cap-drop ALL \
		--tmpfs /tmp:rw,nosuid,nodev,size=256m $(IMAGE) \
		sh -ec 'test "$$(id -u)" = 10001; sha256sum -c -; \
		cd /models; echo "cc79b9ae0970f7f597e2aa5f81663129f3aa24e5612549b4f1a383da7fff825d  rtmdet_x_8xb32-300e_coco_20220715_230555-cc79b9ae.pth" | sha256sum -c -; \
		echo "b0a0eab7ca501e2c88028fe1cfd78b50c7130e220d39541da7f669e5de25e6ca  rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.pth" | sha256sum -c -; \
		cd /app; python -c "import server, model, batch_pixels, pipeline, detector_graph, pose_graph, compile_features, half_weights, person, simcc"'

math-image-local: image-check
	docker build --platform linux/amd64 --network none --pull=false -t motiphysio-math:local -f inference/Dockerfile.math .
	$(MAKE) math-check

.PHONY: routed-images-local routed-check
routed-images-local: peaks-image-local ort-image-local
	docker build --platform linux/amd64 --network none --pull=false --target adaptive-pose -t motiphysio-adaptive-pose:local -f inference/Dockerfile.routed .
	docker build --platform linux/amd64 --network none --pull=false --target trt-blend -t motiphysio-trt-blend:local -f inference/Dockerfile.routed .
	docker build --platform linux/amd64 --network none --pull=false --target trt-dual -t motiphysio-trt-dual:local -f inference/Dockerfile.dual .
	$(MAKE) routed-check

routed-check:
	$(PYTHON) -B local/routed_image_check.py

.PHONY: tensor-image-local tensor-check
tensor-image-local: ort-image-local
	docker build --platform linux/amd64 --network none --pull=false --target trt-tensor -t motiphysio-trt-tensor:local -f inference/Dockerfile.tensor .
	$(MAKE) tensor-check

tensor-check:
	$(PYTHON) -B local/tensor_image_check.py

.PHONY: peaks-image-local peaks-check peaks-shape-check
peaks-image-local: image-check
	docker build --platform linux/amd64 --network none --pull=false -t motiphysio-peaks:local -f inference/Dockerfile.peaks .
	$(MAKE) peaks-check

peaks-check:
	docker run --rm --platform linux/amd64 --network none --pull never --read-only --cap-drop ALL \
		--tmpfs /tmp:rw,nosuid,nodev,size=256m \
		$(foreach m,peak_graph peak_policy peak_runtime peak_service precision_fallback confidence_rules,-v "$(CURDIR)/local/$(m).py:/expected/$(m).py:ro") \
		-v "$(CURDIR)/inference/server.py:/expected/server.py:ro" motiphysio-peaks:local \
		sh -ec 'test "$$(id -u)" = 10001; for file in /expected/*.py; do cmp "$$file" "$${file##*/}"; done; \
		python -B -c "import sys, peak_service as s; assert \"torch\" not in sys.modules; \
		assert all(s.configure_peak(dict(PEAK_PROFILE=p, PEAK_POLICY=q))==(p,q) for p,q in s.SUPPORTED); \
		from server import Batcher; assert Batcher(None, pending_batches=3).capacity == 16"'

peaks-shape-check:
	docker run --rm --platform linux/amd64 --network none --pull never --read-only --cap-drop ALL \
		--tmpfs /tmp:rw,nosuid,nodev,size=512m \
		$(foreach m,test_peak_graph test_peak_runtime test_detector_graph precision_risk simcc_checks,-v "$(CURDIR)/local/$(m).py:/app/$(m).py:ro") \
		motiphysio-peaks:local python -B -m unittest -v test_peak_graph test_peak_runtime

math-check:
	@docker run --rm --platform linux/amd64 --network none --pull never --read-only --cap-drop ALL \
		--tmpfs /tmp:rw,nosuid,nodev,size=256m -v "$(CURDIR)/local/torch_math.py:/expected_math.py:ro" \
		-v "$(CURDIR)/local/torch_math_service.py:/expected_service.py:ro" motiphysio-math:local \
		sh -ec 'test "$$(id -u)" = 10001; cmp /expected_math.py torch_math.py; cmp /expected_service.py torch_math_service.py; \
		python -B -c "import sys, torch_math_service as s; assert \"torch\" not in sys.modules; \
		assert all(s.configure_math(dict(MATH_PROFILE=k))==k for k in s.torch_math.profiles())"'

.PHONY: math-shape-check
math-shape-check:
	@docker run --rm --platform linux/amd64 --network none --pull never --read-only --cap-drop ALL --cpus=2 \
		--tmpfs /tmp:rw,nosuid,nodev,size=512m -v "$(CURDIR)/local/torch_math_shape.py:/app/torch_math_shape.py:ro" \
		-v "$(CURDIR)/local/measurements/compute-floor-20261223.json:/expected-mac.json:ro" \
		motiphysio-math:local python -B torch_math_shape.py

compile-image:
	docker image inspect motiphysio-service:local >/dev/null
	docker build --platform linux/amd64 --pull=false -t motiphysio-compile:local -f inference/Dockerfile.compile .

compile-check:
	@docker run --rm --pull never --platform linux/amd64 --network none --read-only --cap-drop ALL \
		--tmpfs /tmp:rw,nosuid,nodev,exec,size=1g -e TORCHINDUCTOR_COMPILE_THREADS=1 \
		-v "$(CURDIR)/inference:/app:ro" -v "$(CURDIR)/local/check_inductor.py:/check.py:ro" \
		motiphysio-compile:local python /check.py

compile-graph-check:
	@$(RUN_LOCAL) -v "$(CURDIR)/inference:/app:ro" -v "$(CURDIR)/local/check_inductor.py:/check/check_inductor.py:ro" \
		motiphysio-compile:local python /check/check_inductor.py --features

cpu:
	$(RUN_LOCAL) $(IMAGE) python /check/evaluate.py --limit $(LIMIT) --batch $(BATCH) --http

.PHONY: cpu-timings cpu-head cpu-check cpu-tie-check cpu-validate cpu-pixels cpu-pose-pixels cpu-verify-pixels cpu-verify-prefetch
cpu-validate:
	$(RUN_LOCAL) $(IMAGE) python /check/evaluate.py --profile $(PROFILE) --seed $(SEED) \
		--limit $(LIMIT) --batch $(BATCH) --http-burst $(HTTP_BURST)

cpu-check:
	$(RUN_LOCAL) -v "$(CURDIR)/inference:/app:ro" -v "$(CURDIR)/local/model_checks.py:/check/model_checks.py:ro" \
		$(IMAGE) python /check/model_checks.py -v

cpu-tie-check:
	docker run --rm --network none --pull never --read-only --cpus 1 --cap-drop ALL \
		--tmpfs /tmp:rw,nosuid,nodev,size=256m --platform linux/amd64 \
		-v "$(CURDIR)/local/tie_order.py:/app/tie_order.py:ro" \
		-v "$(CURDIR)/local/test_onnx_tie_order.py:/app/test_onnx_tie_order.py:ro" \
		-e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 \
		$(IMAGE) python -B /app/test_onnx_tie_order.py --reference

cpu-pixels cpu-pose-pixels cpu-verify-pixels cpu-verify-prefetch:
	@$(RUN_LOCAL) -v "$(CURDIR)/inference:/app:ro" -v "$(CURDIR)/local/bench_pixels.py:/check/bench_pixels.py:ro" \
		$(IMAGE) python /check/bench_pixels.py --official $(if $(filter cpu-pose-pixels,$@),--pose) \
		$(if $(filter cpu-verify-pixels cpu-verify-prefetch,$@),--verify) $(if $(filter cpu-verify-prefetch,$@),--prefetch) \
			--threads $(CPU_THREADS) --limit $(LIMIT) --batch $(BATCH) --seed $(SEED)

cpu-timings:
	$(RUN_LOCAL) -v "$(CURDIR)/inference:/app:ro" $(IMAGE) python /check/evaluate.py \
		--profile $(PROFILE) --seed $(SEED) --limit $(LIMIT) --batch $(BATCH) --timings

cpu-head:
	$(RUN_LOCAL) -v "$(CURDIR)/inference:/app:ro" -v "$(CURDIR)/local/compare_head.py:/check/compare_head.py:ro" \
		$(IMAGE) python /check/compare_head.py --seed $(SEED) --limit $(LIMIT) $(if $(filter direct,$(PROFILE)),--direct)

.PHONY: cpu-loop
cpu-loop:
	@mkdir -p local/results
	@failed=0; for mode in $(PROFILES); do \
		echo "실제 모델 비교 $$mode"; \
		log=local/results/trial-$(SEED)-$$mode.log; \
		$(RUN_LOCAL) $(IMAGE) python /check/evaluate.py \
			--profile $$mode --seed $(SEED) --limit $(LIMIT) --batch 1 --http > $$log 2>&1 || { tail -10 $$log; failed=1; continue; }; \
		grep '^{' $$log; \
	done; exit $$failed

.PHONY: native-env native-export native-check native-validate native-load
native-env:
	@test -x $(NATIVE_PYTHON) || uv venv --python 3.14 local/results/native-env
	uv pip install --python $(NATIVE_PYTHON) --only-binary :all: -r local/requirements-native.txt

native-export:
	@mkdir -p $(NATIVE_GRAPH)
	docker run --rm --pull never --platform linux/amd64 --network none --read-only --cap-drop ALL \
		--tmpfs /tmp -e OMP_NUM_THREADS=$(NATIVE_THREADS) -e MKL_NUM_THREADS=$(NATIVE_THREADS) \
		-v "$(CURDIR)/local/export_cpu.py:/check/export_cpu.py:ro" \
		-v "$(CURDIR)/$(NATIVE_GRAPH):/export" $(IMAGE) python /check/export_cpu.py

native-check:
	$(NATIVE_PYTHON) local/native_checks.py
	$(NATIVE_PYTHON) local/simcc_checks.py
	$(NATIVE_PYTHON) local/test_detector_graph.py
	$(NATIVE_PYTHON) local/test_pose_graph.py
	$(NATIVE_PYTHON) local/test_half_weights.py
	$(NATIVE_PYTHON) local/test_compile_features.py
	$(NATIVE_PYTHON) local/test_prefetch_pixels.py

native-validate:
	OMP_NUM_THREADS=$(NATIVE_THREADS) MKL_NUM_THREADS=$(NATIVE_THREADS) $(NATIVE_PYTHON) -u local/evaluate.py \
		--native $(NATIVE_MODE) --profile filtered --seed $(SEED) --limit $(LIMIT) --batch $(BATCH) --http-burst $(HTTP_BURST)

native-load:
	@OMP_NUM_THREADS=$(NATIVE_THREADS) MKL_NUM_THREADS=$(NATIVE_THREADS) $(NATIVE_PYTHON) -u local/bench_model.py \
		--native $(NATIVE_MODE) $(LOAD_ARGS)

# 설치된 장비의 로컬 이미지로만 측정한다. 기본 장치는 CPU다.
.PHONY: device-validate device-load device-pipeline
device-validate:
	@$(RUN_LOCAL) $(DEVICE_FLAGS) -v "$(CURDIR)/inference:/app:ro" $(DEVICE_IMAGE) python /check/evaluate.py \
		--device $(BENCH_DEVICE) --precision $(BENCH_PRECISION) --profile $(PROFILE) \
		--limit $(LIMIT) --seed $(SEED) --batch $(BATCH) --http-burst $(HTTP_BURST) \
		$(MODEL_ARGS)

device-load:
	@$(RUN_LOCAL) $(DEVICE_FLAGS) -v "$(CURDIR)/inference:/app:ro" -v "$(CURDIR)/local/bench_model.py:/check/bench_model.py:ro" \
		$(DEVICE_IMAGE) python /check/bench_model.py --device $(BENCH_DEVICE) --precision $(BENCH_PRECISION) \
		--profile $(PROFILE) $(LOAD_ARGS) $(MODEL_ARGS)

device-pipeline:
	@test "$(words $(BATCH))" = 1 || { echo '한 번에 한 가지 배치 크기를 지정하세요.'; exit 2; }
	@$(RUN_LOCAL) $(DEVICE_FLAGS) -v "$(CURDIR)/inference:/app:ro" -v "$(CURDIR)/local/bench_model.py:/check/bench_model.py:ro" \
		-v "$(CURDIR)/local/bench_pipeline.py:/check/bench_pipeline.py:ro" \
		$(DEVICE_IMAGE) python /check/bench_pipeline.py --device $(BENCH_DEVICE) --precision $(BENCH_PRECISION) \
		--profile $(PROFILE) $(LOAD_ARGS) $(MODEL_ARGS)

.PHONY: onnx-env onnx-export onnx-validate onnx-compact onnx-check
onnx-env:
	@test -x $(ONNX_PYTHON) || uv venv --python 3.14 local/results/onnx-env
	uv pip install --python $(ONNX_PYTHON) --only-binary :all: -r local/requirements-onnx.txt

onnx-export:
	$(ONNX_PYTHON) local/onnx_export.py

onnx-compact:
	$(ONNX_PYTHON) local/onnx_compact.py

onnx-check:
	$(ONNX_PYTHON) -m unittest discover -s local -p 'test_onnx*.py'
	$(ONNX_PYTHON) -B local/test_ort_fastpath.py
	$(ONNX_PYTHON) -B local/test_direct_trt.py
	$(ONNX_PYTHON) -B local/test_trt_precision.py
	$(ONNX_PYTHON) -B local/test_trt_selective.py
	$(ONNX_PYTHON) -B local/test_trt_branches.py
	$(ONNX_PYTHON) -B local/test_trt_accuracy.py
	$(ONNX_PYTHON) -B local/test_trt_pipeline.py
	$(ONNX_PYTHON) -B local/test_trt_stream.py
	$(ONNX_PYTHON) -B local/test_l4_finish.py
	$(ONNX_PYTHON) -B local/test_l4_mixed.py
	$(ONNX_PYTHON) -B local/test_l4_kernels.py
	$(ONNX_PYTHON) -B local/test_l4_peaks.py
	$(ONNX_PYTHON) -B local/test_l4_flow.py
	$(ONNX_PYTHON) -B local/test_flow_review.py
	$(ONNX_PYTHON) -B local/test_l4_routed.py
	$(ONNX_PYTHON) -B local/test_routed_service.py
	$(ONNX_PYTHON) -B local/test_routed_candidate.py
	$(ONNX_PYTHON) -B local/test_l4_dual.py
	$(ONNX_PYTHON) -B local/test_dual_engine.py
	$(ONNX_PYTHON) -B local/test_dual_service.py
	$(ONNX_PYTHON) -B local/test_dual_evidence.py
	$(ONNX_PYTHON) -B local/test_dual_candidate.py
	$(ONNX_PYTHON) -B local/test_l4_tensor_report.py
	$(ONNX_PYTHON) -B local/test_tensor_service.py
	$(ONNX_PYTHON) -B local/test_tensor_candidate.py
	$(ONNX_PYTHON) -B local/test_l4_branches.py
	$(ONNX_PYTHON) -B local/test_l4_surge.py
	$(ONNX_PYTHON) -B local/test_l4_reserve.py
	$(ONNX_PYTHON) -B local/test_reserve_http.py
	$(ONNX_PYTHON) -B local/test_reserve_candidate.py
	$(ONNX_PYTHON) -B local/test_l4_endurance_reserve.py
	$(ONNX_PYTHON) -B local/test_l4_tactics.py
	$(ONNX_PYTHON) -B local/test_gpu_pose.py
	$(ONNX_PYTHON) -B local/test_l4_warp.py
	$(ONNX_PYTHON) -B local/test_nvjpeg.py
	$(ONNX_PYTHON) -B local/test_admission_limits.py
	$(ONNX_PYTHON) -B local/test_surge_candidate.py
	$(ONNX_PYTHON) -B local/test_dual_release.py
	$(ONNX_PYTHON) -B local/test_l4_endurance_routes.py
	$(ONNX_PYTHON) -B local/test_hybrid_review.py
	$(ONNX_PYTHON) -B local/test_precision_frontier.py
	$(ONNX_PYTHON) -B local/test_blend_engine.py
	$(ONNX_PYTHON) -B local/test_peak_adaptive.py
	$(ONNX_PYTHON) -B local/test_request_rate.py
	$(ONNX_PYTHON) -B local/test_peak_graph.py
	$(ONNX_PYTHON) -B local/test_peak_runtime.py
	$(ONNX_PYTHON) -B local/test_torch_math.py
	$(ONNX_PYTHON) -B local/test_compute_floor.py
	$(ONNX_PYTHON) -B local/test_pad_floor.py
	$(ONNX_PYTHON) -B local/test_precision_fallback.py
	$(ONNX_PYTHON) -B local/test_precision_scope.py
	$(ONNX_PYTHON) -B local/test_fast_jpeg.py
	$(ONNX_PYTHON) -B local/test_joint_stability.py
	$(ONNX_PYTHON) -B local/test_fused_engine.py
	$(ONNX_PYTHON) -B local/test_fused_service.py
	$(ONNX_PYTHON) local/test_int8_export.py
	$(ONNX_PYTHON) local/test_detector_padding.py
	$(ONNX_PYTHON) local/test_person_only.py
	$(ONNX_PYTHON) local/test_jpeg_review.py
	$(ONNX_PYTHON) local/test_warp_review.py

onnx-validate:
	$(ONNX_PYTHON) local/onnx_validate.py --seed $(SEED) --limit $(LIMIT) --batch $(BATCH) --threads $(ONNX_THREADS)

.PHONY: cpu-case native-case
cpu-case:
	@$(RUN_LOCAL) -v "$(CURDIR)/local/inspect_case.py:/check/inspect_case.py:ro" \
		$(IMAGE) python /check/inspect_case.py --profile $(PROFILE) "$(CASE)"

native-case:
	@OMP_NUM_THREADS=$(NATIVE_THREADS) MKL_NUM_THREADS=$(NATIVE_THREADS) $(NATIVE_PYTHON) \
		local/inspect_case.py --native $(NATIVE_MODE) "$(CASE)"

.PHONY: modal-env modal-plan
modal-env:
	@test -x $(MODAL_PYTHON) || uv venv --python 3.13 local/results/modal-env
	uv pip install --python $(MODAL_PYTHON) -r local/requirements-modal.txt

# 원격 함수는 자동으로 시작하지 않는다.
modal-plan:
	$(MODAL_PYTHON) local/modal_pilot.py

.PHONY: optimize
optimize: check
	$(PYTHON) local/optimize.py --gpu-rps 2
	$(PYTHON) local/optimize.py --gpu-rps 30 --custom
	$(PYTHON) local/candidate.py --reserve
