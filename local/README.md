# 로컬 모의시험

프로젝트 루트에서 실행한다. `simulate.py`는 Python 표준 라이브러리만 사용하며 인터넷이나 GPU가 필요 없다. `bench.py`는 127.0.0.1의 임시 포트에서 실행하고 실험 후 서버를 종료한다. 두 도구 모두 시험 제출이나 AWS 호출을 하지 않는다.

## 제출 이미지 만들고 확인하기

[새 실행기](fused_engine.py)를 쓰는 [서비스](fused_service.py)의 이미지는 네트워크 없이 만든다. 먼저 필요한 것은 둘이다. 기반 이미지(파이썬과 CUDA 라이브러리만 든 런타임)는 아래 첫 명령으로 한 번만 만들고, 이때는 네트워크로 패키지를 받는다. 두 모델 파일은 `make onnx-export onnx-compact`로 준비한다.

```sh
docker build --platform linux/amd64 --target ort-cuda -t motiphysio-ort-cuda-runtime:local - < inference/Dockerfile.ort
.venv/bin/python -B local/fused_image.py motiphysio-pose-baked:t26
.venv/bin/python -B local/fused_image.py motiphysio-pose-baked:t26 --check --record local/measurements/image-t26-20261229.json
cd local && results/onnx-env/bin/python -B -m unittest test_joint_stability test_fused_engine test_fused_service
```

둘째 명령은 이미지를 만들고 그 안의 파일이 지금 소스와 같은지 확인한다. 만드는 도중에 직접 만든 GPU 커널을 모두 L4용으로 컴파일해 이미지에 넣고, 엔진이 찾는 커널이 빠짐없이 있는지 확인한다. 셋째 명령은 이미지 번호와 파일 해시를 새 파일에 남긴다(이미 있으면 멈춘다). 넷째 명령은 GPU 없이 두 모델 전체의 출력을 원래 모델과 대조하는 시험이다. 직접 만든 CUDA 커널 가운데 FP32인 것은 소스를 CPU용으로 컴파일해 그대로 돌리고, FP16인 것(합성곱 포함)은 같은 계산을 하는 흉내로 바꾼다. FP16 커널과 CUDA 그래프, 처리량은 L4에서만 확인할 수 있다.

## 방식 전환과 접수 규칙 재생하기

```sh
cd local && results/onnx-env/bin/python -B pace_replay.py 45
cd local && results/onnx-env/bin/python -B -m unittest test_pace_replay
```

[재생기](pace_replay.py)는 호스트 여러 대와 로드밸런서를 가상 시각으로 돌려 [전환 규칙](fused_service.py)(`Pace`)을 비교한다. 서버의 접수·배치 코드와 전환 규칙은 실제 코드이고 GPU·디코딩·전송 시간만 흉내 낸다. 규칙마다 503 비율, 한 대가 1초에 답한 수, 응답 시간을 낸다. 명령의 45는 FP32로 다시 계산하는 시간(ms)이다. 빼면 혼자 돌 때의 31ms로 본다. 규칙을 바꾸면 이 시험으로 두 가지를 본다. 두 대만 남은 3단계에서 503이 거의 없어야 하고, 여덟 대의 4단계에서 보통 방식에 남는 호스트가 없어야 한다. GPU 시간은 L4 한 대로 잰 값이라 커널을 바꾸면 파일 위쪽의 상수도 다시 맞춘다.

## 정밀도와 전송 방식 비교

아래 명령은 네트워크를 사용하지 않는다. 빈 폴더에 허용 목록의 파일만 준비하고, 모의 추론과 루프백으로 중단·재개를 검사한다. 변환한 모델 입력과 임의 JPEG 주석을 검증하고 연습 정답은 로컬에 둔다. 모의 기록으로는 처리량이나 점수를 산출하지 않는다.

```sh
.venv/bin/python -B local/l4_focus_report.py pack local/results/check-focus/pilot
.venv/bin/python -B local/l4_focus_report.py rehearse local/results/check-focus/pilot
.venv/bin/python -B local/l4_refine_report.py pack local/results/check-refine/pilot
.venv/bin/python -B local/l4_refine_report.py rehearse local/results/check-refine/pilot
.venv/bin/python -B local/l4_finish_report.py pack local/results/check-finish/pilot
.venv/bin/python -B local/l4_finish_report.py rehearse local/results/check-finish/pilot
.venv/bin/python -B local/l4_mixed_report.py pack local/results/check-mixed/pilot
.venv/bin/python -B local/l4_mixed_report.py rehearse local/results/check-mixed/pilot
.venv/bin/python -B local/l4_kernels_report.py pack local/results/check-kernels/pilot
.venv/bin/python -B local/l4_kernels_report.py rehearse local/results/check-kernels/pilot
.venv/bin/python -B local/l4_peaks_report.py pack local/results/check-peaks/pilot
.venv/bin/python -B local/l4_peaks_report.py rehearse local/results/check-peaks/pilot
.venv/bin/python -B local/l4_flow_report.py pack local/results/check-flow/pilot
.venv/bin/python -B local/l4_flow_report.py rehearse local/results/check-flow/pilot
.venv/bin/python -B local/l4_routed_report.py pack local/results/check-routed/pilot
.venv/bin/python -B local/l4_routed_report.py rehearse local/results/check-routed/pilot
```

* [정밀도 비교](l4_focus.py)는 배치 4에서 검출과 관절의 FP32·FP16 조합, 불확실한 사진의 재검사, 동적 TensorRT와 ONNX Runtime을 검사한다. 156개 측정 항목이 있다.
* [전송과 재추론 비교](l4_refine.py)는 서버와 같은 [엔진 구성](trt_pipeline.py) 13종을 쓴다. 정해진 24개 HTTP 정책마다 독립 부하 6개와 30초 연속 부하 1개를 실행하고 각 구성의 1,000장 직접 추론을 더해 181개다. 직접 TensorRT 엔진은 배치 4·8·16, 빌더 최적화 수준 0이다. 이 수준은 [TensorRT 10.4의 빠른 빌드 옵션](https://github.com/NVIDIA/TensorRT/blob/release/10.4/include/NvInfer.h#L8873-L8884)이며 실행 단계에서 가장 빠른 커널을 보장하지 않는다.
* [검출·관절 정밀도와 전처리 비교](l4_finish.py)는 [실제 서버와 같은 설정](finish_runtime.py) 10개, HTTP 정책 14개로 총 108개 항목을 측정한다. 1,044개 입력과 코드를 검증하고, 리허설에서 5개 기록을 빼고 재개해도 같은 구성이 맞는지 대조한다. TF32 허용과 차단은 별도의 프로세스에서 실행한다. TF32를 허용해도 모든 층이 그 형식을 썼다는 뜻은 아니다. 직접 TensorRT는 두 모델의 정밀도를 따로 바꾸거나 관절 전처리를 1·2개 스레드로 비교한다. 이 실험에서 초당 209건과 750건의 독립 부하는 각각 10초로 늘렸다. 다른 실험과 비교할 때는 측정 시간과 전송 수를 확인한다.
* 직접 TensorRT의 `ORT_BACKEND`는 `direct-trt-` 뒤에 구성 이름을 붙인다. 예를 들어 `direct-trt-wide`는 `BATCH_SIZE=8`로 쓴다. 선택한 일부 연산에 FP32를 강제하는 구성은 원본 해시, 연산별 제약과 엔진의 입출력 형식을 기록한다. 융합 등으로 확인이 불가능한 층과 누산 정밀도는 미확인으로 구분한다. 재추론은 같은 요청의 JPEG에서 디코딩한 사진으로만 수행한다.
* 측정 시 엔진과 실행 문맥의 초기화, HTTP 스레드 예열, 요청 중의 그래프 재생을 구분한다. 앞선 비교에서 준비한 엔진의 재사용 기록은 새 서버의 첫 기동 시간으로 해석하지 않는다. 실제 실행에서 받은 디렉터리를 같은 도구의 `collect <pilot 폴더> --results <회수 폴더>`로 확인한다. `--partial`로 누락 목록과 완료한 구간만 검토할 수 있다. 조건을 대조할 때는 `.venv/bin/python -B local/startup_review.py <후보 YAML> --runtime ort-runtime --report <집계 JSON> --check-evidence`를 사용한다. 공식 제출과 AWS의 이미지 기동 시험은 수행하지 않는다.

### 연산별 정밀도와 커널 선택

[입력과 출력 정밀도 비교](l4_mixed.py)는 PyTorch 4종과 TensorRT 6종의 직접 추론 10건, HTTP 정책 12개에 대한 부하 84건을 비교한다. 합성곱별 TF32 허용과 cuDNN의 알고리즘 탐색은 독립 프로세스에서 수행한다. 정밀도 설정과 실제 CUDA 그래프 재생 수를 로컬에서 다시 확인한다.

[커널 탐색](l4_kernels.py)은 직접 TensorRT 8종과 HTTP 정책 12개로 92건을 비교한다. 각 후보가 처음 기동할 때부터 따로 재고, 두 모델의 빌더 최적화 수준·배치 프로파일·정밀도 지정 내역을 검증한다. 캐시를 불러온 기록은 새 인스턴스의 시작 시간에서 제외한다.

### TensorRT의 분류·위치 계산과 연산 형식

[TF32 설정 비교](l4_tensor.py)와 [검출 경로 비교](l4_branches.py)는 각각 모델 7개와 HTTP 정책 11개를 84개 항목으로 검사한다. 실행 프로세스마다 TF32 허용 여부를 분리한다. 빌더에 지정한 플래그와 합성곱 입출력 형식을 검사하므로 Tensor Core의 실제 명령어와 누산 정밀도는 확인할 수 없다.

[검출기 정밀도 설정](trt_branches.py)은 세 해상도의 공통 출력 연산 12개를 FP32로 고정한다. `reghead`는 상자 위치, `clshead`는 사람 분류에 이르는 연산 18개를 각각 더 고른다. [검증기](l4_branches_report.py)는 출력 텐서 이름, 연산 종류, 순서와 소스 해시를 대조한다. `branch-pose`는 검출기 전체를 FP32로 유지하고 관절 엔진에만 TF32를 허용한다.

`make tensor-image-local`은 이미 준비된 로컬 런타임으로 두 실험의 서비스 이미지를 만든다. `make tensor-check`은 읽기 전용 amd64 컨테이너에서 22개 설정과 소스를 검사한다. `local/tensor_candidate.py <집계 JSON> --raw <회수 폴더> --bundle <측정 묶음>`은 각 실험의 원본과 서비스 설정, 템플릿을 로컬에서 대조한다. 원본과 대조하지 않은 요약은 별도로 표시한다.

### 관절 후보를 이용한 재검사

[재검사 계획](l4_peaks.py)은 직접 추론 8개와 HTTP 정책 14개를 합쳐 106개 항목을 검사한다. 검출과 관절을 FP16으로 처리한 뒤 [규칙](peak_policy.py)이 선택한 원본을 FP32 배치 1로 검출부터 다시 처리한다. 관절 분포의 최고점과 12칸 이상 떨어진 다른 후보의 점수 차이, 후보 간 평균 거리, 관절 신뢰도 하위 10% 지점을 사용한다. 서버가 다른 사진의 좌표나 정답을 참조하는 경로는 없다.

[검증기](peak_review.py)는 같은 묶음의 직접 추론 기록을 정답과 대조하고, 재검사를 끈 대조군에서 틀렸던 사진이 몇 장 회복됐는지와 새로 틀린 사진이 몇 장인지 센다. 미리 분리해 둔 200장도 따로 계산한다. 발송 원본과 판정 근거는 비공개 작업 폴더에 둔다. 로컬 서비스는 `make peaks-image-local`로 빌드하며 [실행기](peak_service.py)가 허용한 `PEAK_PROFILE`과 `PEAK_POLICY`를 함께 설정해야 한다.

### 포화 구간의 배치 실행과 완료 시각

[단계별 측정](l4_flow.py)은 5개 엔진의 직접 처리와 18개 HTTP 정책을 131개 항목으로 비교한다. 한 프로세스의 같은 엔진에서 기본 실행, 검출·관절 분리, 분리 후 포화 시 수집 시간 연장, 대기 공간 확장을 비교한다. 대기 공간을 늘려도 동시에 실행하는 모델은 단계마다 하나다. 서버는 각 배치의 검출·관절 시간과 HTTP 요청별 읽기·디코딩·대기·응답 생성 시간을 집계한다. [관측 시간](flow_stats.py)은 호출자의 벽시계 기준이다. GPU 내부 실행만 따로 재지는 않는다.

[포화 부하 분석](saturation_review.py)은 초당 209건과 750건을 각각 10초간 발송한 기록에서 구간 안에 도착한 정답, 종료 뒤에 도착한 정답과 실패를 나눠 센다. `flow`는 요청별 응답 완료 시각을 사용하고 이전 측정은 예정 발송 시각과 최대 발송 지연을 써서 상하한을 계산한다. 배치 채움률은 추론 장수를 최대 배치 크기와 실제 배치 수의 곱으로 나눈 값이다. 응답 지연 백분위는 정답에서만 구하고 503은 따로 표시한다.

엔진을 다시 불러온 측정과 새로 빌드한 측정이 섞이면 기본 수집을 거부한다. `--by-engine`을 주면 준비 기록이 다른 결과를 각각 보존한다. 같은 준비 기록에서 실행한 정책끼리만 차이를 계산한다. `--partial`은 누락 항목을 결과에 표시한다.

[정책별 차이](policy_pairs.py)는 같은 사진 순번에서 한쪽만 제때 응답했을 때 늘어난 정답과 양쪽이 모두 응답했을 때 바뀐 판정을 분리한다. 같은 사진이 두 번 이상 올 수 있다. 양쪽이 같은 사진을 처리했더라도 요청 순번이 다르면 별개로 센다. 사진별 정오 판정이 일관된지도 별도로 검사한다.

[단계별 분석](flow_review.py)은 직접 추론의 전체 지연, HTTP의 디코딩·큐·추론·응답 생성, 검출과 관절 작업자의 배치별 시간을 나눠 표시한다. `--brief`를 빼면 JSON을 생성하고 `--partial`은 미완료 항목을 분리한다. 두 작업자의 시간이 겹쳐도 실제로 GPU 연산을 동시에 실행했는지는 알 수 없다.

[도착 간격 분석](arrival_review.py)은 한 대에서 관찰한 시간으로 3단계의 도착 형태와 미처리 요청 수에 따른 분산을 모의한다. 이전 측정에 작업자 시간이 없으면 연속 응답 완료 시간의 차이를 이용한다. 7대에서의 거절과 장애 감지 지연을 각각 기록한다. 실측과 모의 전환의 오차는 `holdout`에 기록한다.

```sh
.venv/bin/python -B local/flow_review.py "$L4_PACKAGE" "$L4_RESULTS" --brief
.venv/bin/python -B local/arrival_review.py "$L4_PACKAGE" "$L4_RESULTS" --tag flow-four-main --route least random rr --shape independent iid --queue 1 --seed 233 541 739 --brief
```

### 부하별 재검사

[도착률 측정](request_rate.py)은 접수 공간이 가득 차서 곧바로 거절한 요청도 센다. 200ms에 10건 이상 들어오면 다음 배치부터 혼잡 규칙을 적용한다. 마지막 급증 후 500ms가 지나고 최근 500ms에 도착한 요청이 16건 이하면 평시 규칙을 복원한다. 시각 외에 요청 ID, 사진, 추론 결과를 보관하지 않는다.

[비교 계획](l4_routed.py)은 PyTorch 3종과 TensorRT 6종에 대해 평시·혼잡 시 각 1,000장을 직접 검사하고 15개 HTTP 정책을 비교한다. 혼잡 전수 검사에서는 관측기에 입력 급증 신호만 주고 사진 1,000장은 새로 추론한다. 신호 자체는 실제 HTTP 발송량과 성공 수에 포함하지 않는다. [추가 검증](l4_routed_report.py)에서 급증 신호, 실제 접수 수, 상태별 처리 수, 재검사 수와 그래프 실행 수를 대조한다.

* [PyTorch 경로](peak_adaptive.py)는 한 작업자의 FP16과 FP32 그래프를 사용한다. 한 배치 도중에 새 신호가 들어와도 처음 고른 규칙을 유지한다.
* [TensorRT 경로](blend_engine.py)는 관절당 신뢰도와 사진당 여섯 개의 이동량을 장치에서 함께 축약한다. 실제 사람 상자에 맞춰 이동량을 픽셀과 밀리미터로 환산한다. 선별된 사진은 ONNX Runtime CUDA의 별도 FP32 경로에서 검출부터 다시 실행한다.
* [두 정밀도 전환](l4_dual.py)은 평시 FP32와 급증 시 선택 정밀도 TensorRT를 각각 다른 엔진으로 준비한다. 검출 시 선택한 엔진을 관절 추론까지 유지하고 양쪽 경로의 실제 작업자에서 1~4장씩 예열한다. 전수 검사 6개와 10개 정책의 부하 검사 70개를 [독립 검증](dual_evidence.py)한다. 대기열이 가득 찬 뒤의 거절도 수요와 실패에 넣는다.
* [접수 한도 비교](l4_surge.py)는 평시 FP32에서 혼잡 시 3종의 TensorRT 엔진으로 전환한다. `split`은 처리 중인 요청을 포함해 8건까지 접수한다. `trim`과 `fill`은 평시 12건을 받고 혼잡 시에는 새 접수 한도를 8건으로 낮춘다. 먼저 접수한 일은 계속 처리한다. `fill`은 포화 상태에서 자리가 나면 최대 8ms 동안 다음 배치에 넣을 요청을 더 모은다. 직접 실행 6개와 HTTP 63개를 대조한다.
* `make routed-images-local`은 각 런타임 이미지가 준비된 로컬 Docker에서 [재검사 이미지 두 개](../inference/Dockerfile.routed)와 [독립 엔진 이미지](../inference/Dockerfile.dual)를 빌드한다. `make routed-check`은 읽기 전용·네트워크 차단 상태에서 사용자 번호 10001, 모델 파일과 소스, 46개 설정을 확인한다. 이 중 두 엔진을 사용하는 설정은 31개다. GPU 기동은 따로 검증한다.

[전환 전후 비교](hybrid_review.py)는 6차의 FP32 저부하 결과에 5·6·8차의 고부하 결과를 조합한다. 장애가 난 단계를 바꾼 5개 경우의 평균과 최저점을 제시한다. 이 조합에는 전환 중 처리 손실이나 메모리 경쟁이 들어 있지 않다. `--dual`로 두 엔진을 함께 사용한 9차 HTTP 실측과 비교하고 엔진 설정 차이를 확인한다. 실험 묶음과 원본 기록이 남아 있는 로컬에서만 실행한다.

```sh
.venv/bin/python -B local/hybrid_review.py --brief --cases observed guarded
.venv/bin/python -B local/distribution_review.py --shape iid --seed 47 233 947 1259 --factor 1 1.05
.venv/bin/python -B local/distribution_review.py --ramp-only --strategies guard reserve --shape iid independent spread together --seed 47 947 1259 --factor 1 1.05
.venv/bin/python -B local/l4_surge_report.py pack local/results/check-surge/pilot
.venv/bin/python -B local/l4_surge_report.py rehearse local/results/check-surge/pilot
```

[재검사 대상 선택](precision_frontier.py)은 대조군 1,000장 신호를 개발 600장과 별도 평가 200장씩으로 나눴다. [개발 집합에서 선택한 단일 조건](measurements/peak-frontier-20261223.json)은 `mid_xy >= 0.4375`이다. 관절 후보의 원본 사진상 평균 이동량만 쓴다. 163장을 골라 기존 오답 11건을 포함했다. 사전에 고정한 두 조건 조합은 35장을 골랐지만 오답 2건을 놓쳤다. 이 숫자는 선별 성능이고 FP32 복구 결과와 구분한다. `route-fixed`는 이 단일 조건을 계속 사용하고, `route-axis`는 급증할 때 `low`를 적용한다.

### 대기열과 요청 간격

[부하별 대기 공간](l4_surge.py)은 평시와 혼잡 시 모두 1배치가 기다릴 수 있는 `split`, 평시 2배치에서 혼잡 시 1배치로 줄이는 `trim`, 같은 조건에서 혼잡 시에만 최대 8ms 더 모으는 `fill`을 비교한다. 엔진 3쌍과 대기 정책 3개에 총 69개 항목이 있다.

[불규칙한 유입](l4_reserve.py)은 각 전환 구간의 요청 210·240·210건을 고정한 후 구간 안의 발송 시각을 난수 시드 947로 정하고 정렬한다. 기존 규칙 `base`와 75ms 안에 11건 또는 250ms 안에 24건이 들어올 때 전환하는 `guard`를 비교한다. `reserve`와 `tight`는 4장으로 찬 검출 배치 뒤에 각각 2건·3건 이상이 더 기다리면 그 배치만 먼저 가속한다. 이때의 대기량은 현재 배치를 꺼낸 뒤의 값이다. 한 번 선택한 배치의 검출과 관절은 같은 정밀도 정책을 따른다. 총 90개 항목에서 실제 도착과 배치 선택도 함께 대조한다.

[엔진 탐색](l4_tactics.py)은 단일 모델의 TensorRT 최적화 수준과 배치 크기에 따른 5개 설정을 40개 항목으로 비교한다. 배치 크기 1은 고정이고 크기 2와 4는 1부터 상한까지의 동적 범위다. 모델 빌드에 걸리는 시간도 별도로 기록한다.

### GPU 관절 입력과 JPEG 처리

[관절 입력 대조](l4_warp.py)에서는 TensorRT 혼합 정밀도와 FP32 각각에 대해 OpenCV, Triton, PyTorch CUDA로 관절용 입력을 만든다. 같은 정밀도에 쓰인 엔진 파일이 다르면 정확도와 속도 차이를 입력 생성 방식의 효과로 해석하지 않는다. 검출과 관절 단계의 GPU 연산, 혼합 배치와 CPU 처리 이미지 수를 따로 센다.

이 실험은 일회용 L4에서만 기본 환경 설치 뒤 `bash pilot/gcp_nvjpeg.sh`를 실행한다. [NVIDIA 배포 휠](https://pypi.org/project/nvidia-nvjpeg-cu12/12.3.1.117/)의 해시와 내부 라이브러리를 확인한다. OpenCV 대조군의 전수 검사에 이어 별도로 각 1,000장을 디코딩하고 추론한다. [nvJPEG](https://docs.nvidia.com/cuda/archive/12.4.1/nvjpeg/index.html)는 기본 백엔드와 BGR 인터리브 출력을 쓰며 고정 메모리로 다시 복사하는 비용도 포함한다. 하드웨어 디코딩 사용을 전제하지 않는다. `.venv/bin/python -B local/nvjpeg_review.py "$L4_PACKAGE" "$L4_RESULTS"`로 같은 엔진과 사진을 사용했는지, 두 경로의 오답이 어디서 바뀌었는지 대조한다.

### 37분 연속 부하의 준비와 채점

아래 예시는 서버 한 대가 8대 중 첫 번째 몫을 받는 경우다. `refine`과 `scoped-split`은 같은 비교 계획에 들어 있는 계열과 HTTP 정책의 예시다. `pack`과 `rehearse`는 로컬 명령이다. 새 경로를 사용한다.

```sh
.venv/bin/python -B local/l4_endurance_report.py pack local/results/check-duration/pilot --source refine --policy scoped-split
.venv/bin/python -B local/l4_endurance_report.py rehearse local/results/check-duration/pilot --source refine --policy scoped-split
```

리허설에서는 7초간 모의 요청 985건의 발송 순서와 응답을 대조한다. 포화 구간의 503은 실패로 기록한다. 37분 실측은 같은 워커의 준비 25건, 채점 294,938건, 한가 75건을 10초씩 222개 파일로 보존한다. `collect <pilot 폴더> --results <회수 폴더>`로 로컬에서 연습 정답과 대조한다. 종료 집계, 단계별 사진 순서, 발송 지연, HTTP 상태와 모델 실행 횟수를 확인한다. `http-only.gz`는 추론 횟수 검증에 문제가 생겼을 때 원인을 확인하는 자료다. 최종 집계가 빠진 경우에는 채점하지 않는다.

`--source surge --policy surge-fast-fill`로 준비하면 시간대별로 접수 한도와 엔진이 함께 바뀐다. 회수 후 서버의 요청 도착 시각을 재생해 혼잡 진입과 해제, 대기 한도 변경, 거절된 요청을 포함한 실제 수신 건수를 대조한다. 공개 요약에는 요청별 도착 시각과 응답 좌표를 싣지 않는다.

[장애별 점수 추정](endurance_projection.py)은 연속 실행의 원본 222개를 다시 읽고 응답별 지연 분포를 확인한다. 채점 구간의 174개 시점에 한 대가 빠지는 경우를 두 시나리오로 계산한다. 8대로 확대하는 과정에서 전체 발송 수는 2,359,500건으로 고정한다. 실제 ALB 경유나 장애 복구 시간은 확인할 수 없다.

```sh
.venv/bin/python -B local/endurance_projection.py "$L4_PACKAGE" "$L4_RESULTS"
.venv/bin/python -B local/endurance_projection.py "$L4_PACKAGE" "$L4_RESULTS" --fixed-idle
```

### 검출 동점과 긴 응답 시간

`make cpu-tie-check`는 로컬 기준 컨테이너에서 MMDetection의 사람 상자 선택과 [동점 처리](tie_order.py)를 대조한다. [시간 비교 도구](tie_bench.py)는 직접 TensorRT 부하 기록에서 처음 500ms를 넘긴 입력을 찾아 CPU FP32로 검출기를 다시 실행한다. 동일한 후보에 기존 전체 겹침 제거와 단축 경로를 교대로 적용해 출력이 일치할 때만 걸린 시간을 보여 준다. 아래 두 인자는 측정 당시 보존한 묶음과 그 묶음으로 얻은 원본 기록이다. 코드가 바뀌면 새로 만든 묶음으로 이전 기록을 읽을 수 없다.

```sh
local/results/onnx-env/bin/python -B local/tie_bench.py \
  "$PILOT" "$RAW/transition-graphs-main.json.gz" --repeats 4
```

## 변형 사진에서 재추론 기준 평가

[맥 GPU 실행기](metal_calibrate.py)는 원본 1,000장을 먼저 600·200·200장으로 나눈다. 각 집합 안에서만 공식 연습 도구로 잘라내기·반전·재인코딩을 적용한다. 변형 전 좌표는 사용하지 않는다. 변형된 JPEG를 FP32 배치 1로 다시 처리한 결과와의 차이를 측정한다. 개인 식별자·파일명·사진·관절 좌표는 집계에 남기지 않는다.

```sh
local/results/onnx-env/bin/python -B local/metal_calibrate.py --out local/results/calibration
local/results/onnx-env/bin/python -B local/risk_frontier.py local/results/calibration
```

[기준 선택](risk_frontier.py)은 개발 집합에서 최대 3개 신뢰도 임곗값의 조합을 고른다. 검증 집합에서 남은 불일치 수, 개발 집합 불일치 수, 재추론 비율 순으로 비교한다. 마지막 집합은 선택이 끝난 뒤에 읽는다. 결과를 서비스 설정에 자동 적용하지 않는다.

## L4 측정 전 통합 검사

프로젝트 루트에서 `make l4-preflight`를 실행한다. 기존 x86 런타임 이미지, 기본·네이티브·ONNX 가상 환경, 연습 데이터와 축약 ONNX 파일을 사용한다. 외부 GPU 호출, 인스턴스 생성, 이미지 공개와 시험 제출은 포함하지 않는다.

1. `make image-local`은 로컬 `motiphysio-runtime:local`에 현재 서버 파일을 복사한다. 이미지 안의 소스와 작업 트리의 파일, 두 가중치 해시, 실행 사용자와 모듈 로딩을 비교한다.
2. `check`, `native-check`, `onnx-check`, `cpu-check` 후 [실제 컨테이너 검사](check_service.py)를 실행한다. 소스와 정답은 컨테이너에 마운트하지 않는다. 시드 233의 첫 사진으로 상태 확인, 요청 ID, 좌표와 10초 제한을 검사하고 임시 컨테이너를 종료한다.
3. `make ort-service-check`는 별도 폴더로 분리한 ONNX 서버에서 실제 연습 사진 4장을 CPU로 처리한다. [부하 전환 검사](check_transition.py)는 기존 L4 측정 시간으로 모의 추론한다. 한 배처에서 10초씩 초당 21·24·21건을 처리하고 별도 구간에서 초당 750건을 2초 동안 보낸다. 모의 좌표는 형식 확인용이며 정답률은 계산하지 않는다.
4. 기본 폴더는 `local/results/l4-fixed/pilot`이다. 없으면 1,000장의 번호를 다시 매기고 주석을 추가한다. 검출기와 관절 모델의 축약 ONNX, 설정, 실행 코드 등 총 1,031개 파일을 해시 목록으로 검증한다. 정답은 로컬에만 남긴다. 소스를 수정했다면 새 빈 위치를 `L4_DIR`에 지정한다. 기존 파일을 임의로 덮어쓰지 않는다.
5. `make l4-rehearse`는 모의 모델과 루프백으로 저장 경로를 실행한다. HTTP 구간은 단축한다. 기본 모델 배치 3, 적응형 배치 2, 가변·고정 CUDA 최고 부하와 가변·고정 TensorRT 부하 전환 기록을 누락시킨 뒤 이 여섯 건만 복구됐는지 확인한다. 임시 주소로 163개 배포 설정을 메모리에서만 공식 검사기에 넣는다. 리허설에서는 승자 파일이 생기지 않는다.

### 한 번의 실측에서 비교하는 범위

`L4_SUITE=full`이 기본값이다. 306건에 가변 길이와 고정 길이 출력을 포함한다. 선택 측정에서는 **묶음을 만들 때** 가변 길이(`dynamic`), 고정 길이(`fixed`), 상위 점수와 좌표 요약(`ranked`) 중 한 방식을 지정한다. 세 모드 모두 적응형 → 기본 PyTorch → CUDA → TensorRT 순서로 238건을 검사한다. 컴파일 진단은 별도다. 각 엔진에서 사진 1,000장, HTTP 6구간과 부하 전환 검사는 유지한다. 선택 범위가 패키지 식별값에 포함되어 다른 실험과 이어서 실행하거나 사후에 범위를 줄일 수 없다.

```sh
make L4_SUITE=dynamic L4_DIR=local/results/l4-selected/dynamic l4-pack l4-rehearse
make L4_SUITE=fixed L4_DIR=local/results/l4-selected/fixed l4-pack l4-rehearse
make L4_SUITE=ranked L4_DIR=local/results/l4-selected/ranked l4-pack l4-rehearse
.venv/bin/python -B local/plan_review.py
```

[시간 계산](plan_review.py)은 프로젝트 안에 저장된 이전 L4 실측값으로 준비, 저장, 추가 지연을 가정해 비교한다. 새로 장비를 시작하지 않는다. [집계](measurements/plan-20261223.json)의 5개 조건은 예상치의 민감도를 보여 주며 실제 완료 확률은 알 수 없다. 선택 모드에서는 4개 파일을 일부러 누락시켜 복구를 확인한다.

`ranked`는 검출 출력의 상위 두 사람 점수·위치, 보수적인 전체 후보 개수, 최상위 박스 거리만 읽는다. 보통 사진당 36바이트이며 동점이나 후보 상한 근처에서는 그 사진의 2,822,400바이트를 추가로 읽고 원래 후처리를 재현한다. 입력은 배치 4로 강제 패딩하지 않는다. [동점 검사](test_onnx_tie_order.py)에서 같은 점수의 정렬은 장치에 따라 달라질 수 있다. 각 측정은 전체 원본 1,000장의 좌표와 새로 들어온 HTTP 응답을 별도로 확인한다.

[실험 설정](l4_plan.py)과 [실행기](l4_sweep.py)는 이전 64장용 `gcp_pilot.py`와 분리했다. 평가 기준과 코드가 다른 측정의 원시 기록은 합치지 않는다. 새 패키지에 들어 있는 `l4_sweep.py`는 아무 옵션 없이 실행하면 계획만 출력한다.

| 순서 | 확인 항목 | 완료 기록 |
|---|---|---:|
| 기본 비교 | 시드 233의 같은 24장으로 FP32 1개와 FP16 12개 조합을 배치 1·2·3·4·8에서 실행 | 65 |
| 전체 사진 검사 | 기존 direct FP16 배치 4, 가장 빠른 변경안의 배치 4, 대조군까지 포함한 최단 시간 후보의 배치 3과 8. 각 1,000장 | 4 |
| HTTP | 위 4개 설정에 선행 처리 켜기·끄기, 추가 대기 배치 1개 또는 추가 배치 없이 과부하 때 35ms 대기. 각 6구간 | 96 |
| 연속 부하 전환 | 변경안의 배치 4, 선행 처리 활성, 추가 대기 배치 0개, 과부하 대기 35ms. 서버 재시작 없이 660건 | 1 |
| 적응형 | 배치 1~8 사전 검사, FP32 배치 1·2와 FP16 배치 3·4·8 각 1,000장, 6구간 HTTP와 연속 부하 전환 | 20 |
| ONNX 사전 검사 | CUDA와 TensorRT FP16의 가변·고정 출력 4개 엔진을 각각 배치 1·2·3·4로 실행 | 16 |
| ONNX 전체 사진 검사 | 네 엔진으로 각각 배치 4에서 1,000장 실행 | 4 |
| ONNX HTTP | 엔진별 대기 정책 2개와 검출·관절 분리 정책 1개를 각각 6구간과 연속 부하 전환에서 검사 | 84 |
| 독립 진단 | 특징 추출 컴파일 4개 조합을 각각 배치 1·2·3·4로 실행 | 16 |

전체 306건은 ONNX 포함 구성 기준이다. 원격에서는 정답을 볼 수 없으므로 PyTorch 후보만 5가지 배치에서 JPEG 디코딩과 모델 실행에 걸린 시간 합으로 추린다. 속도 예선에서 제외된 조합은 전체 정답률이 더 높아도 최종 순위에 들어가지 않는다. 검출·관절 그래프는 캡처와 재실행 횟수를 확인한다. 상한 8인 서버의 부분 배치 6·7은 일반 경로를 사용한다. 컴파일은 진단에만 쓴다. ONNX는 각 엔진을 하나의 프로세스에서 한 번 예열한 뒤 전체 검사를 수행한다. 예열한 배치, 실행 장치, 입출력 바인딩과 TensorRT의 배치 범위를 검증한다.

모든 정책은 시드 233으로 섞은 같은 사진 순서를 사용한다. HTTP 6구간의 시작 번호는 0, 2, 44, 92, 134, 237이다. 연속 전환은 340부터 999까지다. 앞의 네 구간 134건과 고부하 두 구간의 첫 103건씩, 연속 전환 660건을 합치면 1,000장 모두가 한 번씩 포함된다. 추가 요청은 이어서 순환한다. 거절된 사진은 정답 검증에 포함할 수 없으므로 구간에 보냈다고 전부 추론됐다고 보지 않는다. 1,000장은 3으로 나누어떨어지지 않아 배치 3에서는 마지막 한 장이 부분 배치다.

HTTP 6구간은 초당 1·21·24·21·209·750건을 구간마다 2초씩 발송한다. 24건은 3단계에서 한 대가 빠져 7대에 균등 분배되는 상황을 가정한다. 이와 별개로 30초 전환 검사에서 동일 대기열을 유지한다. 10초 단위의 복귀 후 성공률을 보고한다. AWS의 실제 ALB 분산, 인스턴스 종료·교체와 복구 시간은 검증할 수 없다.

### 실행 경계와 복구

원격 측정은 별도 승인을 받아 이미 할당된 단일 L4에서만 실행한다. 전송 대상은 패키지의 `manifest.json`과 그 목록에 있는 파일뿐이다. 준비 스크립트는 `$HOME/pilot` 아래에 패키지가 놓인 상태를 가정한다. `gcp_setup.sh`는 가중치와 의존성을 설치한다. ONNX 포함 시 기본 PyTorch와 분리된 환경을 구성하고 CUDA·TensorRT 라이브러리 준비 결과를 구분한다. GPU가 없는 로컬에서는 이 설치 절차를 실행하지 않는다.

실측 실행기는 `--run`과 `--seconds`를 모두 명시해야 한다. 허용 범위는 1~1,800초이며 지정 시간은 측정 프로세스에만 적용된다. 설치·전송·VM 종료 및 결제 관리는 별도로 필요하다. 시간 제한으로 과금이 차단되지는 않는다. 실행기는 VM을 생성하거나 삭제하지 않는다. 시간이 부족하면 미완료 상태로 남긴다. 재실행은 자동으로 하지 않는다.

완료한 결과는 `out/L4/`에 한 건씩 원자적으로 저장한다. 같은 패키지에 대해 `--resume`을 명시하면 저장된 결선 후보와 정상 기록을 유지하고 누락된 항목을 실행한다. 읽지 못하는 기록은 보존하면서 복구한다. 발송 지연이 1초를 넘은 기록은 별도 파일에 두어 다시 검사할 수 있다. 503은 정당한 실패로 집계한다. 실행 잠금으로 중복 측정을 막는다.

선별 실험에서 `--resume --repeat-incomplete`를 함께 지정하면 불완전한 모델의 기존 기록만 별도 폴더로 옮기고 해당 모델의 전수·HTTP 검사를 전부 다시 수행한다. 엔진을 준비하는 프로세스가 바뀌면 기동 시간과 디스크 재사용 상태도 바뀌기 때문이다. 완주한 다른 모델의 파일은 유지한다. 재개 전에 회수한 결과는 별도 경로에 보관하고 재개 후에는 전체 파일을 다시 대조해야 한다. 연속 실험은 같은 서버에서 37분간 이어져야 하므로 부분 재개가 없다.

### 로컬 정답 판정과 후보 생성

아래는 측정 결과가 회수된 뒤 로컬에서만 실행한다. `L4_RESULTS`는 해당 패키지의 `out/L4` 디렉터리다. `IMAGE`는 실제 공개가 승인되고 등록이 완료된 이미지 주소가 있을 때만 사용한다. `RUNTIME`은 그 이미지의 실제 빌드 단계에 따라 `torch`, `ort-cuda`, `ort-runtime` 중 하나로 설정한다. 주소에 붙은 이름으로는 실행 단계를 알 수 없다.

```sh
.venv/bin/python -B local/l4_session.py collect local/results/l4-fixed/pilot --results "$L4_RESULTS" --export local/results/l4-report &&
  .venv/bin/python -B local/candidate.py --image "$IMAGE" --runtime "$RUNTIME" --result local/results/l4-report/winner.json
```

모든 예정 기록과 실행 환경을 확인하고 원본 좌표는 집계에서 제거한다. 누락된 기록, 잘못된 발송, 실험 오류가 있으면 보고서만 남긴다. 비교 순위에는 1,000장 좌표 통과율 95% 이상, 디코딩 포함 배치 시간 초과 0건, HTTP 6개 구간의 합산 정확도 95% 이상인 설정을 넣는다. 한 대 이탈 부하는 별도 지표로 표시하고 나머지 5개 구간 성공률 평균과 정답 응답 지연으로 정렬한다.

`complete`는 실험 기록이 모두 갖춰졌음을 뜻한다. `report.json`의 `ranking[].blocked_by`는 무실패 목표에 미달한 구간을 표시한다. 해당 설정이 사용하는 배치 크기의 사전 검사, 1,000장 검증, 한 대 이탈을 포함한 HTTP 전 구간, 같은 설정으로 실행한 연속 부하 전환 검사에서 오답과 실패가 모두 0건이어야 `winner.json`을 만든다. 통과한 설정이 없으면 집계 명령은 종료 코드 2를 반환하며 다음 명령을 실행하지 않는다. 이는 로컬 후보 선택 기준이다. 공식 점수와 5분 지속 부하 성능은 따로 검증해야 한다. 후보는 `local/results/custom-reserve/`에만 쓰고 `exam/`에는 반영하지 않는다.

### ONNX 서버의 로컬 검증

[이미지 생성 도구](ort_context.py)는 소스 9개, 모델과 설정 5개, Dockerfile만 임시 폴더에 복사한다. 연습 사진과 정답은 포함하지 않는다. `make ort-image`는 외부 공개 패키지를 받아 로컬 amd64 이미지를 만든다. `make ort-image-local`은 이미 빌드해 둔 `motiphysio-ort-runtime:local`을 사용해 네트워크 없이 서비스 계층만 만든다. 둘 다 업로드하지 않는다. `.venv/bin/python local/check_service.py --ort`는 별도 소스 마운트 없이 컨테이너 내부에서 HTTP 응답을 받아 로컬 정답과 대조한다.

설정에 `backend`가 있으면 ONNX 전용 이미지를 사용한다. `ORT_BACKEND`는 GPU에서 `cuda`, `trt-fp16` 또는 각 이름에 `-fixed`를 붙인 고정 출력 경로이며 `cpu`는 로컬 검사용이다. 가변 검출 출력은 매번 다시 할당한다. 고정 검출 출력과 두 모델의 입력 및 관절 출력은 배치별로 공간을 재사용한다. 수용 한도를 넘는 검출 결과는 같은 실행의 전체 출력으로 복원한다. 입력과 출력 값은 요청마다 다시 계산한다. 실제 엔진 가속은 같은 장비에서 비교해야 한다.

[해상도 실험](onnx_scale.py)은 로컬 메모리에서만 검출 입력을 바꾼다. 첫 24장을 비교한 뒤 다음 40장으로 여백 설정을 재검사했다.

```sh
local/results/onnx-env/bin/python -B local/onnx_scale.py --side 320 384 640 --limit 24
local/results/onnx-env/bin/python -B local/onnx_scale.py --side 640 --margin 0 64 128 --limit 24
local/results/onnx-env/bin/python -B local/onnx_scale.py --side 640 --margin 64 128 --offset 24 --limit 40
local/results/onnx-env/bin/python -B local/onnx_scale.py --side 640 --offset 24 --limit 40
```

### 실제 서비스 컨테이너의 시작과 처리 검사

[실행 조건 검사](deployment_contract.py)는 템플릿의 네트워크, 태스크, 보안 그룹, 대상 그룹, 환경 변수와 비용 가정을 함께 대조한다. 리눅스 사용자와 그룹은 모두 10001로 고정한다. Docker에서 이름 없는 UID만 지정했을 때 기본 그룹이 0인 환경을 확인했다.

아래 명령은 연습 자료와 모델 파일이 있는 로컬에서 검사 묶음을 만들고 다시 확인한다. 패키지에는 모델, 서버, 별도 발송기와 연습 JPEG 1,000장만 담고 채점 정답과 클라우드 인증 정보는 넣지 않는다. 이미지를 게시하거나 클라우드 자원을 만들지 않는다.

```sh
pilot=local/results/live/pilot
.venv/bin/python -B local/live_bundle.py "$pilot" --profile surge-fast --policy trim
.venv/bin/python -I -B "$pilot/verify_bundle.py"
.venv/bin/python -B local/live_bundle.py "$pilot"
```

[호스트 검사](live_trial.py)는 새 일회용 L4 호스트의 로컬 이미지 ID를 고정하고 일반 사용자 권한으로 서버를 실행한다. 서버에는 CPU 3개, 메모리 12GiB, 읽기 전용 루트 파일 시스템과 전용 임시 공간을 준다. 서버는 외부 네트워크에 연결하지 않는다. 별도 발송기는 서버와 루프백을 공유하고 서버에 연습 사진 폴더를 연결하지 않는다. 호스트에 GPU 드라이버와 Docker, 실행 이미지가 있어야 한다.

컨테이너 실행 직전부터 첫 정상 응답까지 시간을 잰다. 이후 160초 동안 11,460건을 보내고 상태 확인, 요청 ID, 좌표 오차, HTTP 상태, 용량을 분석한다. VM 생성, 이미지 다운로드, ALB 지연은 포함하지 않는다. [로컬 검증](live_validation.py)은 원본이 회수된 뒤 `.venv/bin/python -B local/live_validation.py "$pilot" 경로/원본`으로 실행한다. 판정이 깨끗하지 않으면 보고서를 출력하고 종료 코드 1을 반환한다. 제출 기능은 없다.

### 배포 이미지별 독립 검사

`make ort-cuda-image-local`은 기존 CUDA 런타임 위에서 TensorRT 패키지를 제외한 로컬 이미지를 만든다. ONNX 이미지 안의 CPU 경로로 HTTP를 한 번 보낸다. `--separate`는 검출과 관절 추론을 두 단계로 나눈 경로다. x86 모사 실행은 10초에 가까울 수 있어 다른 벤치마크와 분리한다.

[기동 검토](startup_review.py)는 ONNX용 템플릿에 선택한 실행 단계가 맞는지 확인한다. TensorRT를 쓰는 정책에는 `ort-runtime`이 필요하다. `ort-cuda`는 CUDA 전용이다. 정적 검사 통과와 GPU 기동 성공을 구분한다. ECS의 유예 300초와 컨테이너 시작 기간은 겹치며 상태 검사에 15초를 남기면 모델 준비 목표는 285초 이내다.

```sh
make ort-image-local ort-cuda-image-local
.venv/bin/python -B local/check_service.py --ort
.venv/bin/python -B local/check_service.py --ort --separate
.venv/bin/python -B local/check_service.py --cuda-image --separate
```

## 맥 GPU에서 전체 사진과 실제 HTTP 확인

[네이티브 모델](#arm-맥에서-직접-검사하기)과 ONNX 내보내기 기록이 필요하다. 아래 명령은 각각 독립 실행한다. `PYTORCH_ENABLE_MPS_FALLBACK`은 설정하지 않는다. 연습 정답과 순서는 클라이언트 평가용이다. 서버는 요청마다 JPEG를 디코딩하고 두 모델을 다시 계산한다.

```sh
PY=local/results/onnx-env/bin/python
"$PY" -B local/metal_bench.py --batch 1 --seed 541 --limit 1000
"$PY" -B local/metal_bench.py --batch 1 --seed 541 --limit 1000 --pose-fp16 head
"$PY" -B local/metal_risk.py --batch 1 --seed 541 --limit 1000 --rule mid
"$PY" -B local/metal_heads.py --batch 4 --seed 541 --limit 1000
"$PY" -B local/metal_heads.py --batch 4 --seed 541 --limit 1000 --ranked
"$PY" -B local/metal_warp.py --batch 4 --seed 541 --limit 1000 --audit
"$PY" -B local/metal_confidence.py --batch 4 --seed 541 --limit 1000 --cross
"$PY" -B local/metal_confidence.py --batch 4 --seed 8417 --limit 1000 --variants --cross
"$PY" -B local/compute_floor.py
"$PY" -B local/pressure.py four split eight adaptive --metal --seed 541 --out local/results/comparison-1
"$PY" -B local/pressure.py four wait wait8 short split8 wide pair --metal --seed 541 --out local/results/comparison-2
"$PY" -B local/metal_confidence.py --batch 4 --limit 1000 --cross
"$PY" -B local/metal_confidence.py --batch 4 --limit 1000 --variants --seed 8417 --cross
"$PY" -B local/metal_crossover.py --compare compact --batch 4 --limit 1000 --rps 10
"$PY" -B local/metal_bench.py --batch 4 --seed 541 --limit 1000 --compact --http-only --rps 10 --seconds 100
.venv/bin/python -B local/check_rate.py
"$PY" -B local/check_rate.py --metal
```

- [정밀도 검사](metal_risk.py)는 검출 임계치, 최고점 간격, 관절 위치의 불확실성을 보고 일부만 FP32로 재추론한다. `--pose-only`는 FP32 검출 상자를 그대로 쓰고 관절만 다시 추론한다. 별도 모델 경로여서 실제 서버 기본값에는 영향을 주지 않는다.
- [축약 신뢰도 검사](metal_confidence.py)는 검출 상위 두 점수와 관절 신뢰도 133개만 사용한다. `--variants`는 연습 도구로 새 변형을 만들며 비교 기준은 맥 FP32 단건 추론이다. 변형 사진에는 공식 정답이 없다. `--rule`을 지정해야 선택된 사진만 다시 추론하는 경로의 시간을 잰다.
- [교차 측정](metal_crossover.py)은 동일한 시드로 A와 B를 실행하고 다음 시드로 B와 A를 다시 실행한다. 양쪽 반복 모두 전건 정답일 때만 더 빠른 설정을 표시한다. 기본 비교는 CPU 전송 전후의 출력 축약 차이다. `--compare precision --pose-fp16 head`는 마지막 관절 합성곱 세 개만 FP16으로 바꾼다.
- [후처리 대조](metal_heads.py)는 같은 맥 GPU의 검출 출력에서 전체 후처리, 서버의 직접 선택, CPU ONNX의 가변 출력·고정 길이 후보·최고점 요약 상자를 비교한다. 관절 축약 전후의 최댓값 위치도 확인한다. 비교용 연산까지 포함하므로 사용자 응답 지연과 구분한다.
- [부하 전환](check_rate.py)은 한 서버에 서로 다른 부하를 연속해서 보낸다. 기본값은 L4 시간 재현으로 HTTP 상태와 형식만 확인한다. `--metal`은 사진마다 추론 및 정답 확인을 수행한다. `--reverse`는 두 정책의 측정 순서를 바꾼다.
- [적응형 배처](../inference/server.py)는 직전 1초간 접수한 양과 거절 여부를 반영한다. 저부하는 FP32 최대 2장, 중간은 FP16 최대 4장, 고부하는 FP16 최대 8장이다. 포화 시에만 최대 35ms 기다리며 별도의 추가 대기 배치가 없다. 진입·복귀 조건을 달리해 경계에서 반복 전환을 줄인다.

### 37분 동안 실제로 요청 보내기

[지속 부하 검사](sustained_http.py)는 기본 실행으로 계획만 출력한다. `--metal`을 지정하면 루프백 서버 하나를 계속 유지하면서 송신한다. 8대에 도착 순서대로 한 건씩 배정한다고 가정한다. 0번은 준비 25건, 평가 대상 294,938건, 한가 75건을 받는다. 실제 ALB 분배나 인스턴스 강제 종료는 재현하지 않는다.

```sh
.venv/bin/python -B local/sustained_http.py --worker-index 0
"$PY" -B local/sustained_http.py --metal --compact --quick --worker-index 0 --batch 4 --queue 1 --out local/results/quick.json
"$PY" -B local/sustained_http.py --metal --compact --worker-index 0 --batch 4 --queue 1 --out local/results/worker0.json
.venv/bin/python -B local/sustained_review.py local/results/worker0.json
```

출력은 새 파일만 허용한다. 매 10초마다 현재 집계로 바꿔 쓰고 끝나면 `state`가 `finished`가 된다. 발송 지연 1초 초과와 미발송은 일정 무효로 표시한다. 503과 시간 초과는 요청 실패에 포함한다. 종료 코드 0은 전건 정답, 1은 실패 또는 오답, 2는 잘못된 인수 또는 무효 일정이다. `--quick`은 각 구간을 1초로 줄인 별도 시험이다.

`--policy split`은 최대 한 배치를 추가로 기다리게 하면서 검출과 관절을 분리 처리한다. `--policy overload --queue 0`은 포화 시 35ms 대기 설정이다. `--policy adaptive8 --batch 8 --queue 0`은 저부하 FP32와 고부하 혼합 정밀도를 오간다. `--compact --guard weak`를 더하면 관절 신뢰도에 따라 일부를 다시 계산한다. [대조기](sustained_review.py)는 10초 창, 구간 및 전체 건수가 일치하는지 확인한 뒤 다섯 구간의 성공률을 동등하게 평균한다. 실제 장애 주입과 점수를 대신하지 않는다.

적응형 배치에 `--adaptive-fp32`를 지정하면 모든 배치에서 같은 FP32 모델을 사용한다. 배치 전환으로 인한 변화와 정밀도 변경으로 인한 변화를 나누어 볼 수 있다. [신뢰도 측정](metal_confidence.py)에서 `--pose-only --rule weak`는 동일한 FP32 검출기를 공유한 경우에만 현재 요청의 검출 상자로 관절 모델만 다시 실행한다.

### 같은 모델에서 배치 정책 비교

[64초 비교](pressure.py)에서 한 경로의 초당 요청 수는 2 → 21 → 24 → 209 → 750 → 2다. 각 정책마다 별도 서버를 띄우고 한 번 시작한 서버는 마지막 저부하까지 유지한다. 첫 번째와 두 번째 반복의 실행 순서를 반대로 하고 각 반복 안의 사진 순서를 동일하게 한다. 두 번째 반복에는 다른 시드를 쓴다. `adaptive`는 혼합 정밀도를 사용하지 않는다.

```sh
.venv/bin/python -B local/pressure.py four split eight adaptive
"$PY" -B local/pressure.py four split eight adaptive --metal --out local/results/pressure
```

원본에는 2초 단위 집계와 실패 내역을 남긴다. `summary.json`에 구간 전체 처리량, 처음과 끝 2초를 뺀 처리량, 복귀 직후와 그 이후의 실패를 나눠 기록한다. 도중에 잘린 파일과 발송 미달은 비교에서 거부한다. 과부하의 정답 처리량이 높아도 전체 성공으로 표시하지 않는다.

## 가상 시간으로 37분 재현

```sh
python3 local/simulate.py
python3 local/simulate.py --workers 8 --gpu-rps 30 --queue 1 --fault-stage 3
python3 local/simulate.py --workers 8 --gpu-rps 30 --queue 1 --fault-stage 5
python3 local/simulate.py --min-workers 2 --gpu-rps 30 --boot-seconds 300
```

- 워밍업 120초, 채점 1,740초, 한가 360초를 연속 실행한다. 채점 대상은 2,359,500건이다. 워밍업과 한가 구간의 요청은 성공률에서 제외한다.
- 각 워커가 처리하는 데 걸리는 시간은 `1 / gpu_rps`초로 고정한다. `--queue 1`이면 워커마다 처리 중인 한 건 외에 한 건만 기다릴 수 있다. 진행 중인 요청이 가장 적은 워커를 고르고 동률이면 순환한다. 빈자리가 없으면 503으로 기록한다.
- 지정 단계 시작 후 `--fault-at`초에 0번 워커를 중단한다. 기본값은 단계 시작 시점이다. 진행 중이거나 대기 중이던 요청과 중단된 워커로 잘못 전달된 요청은 502로 처리한다. 기본 설정은 장애 발생 10초 뒤 라우팅에서 제외하고 60초 뒤 교체한다. 이 시간은 가정이며 ALB나 ECS의 실측치가 아니다.
- 응답이 10초를 넘으면 타임아웃으로 기록한다. `--accuracy`는 제시간에 도착한 200 응답 중 정답 비율 가정이다. 기본값 1.0은 낙관적 상한이다. 정확도가 95% 미만이거나 정답이 없으면 총점을 표시하지 않는다.
- 성능은 장애 단계를 제외한 구간별 성공률의 산술평균과 해당 요청의 지연시간 분포를 사용한다. 정답 여부와 지연시간이 독립이라고 가정한다. 안정성은 장애 단계 전체 성공률과 장애 후 10초 단위로 성공률이 99% 미만이었던 마지막 구간의 종료 시각을 사용한다. `recovery_censored=true`는 그 단계가 끝날 때까지 복구를 확인하지 못했다는 뜻이다.
- 기본값은 고정 대수의 g6.xlarge와 내부 ALB다. `--min-workers 2`를 지정하면 추가 호스트는 요청 시점부터 과금하고 `--boot-seconds`가 지나면 서비스에 투입한다. 매분 직전 60초의 요청 건수로 확장 여부를 결정하고 축소 시 과금 중단은 즉시 반영한다고 가정한다. 정답 천 건당 비용은 채점 29분만, 한가 비용은 마지막 3분의 분당 평균만 반영한다. 62분 비용은 제출 가능 여부를 판단하는 값이다.
- 정확도 배점 설명이 두 가지라, 계산은 5점 배점을 따른다. 모의 총점은 각 항목을 0점에서 배점까지로 제한해 소수 둘째 자리로 반올림한 뒤 더한다. 정적 검사 15점을 가정한다. 상한 관련 문구를 고려해 로그식을 제한 없이 적용할 때 필요한 지연시간 기하평균도 `optimistic_limits`에 따로 표시한다. 추론·전처리 편차, 실제 네트워크, 경보 지연과 배치 처리 효과는 계산하지 않는다. 점수는 동일 조건의 설계 비교용이다.

## 공식 연습 자료 설치

Python 3.13 환경에서 검증했다. 연습 사진 묶음과 나머지 압축 파일은 따로 내려받고, 압축 파일은 `docs/assets/`에 둔다. `docs/`, 연습 사진 묶음, 아래 경로에 압축을 푼 파일은 Git에서 제외한다.

| 파일 | 압축 해제 위치 |
|---|---|
| practice_loadtool_v1.zip | local/practice_loadtool_v1/loadtool.py |
| policy_kit.zip | local/policy_kit/template_check.py |
| coco_practice_v1_images.zip | local/data/coco_practice_v1/images/ |
| practice_answers_v1.zip | local/data/practice_answers_v1.jsonl |
| reference_v1.zip | local/data/reference_v1/ |

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r local/requirements.txt
.venv/bin/python local/verify_data.py
.venv/bin/python local/policy_kit/template_check.py exam/template.yaml exam/images.json
```

## HTTP 모의 부하

공식 부하 도구의 내장 단계는 실제 부하 단계와 달라 `run_load`에 초당 요청 수를 직접 전달한다. 실제 JPEG에 무작위 주석을 넣어 전송하고 10초 이내의 200 응답, 요청 ID, 관절 133개의 차원을 검사한다. 모의 서버는 가상 처리 시간만큼 기다렸다가 좌표 칸을 0으로 채우므로 모든 실험에 `accuracy=null`을 기록한다. 연습 정답을 읽거나 모델을 실행하지 않는다.

```sh
.venv/bin/python local/bench.py --duration 30 --out local/results/reference.jsonl
.venv/bin/python local/bench.py --duration 30 --fault-at 6 --exclude-after 10 --replace-after 18 --out local/results/reference-fault.jsonl
.venv/bin/python local/bench.py --gpu-rps 30 --rps 166.66666666666666 --duration 30 --fault-at 6 --exclude-after 10 --replace-after 18 --out local/results/target-fault.jsonl
for q in 0 1; do
  .venv/bin/python local/bench.py --gpu-rps 30 --rps 260 --duration 12 --queue "$q" --out "local/results/overload-q$q.jsonl"
done
```

결과 파일 첫 줄은 요약이고 이후에는 요청별 결과가 있다. `schedule_ok`는 모든 계획 건수를 전송하고 요청별 발송 지연이 1초 이내인지 확인한다. 장애 구간은 발송 시각으로 나누므로 장애 직전에 발송한 요청이 진행 중 유실되면 장애 이전 구간에 기록된다.

## 실제 추론 서버의 정확도 검사

모델이 실행 중인 장비에서 아래 명령을 쓴다. 해당 장비의 8080 포트에 추론 서비스가 준비돼 있어야 한다. 공식 도구 v1에서 프로세스 하나로 1,000건을 전송하면 1,000장 각각을 한 번씩 순회한다. `verify_data.py`를 먼저 실행해 정답에 대응하는 사진이 빠지지 않았는지 확인한다.

```sh
mkdir -p local/results
.venv/bin/python local/practice_loadtool_v1/loadtool.py \
  --url http://127.0.0.1:8080 --procs 1 --rps 1 --duration 1000 \
  --images local/data/coco_practice_v1/images --answers local/data/practice_answers_v1.jsonl \
  --out local/results/real.jsonl
```

정확도 분모는 정답과 오답의 합이다. 오답에는 허용 오차 초과, 형식 오류, 요청 ID 불일치가 들어간다. 연결 실패, 시간 초과, 200 이외 응답은 성공률을 낮춘다. 모의시험 결과로 이 검사를 대체할 수 없다.

## 로컬 컨테이너와 확장 후보

가상 환경과 공식 자료를 준비한 뒤 루트에서 실행한다. `make check`는 테스트, 데이터 검증, 기존 템플릿과 후보의 정책 검사를 수행한다. `make compare`는 대당 30 RPS 가정 아래 고정 대수와 기동 시간 300초·600초를 비교한다.

```sh
make check
make compare
make image
make cpu LIMIT=4 BATCH="1 4"
```

`make image`는 공개 패키지와 모델 가중치를 다운로드해 로컬 linux/amd64 이미지를 만든다. 레지스트리 업로드는 하지 않는다. `make cpu`는 네트워크를 차단한 컨테이너에서 연습 사진을 직접 디코딩해 추론한 뒤 공식 정답과 비교한다. 직접 실행한 배치 결과와 별도로 공식 클라이언트에서 첫 사진 한 장을 로컬 HTTP 서버에 보내 10초 제한과 정답을 검사한다. HTTP 요청 한 건은 처리량 측정에 사용할 수 없다. CPU 검사는 기본 4스레드이며 `CPU_THREADS=1` 등으로 변경할 수 있다. GPU 장비에서의 속도와 장애 복구는 이 검사로 확인할 수 없다. 사진과 정답은 검사 시에만 읽기 전용으로 연결한다.

`local/candidate.py`는 `exam/template.yaml`을 읽어 `local/results/elastic/`에 2~8대 자동 확장 후보를 생성한다. 검증된 공개 주소가 이미 있는 경우에만 `--image`를 지정해 `local/results/custom/`에 별도 후보를 생성할 수 있다. 이 도구는 레지스트리와 AWS에 접속하지 않는다. 공개 여부와 이미지 크기는 정적 검사에서 확인하지 못한다.

`inference/server.py`는 기동 시 두 모델의 워밍업이 끝난 후 8080 포트를 연다. 환경 변수는 `DEVICE=cuda:0`, `PRECISION=fp32`, `BATCH_SIZE=4`, `WAIT_MS=2`가 기본값이다. `PRECISION=fp16` 선택 시 검출 특징 추출과 포즈 추정에 자동 혼합 정밀도를 사용한다. 더 낮은 정밀도나 큰 배치는 정확도와 메모리를 검증한 후 적용한다.

## 반복 비교와 종료 기준

```sh
make optimize
.venv/bin/python local/simulate.py --gpu-rps 30 --min-workers 2 --reserve --fault-stage 3
make image
make cpu-loop
make cpu-loop SEED=71 PROFILES="both base"
.venv/bin/python local/compare_cpu.py
```

`make optimize`는 먼저 로컬 검사를 수행한 후 `local/results/loop-*.json`에 후보별 점수와 검증 결과를 기록한다. 외부 계정, 제출 기능, 클라우드 API는 사용하지 않는다. 워커 하한은 2~8대, 상한은 8대다. 하한에서 시작하는 7개 후보에 8대로 시작하고 수요 급감 또는 장기 저부하 때 2대로 축소하는 후보를 더한다. 제출 템플릿의 구성은 이 비교에 없다. `score_frontier.py --initial 3`도 시작 대수만 3으로 바꾸고 확대는 지난 측정의 기준(분당 250건)으로 계산하므로 제출 템플릿과 다르다. 지금 템플릿의 확대와 축소는 `test_fused_service.py`가 실제 신호 코드와 경보 계산으로 37분을 재생해 확인한다. 기준 이미지의 대기열은 한 자리로 가정한다. `--custom` 탐색은 배치 1에서 추가 대기 한 자리와 0자리를 비교한다. 30건/초는 이 도구에 주는 시나리오 입력이다.

대당 처리량 가정과 동일한 채점식을 유지하고 최저 점수가 100점에 도달했는지 확인한다. 전체 조합을 평가한 뒤 더 비교할 후보가 없으면 `search_exhausted`로 종료한다. 10초 구간 복구 관측이 잘린 시나리오는 `censored`로 표시한다. `simulate(..., fast=False)`로 요청을 모두 한 건씩 처리해 묶음 계산 결과를 검산할 수 있다.

복구 관측이 잘리면 `recovery_points_range`는 0점과 단계 종료 시각을 기준으로 계산한 점수를 함께 담는다. `estimated_total`은 단계 종료 시각까지 계산한 값이다. 후보 선택에는 미확인 복구 점수를 제외한 `conservative_total`을 쓴다. `verified_worst`는 실제로 채택한 구성의 탐색과 검증을 통틀어 가장 낮은 값이다.

`local/candidate.py --reserve`는 선택안을 재생성한다. 기본 호출은 비교용으로 하한에서 시작하는 구성을 생성한다. `--image`가 있으면 `--profile`과 `--queue`를 각각 `MODEL_PROFILE`과 `MAX_PENDING_BATCHES`로 전달한다. 추가 대기 배치가 0이면 디코딩 중인 요청까지 포함해 한 배치까지만 허용한다. 기준 이미지에 이 환경 변수를 전달하지 않는다.

`make cpu-loop`는 네트워크를 차단한 로컬 Docker에서만 실행한다. 모델을 변경했다면 먼저 로컬 이미지를 다시 빌드한다. `base`는 기본, `fold`는 평가 모드의 연속된 Conv2d와 BatchNorm2d 결합, `layout`은 채널 후순위 메모리 배치, `both`는 둘 다 적용한다. 동일 표본을 사용한 실행 기록은 `local/results/trial-시드-설정.log`에 저장한다. HTTP 검사 한 건의 전송 속도는 의미가 없으므로 비교에 사용하지 않는다.

## 모델과 요청 대기 시간 비교

`fused`는 `both`에 MMEngine이 SyncBatchNorm에서 변환한 정규화층을 추가로 결합한다. `filtered`는 여기에 RTMDet의 일반 NMS 전에 낮은 점수의 후보를 제외하는 설정을 더한다. 검출기의 점수 비교가 초과 조건이라 공식 선택 경계 0.3 바로 아래의 FP32 값을 사용한다. 클래스, 상위 후보 수, 좌표 변환, 사람이 없을 때 사진 전체를 쓰는 규칙은 유지한다. 동점 처리와 반올림의 영향은 전체 사진으로 추가 확인해야 한다.

```sh
make cpu-check
make cpu-head SEED=113 LIMIT=6
for mode in both fused filtered; do
  make cpu-timings PROFILE="$mode" SEED=93 LIMIT=6 BATCH=1
done
for mode in fused both filtered; do
  make cpu-timings PROFILE="$mode" SEED=173 LIMIT=6 BATCH=1
done
make cpu-timings CPU_THREADS=8 PROFILE=filtered SEED=93 LIMIT=6 BATCH="1 4"
make cpu-validate CPU_THREADS=8 PROFILE=filtered SEED=233 LIMIT=12 BATCH=4
make cpu-validate CPU_THREADS=8 PROFILE=filtered SEED=233 LIMIT=4 BATCH=2 HTTP_BURST=2
.venv/bin/python local/bench_wait.py
```

검사에는 로컬 이미지가 필요하다. `cpu-check`, `cpu-head`, `cpu-timings`는 작업 중인 추론 코드를 읽기 전용으로 연결한다. `cpu-validate`는 빌드된 이미지 안의 코드로 사진을 처리하고 별도로 처음 `HTTP_BURST`장에 대해 동시 HTTP 요청도 확인한다. 기본값은 한 장이다. 단계별 계측에는 `--timings`를 쓴다. CUDA에서는 단계마다 동기화하므로 처리량 측정에서는 이 옵션을 뺀다.

- `seconds`는 읽기, 디코딩, 추론, 정답 확인을 포함한다. `ms_per_image`는 단계별 장당 평균이다.
- `accuracy`는 직접 추론한 좌표의 통과 비율이다. `images_over_model_deadline`은 추론 시간만으로 이미 10초를 초과한 배치에 포함된 사진 수다. 실제 HTTP 응답 성공 여부는 `http_smoke`에서 확인한다.
- 직접 추론의 정확도가 95% 미만이면 종료 코드 1, HTTP 검사 중 한 건이라도 실패하면 종료 코드 2다. 동시 요청 실험의 HTTP 504도 실패로 집계한다. 성공 지연은 성공 건이 없으면 비워 둔다.
- `full_batch_model`은 지정한 크기를 채운 배치의 추론 지연과 처리량이다. 마지막에 남은 사진도 정확도와 전체 시간에 포함한다. 예를 들어 사진 6장과 배치 4에서는 완전한 배치 1개와 나머지 2장을 처리한다. 소수의 배치만으로 백분위 지연을 일반화할 수 없다.
- `max_mean_px`와 `max_mean_mm`는 사진별 관절 133개 평균 오차 중 최댓값이다. `peak_allocated_mib`는 CUDA에서만 기록하는 PyTorch 할당 메모리 최댓값이다.
- `bench_wait.py`는 실제 HTTP 서버와 공식 클라이언트를 루프백으로 연결한다. 추론 시간은 배치당 7ms에 사진당 1ms를 더해 가정한다. JPEG 디코딩과 좌표 예측은 생략하므로 정확도는 비워 둔다. 고정 대기와 단독 요청 즉시 실행을 양방향 순서로 비교한다. 맞춤 서버는 기본적으로 단독 요청의 대기를 생략하며 `ADAPTIVE_WAIT=0`으로 원래 정책을 사용할 수 있다.

## ARM 맥에서 직접 검사하기

로컬 Docker 이미지와 연습 자료를 준비한 뒤 루트에서 실행한다. 첫 환경 구성은 공개 Python 패키지를 받을 수 있다. 변환은 네트워크가 차단된 컨테이너 안에서 기존 모델 두 개만 읽고, 호스트는 CPU로만 실행한다. 맥용 Python 환경, 변환된 모델과 로그는 Git에서 제외한 `local/results/`에 둔다.

```sh
make native-env
make native-export
make native-check
make native-validate SEED=233 LIMIT=4 BATCH=2 HTTP_BURST=2
make native-validate SEED=541 LIMIT=1000 BATCH=1 HTTP_BURST=2
make native-load SEED=233 BATCH="1 2 4" RATES="1 2" LOAD_SECONDS=4 >local/results/native-load.json
make native-case NATIVE_MODE=packed CASE=000000002703.jpg
make native-case NATIVE_MODE=plain CASE=000000002703.jpg
make cpu-case CPU_THREADS=8 PROFILE=base CASE=000000002703.jpg
make cpu-case CPU_THREADS=8 PROFILE=filtered CASE=000000002703.jpg
make cpu-case CPU_THREADS=8 PROFILE=postprocess CASE=000000002703.jpg
make cpu-validate PROFILE=postprocess CPU_THREADS=8 SEED=233 LIMIT=4 BATCH=1 HTTP_BURST=1
```

- `native-export`는 로컬 이미지의 `filtered` FP32 모델에서 텐서 연산만 TorchScript로 변환한다. 가중치 또는 모델 연산 코드가 변경되면 이미지와 변환 파일을 다시 만든다. 사진별 결과는 저장하지 않는다.
- `native-check`는 가중치 없이 패딩, 점수 경계, 클래스별 중복 제거, 소수점 박스의 아핀 변환, 색상 순서와 카메라 좌표를 검사한다.
- `NATIVE_MODE=packed`는 CPU용 XNNPACK을 사용한다. 비교용 `plain`도 지원한다. 기본값은 8스레드이며 `NATIVE_THREADS`로 바꿀 수 있다.
- `native-validate`는 좌표 비교와 동시 요청 검사를 분리한다. 1,000장의 직접 추론이 모두 정답이어도 실제 HTTP 1,000건을 시간 안에 처리한 것으로 해석할 수 없다.
- `native-case`와 `cpu-case`는 연습 목록에서 지정한 사진 한 장을 각각 맥과 x86 컨테이너에서 새로 추론한다. 원본과 관절 모델 입력 픽셀의 해시, 사람 박스, 2D 오차가 가장 큰 관절의 번호(0부터 시작), 축별 상위 두 후보의 위치와 점수 차이를 대조한다. 두 경로의 라이브러리와 연산 순서가 달라 픽셀이 일치해도 최종 좌표가 달라질 수 있다. 이 도구는 로컬 진단에만 사용한다.
- `native-load`는 공식 클라이언트로 실제 JPEG를 127.0.0.1에만 보낸다. 단일 배치는 각 요청량을 한 번씩 검사한다. 여러 배치는 같은 입력 순서를 유지한 채 한 번씩 실행한 다음 사진 순서와 후보 실행 순서를 바꿔 반복한다. `QUEUE=1`은 한 배치의 추가 대기를 허용한다.
- 발송 누락이나 1초를 넘긴 발송 지연이 있으면 비교를 보류한다. 부하별 정답이 없거나 전체 판정 정확도가 95% 미만인 후보도 제외한다. 구간별 성공률에 같은 가중치를 주고, 두 회차 중 낮은 성공률이 높은 후보를 먼저 고른다. 동점이면 평균 성공률, 구간별 p95 중 최댓값 순서로 비교한다. 선택 결과를 이미지나 템플릿에 자동 적용하지 않는다.
- `correct_rps`는 정답 건수를 발송 시작부터 마지막 응답까지의 시간으로 나눈 값이다. 분모는 지정한 발송 기간보다 짧아지지 않는다. `accuracy`는 판정 가능한 응답만, `success_rate`는 503과 504를 포함한 모든 발송 건을 분모로 쓴다.

추론 서버는 대기열이 가득 차면 취소되거나 기한을 넘긴 항목만 비우고 유효한 순서를 보존한다. 이미 모델이 실행 중인 요청은 HTTP 시간이 초과돼도 모델이 끝나야 그 자리를 다시 쓸 수 있다. 15초 로그에서 `batch_N_ms / batch_N`은 해당 크기의 평균 추론 시간(ms), `queue_us / inference_inputs`는 장당 평균 대기 시간(µs)이다. `cancelled_inflight`는 모델 실행 중 취소된 수, `queue_expired`는 실행 전에 걸러진 수다.

## 장비별 추론과 HTTP 부하 비교

`device-validate`와 `device-load`는 이미 빌드한 로컬 컨테이너를 사용한다. 장비 대여, AWS 호출, 이미지 게시, 과제 제출은 수행하지 않는다. 기본값은 `BENCH_DEVICE=cpu`와 `BENCH_PRECISION=fp32`다. 별도로 사용이 승인된 CUDA 장비에서만 `BENCH_DEVICE=cuda:0`을 지정한다. 그때 선택 가능한 정밀도는 `fp32`, `fp16`이다. 각 장비에서 같은 입력과 정밀도로 `base`, `postprocess`, `filtered`, `compact`를 비교한다. `base`와 `postprocess`는 후처리만 다르고, `postprocess`와 `compact`는 층 결합과 메모리 배치가 다르다.

```sh
make check
make cpu-check
make native-check
make device-validate PROFILE=compact SEED=233 LIMIT=4 BATCH="1 2" >local/results/device-compact.log
.venv/bin/python local/batch_capacity.py local/results/device-compact.log
make device-load PROFILE=compact SEED=233 BATCH="1 2" RATES="1 2" LOAD_SECONDS=4 >local/results/device-load.json
```

`batch_capacity.py`는 배치 크기마다 완전한 배치의 평균 모델 처리량과 p50·p95 지연을 읽는다. 서로 다른 장비, 정밀도, 프로필, 스레드 수, 시드, 표본 수 또는 계측 방식의 기록을 합치지 않는다. 3단계에서 대당 필요한 초당 처리량은 8대면 20.83장, 7대면 23.81장이다. 배치를 매번 채울 수 있고 요청이 고르게 분산된다는 가정이다. 예를 들어 7대에서 배치 2를 쓴다면 평균 84ms 이내에 두 장을 처리해야 한다. 지연시간 분포와 HTTP 응답 성공률도 따로 확인한다.

`bench_model.py`는 각 부하 구간의 `timings_ms`에 측정 횟수, 평균, p50, p95를 남긴다. `request_http_200` 등의 요청별 그룹은 읽기, 디코딩, 큐 대기, 추론 결과 대기, 응답 생성을 구분한다. `batch_2` 등의 배치별 그룹은 모델 호출의 소요 시간을 한 번씩 집계한다. HTTP 200에도 오답이 있을 수 있어 정답 판정은 `counts.ok`를 기준으로 본다. 다른 작업과 속도 측정이 겹치지 않게 순서대로 실행한다.

## 검출 후처리와 CPU 선처리 후보

서비스 이미지를 현재 소스로 빌드한 뒤 아래 명령을 실행한다. `cpu-head`와 `cpu-timings`는 작업 디렉터리의 추론 소스를 읽기 전용으로 연결한다. `device-pipeline`은 이미지에 들어 있는 추론 코드를 사용한다.

```sh
make cpu-head PROFILE=direct CPU_THREADS=4 LIMIT=6 SEED=113
make cpu-timings PROFILE=direct CPU_THREADS=4 LIMIT=2 BATCH=2 SEED=233
make device-pipeline PROFILE=direct BATCH=2 CPU_THREADS=8 RATES=1 LOAD_SECONDS=2 SEED=233
```

`direct`는 `compact`에 직접 사람 박스 선택을 추가한다. 검출기의 분류 점수, 격자 위치, 네 방향 거리를 이용하며 안전하게 결론 낼 수 없을 때만 기존 후처리를 거친다. `direct_fallback`은 기존 경로로 처리한 사진 수다. `device-pipeline`은 동일한 입력에 대해 `DETECTION_PREFETCH`를 껐다 켠 뒤 반대 순서로 한 번 더 측정한다. 이 설정은 이전 모델 추론 중 다음 요청의 검출 입력을 CPU에서 준비하며 기본값은 꺼짐이다.

## ONNX 변환 및 CPU 대조

`make native-export`로 생성한 두 모델을 사용한다. 아래 명령은 별도의 Python 환경에서 ONNX와 ONNX Runtime을 설치하고, 동적 배치 변환 후 동일한 연습 이미지의 TorchScript 및 ONNX 결과를 비교한다. ONNX 파일과 변환 해시 기록은 `local/results/onnx-graphs`에 둔다.

```sh
make onnx-env
make onnx-export
local/results/onnx-env/bin/python -B local/test_onnx_cpu.py -v
make onnx-validate SEED=233 LIMIT=2 BATCH="2 1" ONNX_THREADS=2
local/results/onnx-env/bin/python -B local/onnx_validate.py --seed 233 --limit 4 --batch 1 2 4 --threads 2 --onnx-only
local/results/onnx-env/bin/python -B local/onnx_validate.py --seed 233 --limit 64 --batch 1 --threads 4 --onnx-only
local/results/onnx-env/bin/python -B local/onnx_validate.py --seed 541 --limit 1000 --batch 1 --threads 8 --onnx-only
```

### ONNX Runtime 실행 장치 확인

[측정기](onnx_bench.py)는 현재 기기에서만 실행하며 외부 자원을 생성하지 않는다. 검출기와 관절 모델을 배치 크기별로 워밍업한 뒤, [ONNX Runtime 프로파일](https://onnxruntime.ai/docs/api/python/api_summary.html)로 모델별 실행 공급자를 집계한다. 준비 시간에는 해시 검사, 세션 초기화와 워밍업을 포함한다. 측정 시간에는 사진 읽기, JPEG 디코딩, 추론 및 좌표 대조가 포함된다. `full_batch_model`은 이 중 추론 구간이다.

```sh
local/results/onnx-env/bin/python -B local/onnx_bench.py --backend cpu --seed 233 --limit 2 --batch 1 --threads 4 --http-rps 1 --http-seconds 2
```

GPU에서는 별도 환경에서 CPU판 대신 해당 환경의 CUDA와 cuDNN에 맞는 [ONNX Runtime GPU판](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)을 사용한다. [TensorRT](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)도 호환 버전이 필요하다. 승인받아 이미 준비된 GPU에서 선택한 설정 하나를 실행하는 예시다.

```sh
NVIDIA_TF32_OVERRIDE=0 python -B local/onnx_bench.py --backend cuda --seed 233 --limit 64 --batch 1 2 4 8 16 --threads 2
```

`--http-rps 21 24 30 --http-seconds 10`을 추가하면 같은 모델 세션으로 로컬 HTTP 서버를 띄우고 지정한 최대 배치 크기마다 요청량별로 10초간 발송한다. HTTP 측정 전에는 1부터 가장 큰 배치까지 모두 예열한다. 3단계에서 8대와 7대에 균등 분산한 대당 부하를 올림한 값이 각각 초당 21건과 24건이다. `schedule_ok`가 거짓인 구간은 발송 지연 또는 누락이 있다. 전체 발송 대비 정답 비율은 `success_rate`, 판정된 요청 중 정답 비율은 `accuracy`다.

`--backend trt`와 `--backend trt-fp16`은 TensorRT 뒤에 CUDA를 등록한다. 후자는 FP16 사용을 허용하며 실제 연산 정밀도는 계층에 따라 달라질 수 있다. 두 모델 모두 TensorRT 엔진 실행 기록이 있어야 하며 CUDA 또는 CPU가 합성곱을 실행하면 측정을 중단한다. 일부 보조 연산은 다른 장치에 남을 수 있다. 워밍업에서 집계한 노드 수는 실행 시간 비율을 나타내지 않는다. GPU 메모리 사용량은 측정하지 않는다.

`--batch 1 2 3 4 --trt-opt-batch 3`은 최소 1, 최적 3, 최대 4로 설정한다. `--trt-cache-dir local/results/trt-cache`는 엔진 파일만 재사용한다. TensorRT 파이썬 모듈과 CUDA 지원 PyTorch가 있어야 한다. 신뢰하는 로컬 폴더만 지정한다. 모델 파일, 런타임 버전, GPU 정보와 프로필 옵션에 따라 경로를 분리한다. `engine_cache`에 기록한 실행 전후 파일 수만으로 재사용 성공을 판정할 수 없다.

### 검출기 INT8 비교

ONNX 원본과 변환 기록을 확인한 뒤 별도 디렉터리에 검출기만 양자화한다. 보정 4장과 32장 조건에서 같은 평가 4장을 사용한다. 다른 수의 보정 사진을 사용할 때도 이 평가 사진들은 보정 대상에서 제외한다.

```sh
for n in 4 32
do
  local/results/onnx-env/bin/python local/int8_export.py --seed 878 --calibration "$n"
  local/results/onnx-env/bin/python local/int8_validate.py --seed 878 --calibration "$n" --limit 4
done
```

## 별도 Modal L4 측정

`make modal-env`로 로컬 전용 환경을 만들고 `make modal-plan`으로 전송할 파일, 입력 크기, 자원과 설정을 확인한다. 이 두 명령은 GPU를 시작하지 않는다. 아래 로그인은 SSH 터미널에서도 쓸 수 있다. 브라우저를 자동으로 열지 않으므로 출력된 Modal 링크를 본인 기기에서 열고 개인 워크스페이스를 선택한다. 인증 정보는 저장소 밖에 보관한다.

```sh
export MODAL_CONFIG_PATH="$HOME/.modal-motiphysio.toml"
BROWSER='/usr/bin/false %s' local/results/modal-env/bin/modal token new --expires-in 1h
```

크레딧 사용이 승인된 1회 측정은 같은 셸에서 `local/results/modal-env/bin/python local/modal_pilot.py --run-once`로 시작한다. 매번 실행할 때마다 별도로 과금될 수 있다. [자원 설정](https://modal.com/docs/guide/resources)은 L4 한 대, CPU 2코어, 메모리 8GiB로 제한한다. [함수 제한 시간](https://modal.com/docs/guide/timeouts)은 600초이고 초기화 제한은 120초다. 함수가 555초에 가까워지면 다음 배치를 시작하지 않는다. 원격 빌드와 초기화는 별도이며 시간 제한으로 청구 총액이 고정되지는 않는다. 재시도 횟수는 0으로 설정했다. 시험 사이트, AWS 배포, 공개 레지스트리를 사용하지 않는다.

- 격리한 디렉터리에서 Dockerfile과 실행에 필요한 Python 파일 네 개만 사용한다. 함수 입력은 시드 233으로 고른 연습 JPEG 64장이다. 같은 순서로 5개 모델·정밀도 설정과 배치 1·2·4·8·16을 비교한다. 원격 빌드에서는 공개 패키지와 가중치를 내려받으며, 측정 함수의 외부 네트워크는 차단한다.
- 정답은 로컬 공식 클라이언트로 비교한다. 좌표를 제외한 집계만 `local/results/l4-*.json`에 남긴다. `missing`이 있으면 일부 조합이 완료되지 않은 것이다. `events`의 단계별 시간은 배치 4에서 각 단계마다 동기화한 별도 진단값이다.
- `images_per_second`는 JPEG 디코딩과 추론을 포함한다. `full_batch_model`은 디코딩을 제외한다. HTTP 지연과 큐 대기는 이 측정에 포함하지 않는다. 배치 16은 지연 표본이 네 개뿐이므로 p95와 p99를 일반화할 수 없다. 후보를 추린 뒤 1,000장 좌표와 HTTP 부하를 별도로 확인한다.
- 기준 이미지가 Python 3.10이어서 첫 실행에서 클라이언트 1.7 및 빌더 2026.10의 함수 등록이 실패했다. 이 실행에는 1.6.4와 빌더 2025.06을 사용한다. `--built-image`는 동일한 소스로 빌드한 이미지에만 사용한다. 첫 측정 대상은 `base`, `postprocess`, `filtered`, `compact`의 FP32와 `compact`의 FP16이다. 그 후 추가한 `direct`와 ONNX는 이 비교에 포함되지 않는다.

## L4 측정 파일 재분석

[대만 GCP L4 측정](measurements/l4-gcp-20261222.md)은 기존 다섯 설정에 `direct` FP32와 FP16을 더해 비교했다. [입력 준비와 대조](gcp_pilot.py)는 맥에서, [환경 준비](gcp_setup.sh)와 [배치별 측정](gcp_measure.py)은 별도 VM에서 수행했다. 아래 명령은 집계 파일만 읽고 새 원격 호출이나 GPU 할당은 하지 않는다.

```sh
REPORT=local/measurements/l4-gcp-20261222.json
.venv/bin/python local/l4_report.py "$REPORT"
.venv/bin/python local/simulate_batches.py "$REPORT" --stage 3 --workers 8 7
.venv/bin/python local/simulate_batches.py "$REPORT" --stage 3 --workers 8 7 --latency p95 --burst 2
```

동적 배치 시뮬레이터는 각 단계에 요청을 균등하게 나누고 관측한 배치 사이의 처리 시간을 선형 보간한다. `--queue 0`은 추가 대기 슬롯을 없애며 `--fixed-wait`는 단독 요청도 기다린다. 이 시뮬레이터의 `within_limit`은 시간 내 응답 수다. 실제 정답률, 전송 지연, 장애 후 복구는 별도로 확인한다.

### 과부하에서의 배치 정책

아래 명령은 저장된 L4 집계로 배치 상한, 대기열과 대기 시간을 비교한다. 마지막 명령은 실제 로컬 HTTP 서버 한 개에 단계별 부하를 나눠 보내고, 디코딩과 모델 실행 시간은 표의 평균만큼 기다려 모사한다. 좌표 정확도 검증에는 사용하지 않는다.

```sh
REPORT=local/measurements/l4-gcp-20261222.json
.venv/bin/python local/tune_batches.py "$REPORT" > local/results/tune-default.json
.venv/bin/python local/tune_batches.py "$REPORT" --waits 2 --overload-wait-ms 35 > local/results/tune-overload.json
.venv/bin/python local/tune_batches.py "$REPORT" --waits 2 --overload-wait-ms 35 --slow3 > local/results/tune-overload-slow3.json
.venv/bin/python local/simulate_batches.py "$REPORT" --stage 5 --queue 0 --recent-ms 100 --recent-wait-ms 35 --wait-from rejected
.venv/bin/python local/bench_wait.py --l4-report "$REPORT" --duration 8 > local/results/wait-l4-8s.jsonl
```

`tune_batches.py`는 단계별 성공률 20점, 정확도 5점, 전체 성공 요청의 지연 15점, 장애 구간 성공률 12점과 비용 20점을 비교한다. 한 단계 동안 7대가 가동되고 나머지 단계에는 8대가 가동된다고 가정한다. 요금은 교체 중인 한 대까지 포함해 8대로 고정한다. 총점에 필요한 장애 복구 시간, 보안, 운영과 한가 구간 비용은 제외한다. `--slow3`는 미측정 배치 3의 시간이 배치 4만큼 긴 경우다.

서버에서 `BATCH_SIZE=8 MAX_PENDING_BATCHES=0 ADAPTIVE_WAIT=1 WAIT_MS=2 OVERLOAD_WINDOW_MS=100 OVERLOAD_WAIT_MS=35`로 활성화한다. 기존 서버의 기본값은 그대로다. 추론 중 용량 초과로 거절한 경우, 직전 추론이 끝난 뒤 100ms 안에 준비된 다음 묶음에만 35ms 한도를 적용한다. 대기는 첫 입력이 준비된 시각과 직전 추론 완료 시각 중 늦은 쪽부터 센다. 8장이 모이거나 요청 기한에 도달하면 즉시 종료한다. 활성 요청 상한은 두 정책 모두 8건이다.

### 전처리 검증

아래 명령은 로컬 환경과 기존 `motiphysio-service:local` 이미지를 사용한다. Docker에서는 `--pull never --network none`으로 실행한다. CPU 가상 환경에서 원본 전처리와 일괄 생성 결과가 한 원소라도 다르면 중단한다. 검출과 관절의 실행 시간은 분리해 기록한다.

```sh
local/results/onnx-env/bin/python local/bench_pixels.py --limit 1000 --batch 1 3 4 8 --seed 233
make cpu-pixels CPU_THREADS=2 LIMIT=1000 BATCH="3 8 4 1" SEED=233
make cpu-pose-pixels CPU_THREADS=2 LIMIT=1000 BATCH="3 8 4 1" SEED=233
make cpu-verify-pixels CPU_THREADS=8 LIMIT=3 BATCH=3 SEED=233
make cpu-verify-pixels CPU_THREADS=8 CPU_PASSIVE=1 LIMIT=3 BATCH=3 SEED=233
make device-validate PROFILE=direct BATCH_PIXELS=1 CPU_THREADS=8 CPU_PASSIVE=1 LIMIT=1 BATCH=1 SEED=233
make device-load PROFILE=direct BATCH_PIXELS=1 CPU_THREADS=8 CPU_PASSIVE=1 BATCH=1 RATES=0.1 LOAD_SECONDS=30 SEED=927
local/results/onnx-env/bin/python local/onnx_bench.py --backend cpu --compact --batch 1 --limit 1 --seed 233 --threads 4 --http-rps 1 --http-seconds 1
make cpu-check
```

`cpu-verify-pixels`는 실제 두 모델을 같은 사진에 독립적으로 실행한다. 최종 좌표 완전 일치와 공식 연습 기준을 확인하고 단독 HTTP 요청을 검증한다. CPU에서 직접 추론이 10초를 넘겨도 좌표만 비교할 수 있다. 단독 HTTP 검사는 서버의 9.5초 제한을 적용한다.

이 맥의 x86 Docker에서는 기본 대기 설정을 쓴 첫 번째 `cpu-verify-pixels`의 마지막 HTTP 요청이 504로 종료됐다. `CPU_PASSIVE=1`은 검증용 컨테이너에서 `OMP_WAIT_POLICY=PASSIVE`와 `KMP_BLOCKTIME=0`을 함께 설정한다. 이 옵션은 CPU의 작업 대기 동작만 바꾼다. 모델 정밀도와 제한 시간은 유지된다. 옵션을 추가한 `device-validate`에서는 단독 요청이 8.031초에 200으로 완료됐다. 처음과 동일한 배치 3 검증을 `CPU_PASSIVE=1`로 반복하니 세 사진의 최종 좌표가 모두 일치했고 이어진 HTTP 요청도 8.161초에 200으로 완료됐다.

맞춤 서버는 `MODEL_PROFILE=direct BATCH_PIXELS=1`로 실행한다. `DETECTION_PREFETCH=1`도 사용하면 CPU 워커가 사진별 검출 크기 조정과 패딩을 먼저 처리하고, 최종 배치에 포함된 사진만 모아 정규화한다. `make device-validate`, `make device-load`, `make device-pipeline`에서도 `PROFILE=direct BATCH_PIXELS=1`로 선택할 수 있다.

`make cpu-verify-prefetch CPU_THREADS=8 CPU_PASSIVE=1 LIMIT=3 BATCH=3 SEED=233`은 입력 준비 순서를 뒤집어 검출 텐서·메타데이터·최종 좌표를 대조하고 선행 처리 서버로 HTTP 요청 한 건을 검사한다. `.venv/bin/python local/bench_rejection.py`는 루프백에서 모의 추론 하나로 용량을 채우고 503 응답의 생성 비용과 동시 요청 처리 비용만 비교한다.

### ONNX 출력 축약과 검출 CUDA 그래프

기존 ONNX와 TorchScript 파일이 있는 환경에서 로컬 CPU로 실행한다. 축약 모델은 `local/results/onnx-compact`에 별도로 저장한다. 원본 그래프 또는 설정이 달라지면 해시 검증에서 멈춘다.

```sh
make onnx-compact onnx-check native-check
local/results/onnx-env/bin/python local/onnx_validate.py --compare-compact --seed 233 --batch 3 --limit 64 --threads 8
local/results/onnx-env/bin/python local/onnx_bench.py --backend cpu --compact --seed 927 --batch 1 3 4 --limit 12 --threads 2 --http-rps 1 --http-seconds 1
local/results/onnx-env/bin/python local/onnx_bench.py --backend cpu --compact --seed 927 --batch 3 --limit 12 --threads 8
```

첫 비교는 각 묶음에서 두 모델의 실행 순서를 바꾼다. 마지막 한 장은 별도로 처리한다. 원본과 축약 경로의 최종 좌표가 하나라도 다르면 실패한다. 두 번째 검사는 좌표가 맞아도 추론만으로 10초를 넘기면 실패한다. `--compact`는 ONNX Runtime의 CPU, CUDA, TensorRT 측정에 공통으로 사용할 수 있다. 실행 공급자별 노드 배치를 검증해야 한다. 특히 `NonZero`의 가변 출력과 장치 간 동기화 비용은 실제 장비에서 확인해야 한다.

### PyTorch 가속 후보 비교

맞춤 서버에서 `MODEL_PROFILE=direct`와 CUDA를 쓰는 경우에만 다음 설정을 지원한다. 모두 기본값은 꺼져 있다.

| 서버 환경 변수 | 로컬 Make 옵션 | 적용 범위 |
|---|---|---|
| `DETECTOR_GRAPH_BATCHES=1,2,3,4` | `DETECTOR_GRAPH=1` | 검출 특징 추출과 헤드 연산 |
| `POSE_GRAPH_BATCHES=1,2,3,4` | `POSE_GRAPH=1 BATCH_PIXELS=1` | 관절 특징 추출, 헤드, SimCC 축약. 서버에도 `BATCH_PIXELS=1` 필요 |
| `PRECONVERT_HALF=1` | `PRECONVERT_HALF=1` | FP16 자동 혼합 정밀도에서 동작하는 독립된 합성곱·선형층 가중치. 검출 헤드 제외 |
| 측정 전용 | `COMPILE_FEATURES=1` | 두 모델의 특징 추출 함수만 Inductor로 컴파일. 수동 CUDA 그래프와 동시 사용 불가 |

서버의 그래프 크기는 최대 배치 이내에서 1~16 사이의 서로 다른 정수 6개까지 지정한다. 예열 로그에서 준비된 크기와 실패한 크기를 확인한다. 서버는 지정하지 않은 배치에서 일반 추론을 수행한다. Make는 `BATCH`에 지정한 크기를 캡처한다. `device-validate`는 각 그래프의 캡처와 측정 중 완전한 배치의 재실행 횟수를 검증한다. `device-load`와 `device-pipeline`은 예열을 뺀 크기별 재실행 횟수를 남긴다. 0이면 해당 크기로 그래프가 실행된 근거가 없다.

기존 서비스 이미지에서 `make compile-image`로 별도 실험 이미지를 만들 때만 컴파일러 패키지를 내려받는다. `make compile-check`는 이 이미지에서 인터넷을 차단한 뒤 작은 CPU 텐서로 Inductor 코드 생성과 실행을 검사한다. `make compile-graph-check CPU_THREADS=8 CPU_PASSIVE=1`은 연습 목록 첫 사진에 대해 실제 특징 추출 함수 두 개를 FX 그래프로 변환하고 CPU 인터프리터로 실행한다. 변환 전후 좌표의 일치와 정답 기준을 모두 검사한다. 이 검사는 실제 모델에 대한 Inductor 코드 생성과 GPU 실행을 포함하지 않는다.

컴파일 측정은 입력 크기별로 예열한다. `compiled`는 예열을 포함한 누적 컴파일·호출·실행 횟수다. 그래프가 끊기거나 컴파일된 실행이 누락되면 실험을 중단한다. PyTorch 2.1.2에서는 컴파일러 옵션 변경 시 초기화가 필요할 수 있다는 경고와 모델의 상태 저장·역전파 훅을 무시한다는 경고가 발생했다. 비교 설정마다 별도의 프로세스를 사용하고 평가 모드에서 순전파만 실행한다.

아래는 이미 준비된 로컬 CUDA 장비에서만 실행하는 비교 예시다. 같은 시드에서 각 옵션을 단독으로 비교한 뒤 조합을 검증한다.

```sh
make device-validate BENCH_DEVICE=cuda:0 BENCH_PRECISION=fp16 PROFILE=direct BATCH_PIXELS=1 BATCH="1 2 3 4" LIMIT=72 SEED=233
make device-validate BENCH_DEVICE=cuda:0 BENCH_PRECISION=fp16 PROFILE=direct BATCH_PIXELS=1 BATCH="1 2 3 4" LIMIT=72 SEED=233 DETECTOR_GRAPH=1 POSE_GRAPH=1 PRECONVERT_HALF=1
make device-validate BENCH_DEVICE=cuda:0 BENCH_PRECISION=fp16 PROFILE=direct BATCH_PIXELS=1 BATCH="1 2 3 4" LIMIT=72 SEED=233 COMPILE_FEATURES=1
```
