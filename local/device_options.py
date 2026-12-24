"""정답 대조와 HTTP 측정에서 같은 최적화 설정과 실행 이력을 사용한다."""


def add_options(parser):
    parser.add_argument("--batch-pixels", action="store_true", help="검출과 관절 입력 일괄 변환")
    parser.add_argument("--detector-graph", action="store_true", help="검출 CUDA 그래프 검증")
    parser.add_argument("--pose-graph", action="store_true", help="관절 CUDA 그래프 검증")
    parser.add_argument("--preconvert-half", action="store_true", help="FP16 가중치 사전 변환")
    parser.add_argument("--compile-features", action="store_true", help="특징 추출에 torch.compile 사용")


def validate(parser, args, sizes):
    graphs = args.detector_graph or args.pose_graph
    if args.batch_pixels and (args.native or args.profile != "direct"):
        parser.error("일괄 전처리는 공식 모델의 direct 설정에서만 지원합니다.")
    if graphs or args.preconvert_half or args.compile_features:
        if args.native or args.device != "cuda:0" or args.profile != "direct":
            parser.error("그래프와 가중치 사전 변환, 컴파일 실험은 CUDA direct 전용입니다.")
    if args.pose_graph and not args.batch_pixels:
        parser.error("관절 그래프에는 --batch-pixels가 필요합니다.")
    if args.preconvert_half and args.precision != "fp16":
        parser.error("가중치 사전 변환에는 --precision fp16이 필요합니다.")
    if graphs:
        if args.compile_features:
            parser.error("torch.compile과 수동 CUDA 그래프는 따로 측정하세요.")
        if len(set(sizes)) != len(sizes) or len(sizes) > 6 or max(sizes) > 16:
            parser.error("그래프 배치는 1~16의 서로 다른 정수 최대 6개를 지원합니다.")
        if getattr(args, "limit", max(sizes)) < max(sizes):
            parser.error("그래프 검증에는 각 배치를 채울 수 있는 표본이 필요합니다.")


def options(args, sizes):
    flags = dict(batch_pixels=args.batch_pixels, graph_batches=sizes if args.detector_graph else (),
                 pose_graph_batches=sizes if args.pose_graph else (), preconvert_half=args.preconvert_half,
                 compile_features=args.compile_features)
    return {key: value for key, value in flags.items() if value}


def captured(model, args, sizes):
    graphs = {}
    if args.detector_graph:
        graphs["detector"] = model.det_graph
    if args.pose_graph:
        graphs["pose"] = model.pose_graph
    for name, graph in graphs.items():
        if graph.captured_batches != tuple(sorted(sizes)):
            raise RuntimeError(f"{name} 그래프가 모든 요청 배치에서 캡처되지 않았습니다.")
    return graphs


def counters(graphs):
    return {name: dict(graph.replays) for name, graph in graphs.items()}


def report(model, args, graphs, initial, *, size=None):
    result = {}
    if args.preconvert_half:
        result["half_weights"] = model.half_stats
    if args.compile_features:
        result["compiled"] = model.compiled.stats()
    for name, graph in graphs.items():
        if graph.failed_batches:
            raise RuntimeError(f"{name} 그래프 실행이 중단됐습니다.")
        counts = {n: current - initial[name][n] for n, current in graph.replays.items()}
        if size is None:
            # HTTP 부하가 낮으면 최대 배치를 한 번도 채우지 못할 수 있다.
            result[f"{name}_graph_replays"] = counts
        else:
            if counts[size] != args.limit // size:
                raise RuntimeError(f"일부 완전한 배치에서 {name} 그래프가 실행되지 않았습니다.")
            key = "full_batch_graph_replays" if name == "detector" else "full_batch_pose_graph_replays"
            result[key] = counts[size]
    return result
