"""동결 모델의 합성곱 구간만 반정밀도로 바꿔 전처리·후처리의 영향과 분리한다."""
import re

import torch


LAYOUT = {
    # 모델 해시 확인 후에도 특징 추출기와 예측 헤드의 경계가 같은지 확인한다.
    "det": (164, 182, (320, 320, 3, 3)),
    "pose": (137, 140, (133, 1280, 7, 7)),
}


def cast_input(graph, node, half):
    """원래 계산 그래프의 입력 텐서를 바꾸지 않고 이 연산의 피연산자만 변환한다."""
    with graph.insert_point_guard(node):
        dtype = graph.insertConstant(5 if half else 6)
        false = graph.insertConstant(False)
        none = graph.insertConstant(None)
        op = graph.create("aten::to", [node.inputsAt(0), dtype, false, false, none])
        graph.insertNode(op)
        node.replaceInput(0, op.output())


def half_layers(graph, first, last):
    """합성곱의 일련번호는 1부터 시작한다. 지정 구간 이외의 합성곱과 선형층은 FP32로 둔다."""
    convs = [node for node in graph.nodes() if node.kind() == "aten::_convolution"]
    if not 1 <= first <= last <= len(convs):
        raise ValueError("반정밀도로 바꿀 합성곱의 범위를 확인하세요.")
    constants = {}
    for n in convs[first-1:last]:
        for offset in (1, 2):
            source = n.inputsAt(offset)
            value = source.toIValue()
            if value is None and offset == 2 and source.node().kind() == "prim::Constant":
                continue
            if (source.node().kind() != "prim::Constant" or not isinstance(value, torch.Tensor)
                    or value.dtype != torch.float32 or len(source.uses()) != 1):
                raise ValueError("독립된 FP32 합성곱 상수만 부분 변환할 수 있습니다.")
            lo, hi = torch.aminmax(value)
            if not (-65504 <= lo.item() <= hi.item() <= 65504):
                raise ValueError("FP16 범위를 벗어난 계수입니다.")
            constants[source.node()] = value.half()
    for node, value in constants.items():
        node.t_("value", value)
    index = 0
    for node in list(graph.nodes()):
        if node.kind() == "aten::_convolution":
            index += 1
            if index >= first:
                cast_input(graph, node, index <= last)
        elif node.kind() == "aten::linear" and index >= first:
            cast_input(graph, node, False)
    graph.lint()
    return sum(v.numel() * 2 for v in constants.values())


def bounds(name, scope):
    """닫힌 구간을 사용해 앞·뒤 몇 개 합성곱만 FP32로 남기는 실험을 허용한다."""
    prefix, depth, _ = LAYOUT[name]
    groups = {"features": (1, prefix), "head": (prefix + 1, depth), "all": (1, depth)}
    if scope in groups:
        return groups[scope]
    if isinstance(scope, str) and re.fullmatch(r"[1-9][0-9]{0,2}-[1-9][0-9]{0,2}", scope):
        first, last = map(int, scope.split("-"))
        if 1 <= first <= last <= depth:
            return first, last
    raise ValueError(f"{name}의 합성곱 범위는 features, head, all 또는 1부터 {depth} 사이의 시작-끝이어야 합니다.")


def partition(graph, name, scope):
    prefix, depth, first_head_shape = LAYOUT[name]
    convs = [n for n in graph.nodes() if n.kind() == "aten::_convolution"]
    if len(convs) != depth or tuple(convs[prefix].inputsAt(1).toIValue().shape) != first_head_shape:
        raise ValueError("합성곱 구조가 바뀌어 부분 변환을 중단합니다.")
    return half_layers(graph, *bounds(name, scope))
