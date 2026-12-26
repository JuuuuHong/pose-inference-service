"""검출·관절 ONNX 그래프를 fused_engine이 실행할 단계 목록으로 바꾼다. 가중치와 연산은 원본 그대로다.

합성곱과 그 뒤의 활성 함수·잔차 더하기를 한 단계로 묶고, 이어 붙이기만 할 결과는 이어 붙일 자리에 바로 쓰도록
표시한다. 아는 꼴과 조금이라도 다르면 짐작하지 않고 예외를 낸다.

검출기는 상자 분기(합성곱 9개)를 떼어 따로 돌려준다. 최고점 한 칸의 상자만 쓰므로 전체를 계산할 필요가 없다.
"""
from dataclasses import dataclass, field

import numpy as np
from onnx import numpy_helper


# 검출기의 분류 출력(보폭 8·16·32), 각 레벨에서 상자 분기로 들어가는 특징, 상자 분기의 마지막 합성곱
SCORES = ("cls8", "cls16", "cls32")
DISTANCES = ("reg8", "reg16", "reg32")
# 관절 모델에서 합성곱 부분이 끝나는 두 특징맵(관절마다 한 채널). 뒤쪽은 행렬 곱 위주라 FP32로 따로 계산한다.
MAPS = ("/Relu_output_0", "/Relu_2_output_0")


@dataclass
class Step:
    """kind: input·conv(합성곱+SiLU, 잔차가 있으면 입력이 둘)·head(합성곱만)·relu·attention·pool·twice·shuffle·concat

    into가 있으면 결과를 따로 두지 않고 그 이름의 이어 붙일 버퍼에 바로 쓴다.
    """
    kind: str
    inputs: list
    output: str
    order: int
    weight: np.ndarray = None
    bias: np.ndarray = None
    conf: dict = field(default_factory=dict)
    into: str = None


def _attributes(node):
    kinds = {1: lambda a: a.f, 2: lambda a: a.i, 3: lambda a: a.s.decode(), 7: lambda a: list(a.ints)}
    return {a.name: kinds[a.type](a) for a in node.attribute if a.type in kinds}


class Graph:
    """노드를 출력 이름으로 찾고, 상수와 쓰이는 곳을 미리 정리해 둔다."""

    def __init__(self, graph):
        self.const = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
        self.nodes, self.order, self.users = {}, {}, {}
        for node in graph.node:
            if node.op_type == "Constant":
                value = next(a for a in node.attribute if a.name == "value")
                self.const[node.output[0]] = numpy_helper.to_array(value.t)
                continue
            self.order[node.output[0]] = len(self.order)
            for name in node.output:
                self.nodes[name] = node
            for name in dict.fromkeys(node.input):
                self.users.setdefault(name, []).append(node)
        self.outputs = [o.name for o in graph.output]

    def ancestors(self, names, stop=()):
        """names를 계산하는 데 필요한 노드의 첫 출력 이름. stop에 든 값과 그 앞은 세지 않는다."""
        found, pending = set(), list(names)
        while pending:
            name = pending.pop()
            node = self.nodes.get(name)
            if name in stop or node is None or node.output[0] in found:
                continue
            found.add(node.output[0])
            pending.extend(node.input)
        return found

    def floats(self, name, *shape):
        value = self.const[name]
        if value.dtype != np.float32 or shape and value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"가중치 형식이 다릅니다. {name} {value.dtype} {value.shape}")
        return value


def _convolution(graph, node):
    a = _attributes(node)
    weight = graph.floats(node.input[1])
    pads, group = a["pads"], a.get("group", 1)
    if (len(node.input) != 3 or weight.ndim != 4 or a.get("dilations", [1, 1]) != [1, 1] or pads[:2] != pads[2:]
            or a["kernel_shape"] != list(weight.shape[2:]) or a.get("auto_pad", "NOTSET") != "NOTSET"):
        raise ValueError(f"지원하지 않는 합성곱입니다. {node.output[0]}")
    return dict(weight=weight, bias=graph.floats(node.input[2], len(weight)),
                conf=dict(stride=tuple(a["strides"]), padding=tuple(pads[:2]), groups=group))


def lower(graph, outputs):
    """outputs를 계산하는 단계 목록과, 출력 이름마다 실제 값의 이름을 돌려준다."""
    needed = graph.ancestors(outputs)
    users = {name: [n for n in nodes if n.output[0] in needed] for name, nodes in graph.users.items()}
    uses = lambda name: users.get(name, [])
    single = lambda name: name not in outputs and len(uses(name)) == 1
    steps, gone, alias = [], set(), {}

    def add(kind, inputs, output, **rest):
        steps.append(Step(kind, list(inputs), output, graph.order[output], **rest))

    for name in sorted(needed, key=graph.order.__getitem__):
        node = graph.nodes[name]
        op, a = node.op_type, _attributes(node)
        if name in gone:
            continue
        if op == "Conv":
            made = _convolution(graph, node)
            kinds = sorted(n.op_type for n in uses(name))
            if name in outputs and not kinds:
                add("head", node.input[:1], name, **made)
            elif name not in outputs and kinds == ["Mul", "Sigmoid"]:
                sigmoid, mul = sorted(uses(name), key=lambda n: n.op_type == "Mul")
                if set(mul.input) != {name, sigmoid.output[0]} or not single(sigmoid.output[0]):
                    raise ValueError(f"활성 함수의 꼴이 다릅니다. {name}")
                end, inputs = mul.output[0], [node.input[0]]
                gone |= {sigmoid.output[0], end}
                if single(end) and uses(end)[0].op_type == "Add":
                    # 잔차가 먼저 계산돼 있으면 더하기까지 한 번에 한다.
                    plus = uses(end)[0]
                    other = next(k for k in plus.input if k != end)
                    if graph.order.get(other, len(graph.order)) < graph.order[name]:
                        end = plus.output[0]
                        inputs.append(other)
                        gone.add(end)
                add("conv", inputs, end, **made)
            elif name not in outputs and kinds == ["Relu"]:
                end = uses(name)[0].output[0]
                gone.add(end)
                add("relu", node.input[:1], end, **made)
            else:
                raise ValueError(f"합성곱 뒤의 연산을 알 수 없습니다. {name} {kinds}")
        elif op == "Transpose" and node.input[0] == "pixels":
            cast, = uses(name)
            sub, = uses(cast.output[0])
            div, = uses(sub.output[0])
            if ((cast.op_type, sub.op_type, div.op_type) != ("Cast", "Sub", "Div") or a["perm"] != [0, 3, 1, 2]
                    or sub.input[0] != cast.output[0] or div.input[0] != sub.output[0]):
                raise ValueError("입력 정규화의 꼴이 다릅니다.")
            mean, std = (graph.floats(n.input[1]).reshape(-1) for n in (sub, div))
            if len(mean) != 3 or len(std) != 3:
                raise ValueError("색 채널별 평균과 표준편차가 필요합니다.")
            gone |= {n.output[0] for n in (cast, sub, div)}
            add("input", ["pixels"], div.output[0], conf=dict(mean=mean, std=std))
        elif op == "GlobalAveragePool":
            # 채널 주의: 평균 → 1×1 합성곱 → 0~1로 자른 배율 → 원래 값에 곱하기
            conv, = uses(name)
            hard, = uses(conv.output[0])
            mul, = uses(hard.output[0])
            h, made = _attributes(hard), _convolution(graph, conv)
            source = node.input[0]
            if ((conv.op_type, hard.op_type, mul.op_type) != ("Conv", "HardSigmoid", "Mul")
                    or set(mul.input) != {source, hard.output[0]} or made["weight"].shape[2:] != (1, 1)
                    or made["conf"] != dict(stride=(1, 1), padding=(0, 0), groups=1)
                    or source in outputs or {id(n) for n in uses(source)} != {id(node), id(mul)}):
                raise ValueError(f"채널 주의의 꼴이 다릅니다. {name}")
            gone |= {conv.output[0], hard.output[0], mul.output[0]}
            add("attention", [source], mul.output[0], weight=made["weight"], bias=made["bias"],
                conf=dict(alpha=h["alpha"], beta=h.get("beta", .5)))
        elif op == "MaxPool":
            size, = set(a["kernel_shape"])
            if a["strides"] != [1, 1] or a["pads"] != [size // 2] * 4 or size % 2 == 0 or a.get("ceil_mode", 0):
                raise ValueError(f"지원하지 않는 풀링입니다. {name}")
            add("pool", node.input[:1], name, conf=dict(size=size))
        elif op == "Resize":
            scales = graph.const[node.input[2]].tolist()
            if (scales != [1, 1, 2, 2] or a["mode"] != "nearest" or a.get("nearest_mode") != "floor"
                    or a.get("coordinate_transformation_mode") != "asymmetric"):
                raise ValueError(f"지원하지 않는 확대입니다. {name}")
            add("twice", node.input[:1], name)
        elif op == "DepthToSpace":
            if a["mode"] != "CRD":
                raise ValueError(f"지원하지 않는 화소 재배열입니다. {name}")
            add("shuffle", node.input[:1], name, conf=dict(size=a["blocksize"]))
        elif op == "Concat":
            if a["axis"] != 1:
                raise ValueError(f"채널이 아닌 축으로 이어 붙입니다. {name}")
            add("concat", node.input, name)
        elif op == "Cast":
            alias[name] = node.input[0]
        else:
            raise ValueError(f"알 수 없는 연산입니다. {op} {name}")

    steps.sort(key=lambda s: s.order)
    for step in steps:
        step.inputs = [alias.get(k, k) for k in step.inputs]
    final = {name: alias.get(name, name) for name in outputs}
    _chain_pools(steps)
    _place(steps, final)
    return steps, final


def _chain_pools(steps):
    """같은 값을 5·9·13칸 최댓값 풀링하면 5칸 풀링을 되풀이한 것과 같다. 큰 창은 앞 결과에서 이어 계산한다."""
    seen = {}
    for step in steps:
        if step.kind == "pool":
            source, size = step.inputs[0], step.conf["size"]
            if source in seen and size - seen[source][1] == 4:
                step.inputs, step.conf = [seen[source][0]], dict(size=5)
            seen[source] = step.output, size


def _place(steps, final):
    """한 번만 쓰이고 바로 이어 붙일 결과는 이어 붙일 버퍼에 직접 쓰도록 표시한다."""
    count = {}
    for name in [k for step in steps for k in step.inputs] + list(final.values()):
        count[name] = count.get(name, 0) + 1
    maker = {step.output: step for step in steps}
    for step in steps:
        if step.kind == "concat":
            for name in step.inputs:
                part = maker[name]
                if count[name] == 1 and part.kind in ("conv", "twice"):
                    part.into = step.output


def part(steps, outputs):
    """단계 목록을 outputs에 필요한 것과 나머지로 나눈다. 두 번째 목록은 첫 번째가 만든 값에서 이어 계산할 수 있다."""
    needed = set(outputs)
    for step in reversed(steps):
        if step.output in needed:
            needed.update(step.inputs)
    first, rest = ([s for s in steps if (s.output in needed) == wanted] for wanted in (True, False))
    if {s.into for s in first} & {s.output for s in rest}:
        raise ValueError("이어 붙일 버퍼가 두 부분에 걸쳐 있어 나눌 수 없습니다.")
    return first, rest


def branch(graph):
    """상자 분기를 떼어 낸다. 레벨마다 (특징 이름, [(가중치, 편향) 세 쌍])이고 마지막 합성곱 뒤에 지수와 보폭이 온다."""
    levels = []
    for name, stride in zip(DISTANCES, (8, 16, 32), strict=True):
        node, pairs = graph.nodes[name], []
        if (node.op_type != "Mul" or graph.nodes[node.input[0]].op_type != "Exp"
                or graph.const[node.input[1]].reshape(-1).tolist() != [stride]):
            raise ValueError(f"상자 출력의 꼴이 다릅니다. {name}")
        source = graph.nodes[node.input[0]].input[0]
        for size, last in ((1, True), (3, False), (3, False)):
            if not last:
                mul = graph.nodes[source]
                source = next(k for k in mul.input if graph.nodes[k].op_type != "Sigmoid")
                sigmoid = next(k for k in mul.input if k != source)
                if mul.op_type != "Mul" or list(graph.nodes[sigmoid].input) != [source]:
                    raise ValueError(f"상자 분기의 활성 함수가 다릅니다. {name}")
            conv = graph.nodes[source]
            made = _convolution(graph, conv) if conv.op_type == "Conv" else None
            if (made is None or made["weight"].shape[2:] != (size, size)
                    or made["conf"] != dict(stride=(1, 1), padding=(size // 2,) * 2, groups=1)):
                raise ValueError(f"상자 분기의 합성곱이 다릅니다. {name}")
            pairs.insert(0, (made["weight"], made["bias"]))
            source = conv.input[0]
        levels.append((source, pairs))
    return levels
