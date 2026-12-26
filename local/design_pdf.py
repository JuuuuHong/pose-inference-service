"""현재 템플릿과 측정 기록을 확인한 뒤 3쪽짜리 설계 설명서를 작성한다."""
import argparse
import json
from pathlib import Path
import subprocess

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/pdf/pose-service-design.pdf"
WIDTH, HEIGHT = A4
LEFT, RIGHT = 44, WIDTH - 44
INK, BODY, MUTED, RULE = "#102844", "#253F56", "#4E6578", "#C5D4DD"
TEAL, PALE, BLUE, GOLD, WHITE = "#007361", "#E7F5F0", "#2160AC", "#9C490A", "#FFFFFF"


def check(template=ROOT / "exam/template.yaml", images=ROOT / "exam/images.json"):
    """템플릿이 본문의 설명과 같은지 프로젝트 가상 환경의 공식 로컬 검사기로 확인하고 측정 수치를 돌려준다."""
    probe = """
import json, sys
from pathlib import Path
sys.path.insert(0, "local")
from policy_kit.template_check import load_template, check
from fleet_review import review
text = Path(sys.argv[1]).read_text()
images = json.loads(Path(sys.argv[2]).read_text())
template = load_template(text)
print(json.dumps(dict(images=images, resources=template["Resources"],
                      checked=check(text, list(images), 8).to_dict(), fleet=review(template))))
"""
    run = subprocess.run([ROOT / ".venv/bin/python", "-B", "-c", probe, str(template), str(images)], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    details = json.loads(run.stdout)
    verified = details["checked"]
    props = {name: value["Properties"] for name, value in details["resources"].items()}
    host, task = props["HostGroup"], props["Task"]["ContainerDefinitions"][0]
    if (set(details["images"]) != {"Pose"} or task["Image"] != {"Ref": "ImagePose"}
            or any(task.get(key) for key in ("Environment", "Command", "EntryPoint"))
            or not verified["ok"] or verified["security_points"] != 10 or verified["ops_points"] != 5
            or abs(verified["max_hourly_usd"] - 7.9345) > .00001
            or [int(host[key]) for key in ("MinSize", "DesiredCapacity", "MaxSize")] != [2, 4, 8]
            or host.get("TerminationPolicies") != ["NewestInstance"]
            or props["HostTemplate"]["LaunchTemplateData"]["InstanceType"] != "g6.xlarge"
            or props["ScaleOutAlarm"]["Threshold"] != 250 or props["ScaleInAlarm"]["Threshold"] != 200
            or props["ScaleInAlarm"]["EvaluationPeriods"] != 20
            or props["DemandDropAlarm"]["Metrics"][-1]["Expression"].count(">= 5000") != 2
            or not all(condition in props["DemandDropAlarm"]["Metrics"][-1]["Expression"]
                       for condition in ("(requests > 0)", "(requests + elb5xx) < 200", "(healthy >= 2)"))
            or props["Service"].get("AvailabilityZoneRebalancing") != "DISABLED"
            or props["Service"]["SchedulingStrategy"] != "DAEMON" or task["HealthCheck"]["Interval"] != 10
            or details["fleet"]["no_reply_s"] != [7, 12] or not details["fleet"]["healthy_floor_alarm"]):
        raise ValueError("이미지 연결, 용량, 비용 또는 상태 검사 설정이 바뀌어 설계 설명 갱신이 필요합니다.")
    return evidence()


def evidence():
    """본문에 쓰는 수치를 측정 요약에서 읽는다. 문장이 전제하는 결과가 달라졌으면 멈춘다."""
    folder = ROOT / "local/measurements"
    fused, image, ran, drain = (json.loads((folder / name).read_text()) for name in (
        "l4-fused-20261225.json", "image-t24-20261225.json", "l4-image-20261225.json", "l4-host-drain-20261224.json"))
    exact, quick, loads = fused["exact"], fused["quick"], {}
    if ran["image_id"] != image["image_id"]:
        raise ValueError("설명에 쓰는 L4 수치가 연결한 이미지로 잰 것이 아닙니다.")
    for row in ran["stages"]:
        loads[row["label"]] = dict(row, right=1 - row["wrong"] / row["http_200"])
    if (exact["practice"]["photos"], exact["practice"]["wrong"], exact["population"]["wrong"]) != (1000, 0, 0):
        raise ValueError("FP32로 계산한 답의 정답 수가 달라졌습니다.")
    if any(row["other"] for row in loads.values()) or any(
            loads[name]["http_503"] for name in ("2단계", "3단계", "3단계(4대)")):
        raise ValueError("부하 측정에 실패한 요청이 있어 설명을 갱신해야 합니다.")
    plain, hook = ([drain["cases"][f"{path}-{kind}"] for path in ("stop", "reboot")] for kind in ("plain", "hook"))
    if (drain["drain_s"] != 20 or any(c["exit_code"] != 137 or not 10 <= c["signal_to_exit_s"] < 11 for c in plain)
            or any(c["exit_code"] != 0 or not 20 <= c["signal_to_exit_s"] < 22 or c["probe_failed_while_serving"]
                   or c["probe_last_200_after_signal_s"] < 19.5 for c in hook)):
        raise ValueError("종료 유예 실험의 결과가 달라져 설명을 갱신해야 합니다.")
    photos = quick["photos"]["population"]
    # 기동마다 조금씩 다르므로 소스로 한 번, 완성한 이미지로 두 번 잰 값을 모두 쓴다.
    left = [quick["wrong_left_after_recomputing"]["population"]]
    for start in ("first_start", "second_start"):
        again = ran["answers"][start]["steady"]["population"]
        if again["photos"] != photos:
            raise ValueError("완성한 이미지로 잰 표본의 사진 수가 다릅니다.")
        left.append(again["wrong"])
    return dict(photos=photos, before=quick["wrong_of_engine_in_t20"]["population"], quick=quick["wrong"]["population"],
                again=quick["recomputed"]["population"], left=(min(left), max(left)),
                exact_ms=round(exact["one_photo_ms"][0]), ready=round(max(ran["ready_seconds"])), loads=loads)


def register_fonts():
    for key, weight in (("R", "Regular"), ("M", "Medium"), ("B", "Bold"), ("H", "ExtraBold")):
        path = Path.home() / "Library/Fonts" / f"Pretendard-{weight}.ttf"
        pdfmetrics.registerFont(TTFont(key, str(path)))


class Page:
    def __init__(self, canvas, n, section, title, brief):
        self.c = canvas
        self.text(LEFT, 42, "MOTIPHYSIO     /     INFERENCE SERVICE", 9, "B", TEAL)
        self.right(42, f"0{n}   {section}", 9, "B", MUTED)
        self.line(LEFT, 55, RIGHT, 55)
        self.text(LEFT, 106, title, 27, "H", INK)
        self.text(LEFT, 133, brief, 11.5, "M", BODY)
        self.line(LEFT, 787, RIGHT, 787)
        self.text(LEFT, 806, "서버 설계서    /    명세 2.1    /    2026. 12. 25.", 8.5, "M", MUTED)
        self.right(806, f"{n}    /    3", 9, "B", INK)

    def text(self, x, y, label, size=11, font="R", color=BODY, align="left", end=RIGHT):
        width = pdfmetrics.stringWidth(label, font, size)
        start = x - width * {"left": 0, "center": .5, "right": 1}[align]
        if start + width > end + .3 or start < LEFT - .3:
            raise ValueError(f"텍스트 폭 초과 {start:.1f}~{start+width:.1f} / {end:.1f} | {label}")
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(start, HEIGHT - y, label)

    def right(self, y, *args):
        self.text(RIGHT, y, *args, align="right")

    def line(self, x, y, x2, y2, color=RULE, width=.7):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.line(x, HEIGHT - y, x2, HEIGHT - y2)

    def box(self, x, y, width, height, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, HEIGHT - y - height, width, height, fill=1, stroke=0)

    def arrow(self, x, y, target):
        self.line(x, y, target, y, TEAL, 1.4)
        for dy in (-3, 3):
            self.line(target - 4, y + dy, target, y, TEAL, 1.4)

    def title(self, y, label, note=""):
        self.text(LEFT, y, label, 15.5, "B", INK)
        if note:
            self.right(y, note, 9, "M", MUTED)

    def row(self, y, label, lines, x=166):
        self.line(LEFT, y, RIGHT, y)
        self.text(LEFT, y + 22, label, 11, "B", TEAL, end=x - 7)
        for i, line in enumerate(lines):
            self.text(x, y + 22 + 17 * i, line, 10.6, "R")

    def note(self, y, text):
        self.text(LEFT, y, text, 9, "M", MUTED)

    def finish(self):
        self.c.showPage()


def architecture(c, facts):
    p = Page(c, 1, "구성 및 처리 흐름", "전신 관절 추론 서비스",
             "두 가용 영역의 GPU 서버가 JPEG 한 장에서 관절 133개의 2D·3D 좌표를 계산한다.")
    p.title(183, "요청 경로", "서울 리전   /   사설 서브넷 2개")
    p.box(LEFT, 201, RIGHT-LEFT, 206, "#F0F5F8")
    p.text(60, 224, "측정 클라이언트", 9.5, "B", MUTED)
    p.text(195, 224, "내부 진입점", 9.5, "B", MUTED)
    p.text(351, 224, "ECS 클러스터", 9.5, "B", MUTED)
    p.box(60, 262, 98, 74, WHITE)
    p.text(109, 288, "Fargate", 14, "B", INK, "center")
    p.text(109, 313, "발송 작업 15개", 10, "M", BODY, "center")
    p.arrow(158, 299, 193)
    p.text(176, 290, "80", 9, "B", TEAL, "center")
    p.box(195, 262, 107, 74, INK)
    p.text(248.5, 288, "내부 ALB", 13.5, "B", WHITE, "center")
    p.text(248.5, 313, "미완료 요청 기준", 10, "M", WHITE, "center")
    p.line(302, 299, 325, 299, TEAL, 1.4)
    p.line(325, 268, 325, 332, TEAL, 1.4)
    p.text(324, 257, "8080", 9, "B", TEAL, "center")
    for y, zone in ((268, "A"), (332, "B")):
        p.arrow(325, y, 349)
        p.box(351, y-25, 184, 50, WHITE)
        p.box(351, y-25, 3, 50, TEAL)
        p.text(365, y-5, f"가용 영역 {zone}", 10, "B", TEAL)
        p.text(365, y+13, "EC2 호스트당 추론 태스크 1개", 10.4, "M", INK)
    p.text(60, 388, "두 영역 합계 2~8대   /   g6.xlarge   /   호스트당 L4 GPU 1개   /   ECS DAEMON", 10, "B", BODY)
    p.title(450, "사진 한 장을 처리하는 순서", "맞춤 추론 이미지   /   결과 캐시 없음")
    p.row(469, "01    접수", ["ALB가 처리 중인 요청이 가장 적은 정상 태스크로 POST /infer를 전달한다. 서버는 평시",
                             "12건까지, 혼잡 시에는 검출을 곧 시작할 수 있는 요청만 받고 나머지는 503으로 거절한다."])
    p.row(531, "02    사람 검출", ["RTMDet-x가 점수 0.3 이상인 사람 중 최고점의 상자 하나를 고른다.",
                                "조건에 맞는 사람이 없으면 이미지 전체를 관절 모델에 전달한다."])
    p.row(593, "03    관절 추정", ["RTMW3D-x가 384 × 288 입력에서 전신 관절 133개를 추정한다. 2D 좌표는 원본 사진의",
                                "픽셀, 3D 좌표는 카메라 기준 미터 단위로 변환해 요청 ID와 함께 JSON으로 반환한다."])
    p.row(655, "04    정밀도", ["모델은 하나이고 서버마다 부하에 따라 정밀도만 바꾼다. 1초에 12건보다 적으면 FP32로",
                             "계산한다. 그보다 많으면 FP16으로 답하고 흔들릴 만한 사진만 FP32로 다시 계산한다.",
                             "0.3초에 30건 이상 몰리면 FP16으로만 답한다."])
    p.line(LEFT, 734, RIGHT, 734)
    p.note(753, "배포 기준은 exam/template.yaml의 ImagePose다. 두 모델의 가중치와 연산은 기준 이미지와 같고 실행 방법만 다르다.")
    p.note(769, "출처    과제 명세 4·5·6·11장, exam/template.yaml, exam/images.json, inference/server.py, local/fused_service.py")
    p.finish()


def operations(c, facts):
    p = Page(c, 2, "확장 및 장애 복구", "4대로 시작해 8대로 늘린다",
             "요청이 적은 동안 비용을 아끼고 3단계 전에 최대 용량을 준비한다. 수요가 급감하면 2대까지 줄인다.")
    p.title(180, "37분 동안의 요청량", "분당 요청 수   /   세로축 로그 눈금")
    x = lambda minute: 101 + (RIGHT - 101) * minute / 37
    for value, y in (("360,000", 207), ("100,000", 231), ("10,000", 274), ("1,000", 317), ("100", 360)):
        p.text(88, y+3, value, 9, "M", MUTED, "right")
        p.line(101, y, RIGHT, y, RULE, .45)
    for left, right, y, label in ((0, 2, 360, "준비"), (2, 7, 360, "1단계"), (7, 16, 317, "2단계"),
                                  (16, 21, 274, "3단계"), (21, 26, 231, "4단계"),
                                  (26, 31, 207, "5단계"), (31, 37, 360, "한가")):
        color = TEAL if 2 <= left < 31 else MUTED
        p.box(x(left), y, x(right)-x(left), 371-y, PALE if color == TEAL else "#EDF2F4")
        p.line(x(left), y, x(right), y, color, 2.1)
        p.text((x(left) + x(right))/2, y-8, label, 8.8, "B", color, "center")
        p.text(x(left), 386, str(left), 8.5, "M", MUTED, "center")
    for minute, low, high in ((7, 360, 317), (16, 317, 274), (21, 274, 231), (26, 231, 207), (31, 360, 207)):
        p.line(x(minute), low, x(minute), high, TEAL, 1.4)
    p.right(386, "37분", 8.5, "M", MUTED)
    p.row(407, "확장과 축소", ["분당 250건 이상이면 8대로 늘린다. 200건 미만이 20분간 이어지면 2대로 줄인다. 직전",
                              "2분 중 한 분이 5천 건 이상이었고 요청 수와 ALB 자체 5xx의 합이 200 미만이며 정상",
                              "대상이 2대 이상이면 20분을 기다리지 않고 줄인다."])
    p.row(486, "늘리는 시간", ["1회차에서 경보까지 약 138초, 새 호스트 준비에 330초가 걸렸다. 합치면 9분짜리 2단계",
                              f"안에 끝난다. 늦어져도 4대가 3단계를 받는다. L4 한 대에 그 몫(초당 {facts['loads']['3단계(4대)']['per_second']}건)을 보냈을 때",
                              "거절한 요청이 없었다. 확대는 장애 호스트의 교체를 기다리지 않는 단계 조정 정책으로 한다."])
    p.row(565, "장애 감지와 대체", ["ALB는 5초마다 /health를 확인한다(제한 2초, 제외 기준 연속 2회). 종료 신호를 받은 서버는",
                                 "20초간 요청을 더 처리한다. 호스트는 Docker보다 먼저 추론 컨테이너를 멈춘다. ASG가",
                                 "호스트를 보충하고 ECS가 태스크를 배치한다. GPU 호출이 실패해도 태스크를 바꾼다."])
    p.row(644, "관측과 진단", ["정상 대상이 2개 미만이거나 비정상 대상이 생기면 경보를 낸다. ALB와 대상의",
                              "5xx를 구분하고 대시보드에서 요청량과 p95를 본다. 로그는 7일간 보관한다.",
                              "장애 후에는 성공률이 99% 미만인 마지막 10초 구간까지 복구 시간을 계산한다."])
    p.line(LEFT, 721, RIGHT, 721)
    p.note(744, "채점하는 29분 동안 총 2,359,500건을 보낸다. 준비 2분과 한가 6분은 요청 성공률에서 제외한다.")
    p.note(761, "출처    과제 명세 9·10장, exam/template.yaml의 Targets·Service·ScaleIn·ScaleOut·DemandDropAlarm")
    p.finish()


def cost(c, facts):
    p = Page(c, 3, "비용 및 검증", "비용의 대부분은 GPU 가동 시간이다",
             "검사기 정가로 최대 구성은 시간당 7.9345달러다. 한가 구간에는 시간당 2.0005달러를 목표로 한다.")
    p.title(181, "가동 대수별 비용", "단위 USD   /   명세 8장 잠정 단가")
    columns = ((LEFT+10, "left"), (302, "right"), (428, "right"), (RIGHT-10, "right"))
    p.box(LEFT, 197, RIGHT-LEFT, 32, INK)
    for j, row in enumerate((("비용 항목", "시간당 단가", "8대 가동", "2대 가동"),
                             ("EC2  g6.xlarge", "0.9890", "7.9120", "1.9780"),
                             ("내부 ALB 1개", "0.0225", "0.0225", "0.0225"),
                             ("시간당 합계", "", "7.9345", "2.0005"))):
        y = 197 + 32*j
        if j == 3:
            p.box(LEFT, y, RIGHT-LEFT, 32, PALE)
        if j == 2:
            p.line(LEFT, y, RIGHT, y)
        for k, (xpos, how) in enumerate(columns):
            p.text(xpos, y+21, row[k], 10.5, "B" if j in (0, 3) else "M",
                   WHITE if not j else TEAL if j == 3 else BODY, how)
    p.text(LEFT, 352, "최대 구성으로 62분을 계산하면 1회 약 $8.20, 3회 약 $24.60이다. 실제 예산은 자원 생성부터", 10.6)
    p.text(LEFT, 369, "삭제 완료까지 15초 단위로 집계한다. 전송·ALB 처리량 요금과 측정 측 자원은 제외한다.", 10.6)
    p.title(400, "1회차 측정 뒤 바꾼 점", "2회차   /   1회차 대비")
    p.row(415, "정확도", ["1회차는 혼합 정밀도 엔진의 오답으로 정확도가 94.88%였다(순위 기준 95%). 모델은 그대로",
                         "두고 실행 방법을 cuDNN 합성곱과 직접 만든 CUDA 커널로 바꿨다. 사진 표본 "
                         f"{facts['photos']}장의",
                         f"오답이 {facts['before']}장에서 {facts['quick']}장으로 줄었고, 흔들릴 만한 {facts['again']}장을 FP32로 다시 계산하면 {facts['left'][0]}~{facts['left'][1]}장이다."])
    fourth, fifth = facts["loads"]["4단계"], facts["loads"]["5단계"]
    p.row(494, "혼잡 시 접수", ["받은 요청이 앞 배치를 기다리지 않게 검출을 곧 시작할 수 있는 요청만 받는다. L4 한 대에",
                               f"4·5단계 몫을 보내면 p50이 {round(fourth['p50_ms'])}·{round(fifth['p50_ms'])}ms다(1회차 100·103ms)."])
    p.row(556, "비용", ["8대 시작을 4대 시작으로 바꿔 요청이 적은 1·2단계의 비용을 줄였다."])
    p.row(601, "종료 처리", ["1회차의 장애 복구는 30초였다. 종료되는 호스트의 서버가 ALB의 대상 제외보다 먼저 끝나",
                            "2건이 실패했다(Docker의 정지 제한 10초). 유예를 20초로 늘리고, 호스트가 Docker보다",
                            "먼저 추론 컨테이너를 멈추게 했다."])
    p.row(680, "검증 범위", [f"완성 이미지를 L4 한 대에서: 4단계 초당 {fourth['answered_per_second']:.0f}건·정확도 {fourth['right']:.1%}, 5단계 {fifth['answered_per_second']:.0f}건·{fifth['right']:.1%}."])
    p.text(166, 719, "AWS에서의 확장과 호스트 종료 동작은 검증 전이다.", 10.6, "B", GOLD)
    p.line(LEFT, 742, RIGHT, 742)
    p.note(760, "출처    과제 명세 7·8·9장, 공식 정책 검사기, local/measurements의 l4-fused·l4-image·l4-host-drain 기록")
    p.finish()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=ROOT / "exam/template.yaml")
    parser.add_argument("--images", type=Path, default=ROOT / "exam/images.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    facts = check(args.template.resolve(), args.images.resolve())
    register_fonts()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    from io import BytesIO
    result = BytesIO()
    c = Canvas(result, pagesize=A4, invariant=True, pageCompression=1)
    c.setTitle("전신 관절 추론 서비스 설계서")
    c.setAuthor("Inference Service")
    for page in (architecture, operations, cost):
        page(c, facts)
    c.save()
    reader = PdfReader(result)
    if (len(reader.pages) != 3 or len(result.getvalue()) > 20_000_000 or
            any(term not in page.extract_text() for term, page in
                zip(("RTMDet-x", "장애 감지", "시간당 합계"), reader.pages, strict=True))):
        raise RuntimeError("설계서 크기, 한글 추출 또는 페이지 수가 올바르지 않습니다.")
    args.output.write_bytes(result.getvalue())
    print(args.output, len(result.getvalue()))


if __name__ == "__main__":
    main()
