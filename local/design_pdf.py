"""현재 템플릿과 로컬 검사 결과를 확인한 뒤 3쪽짜리 설계 설명서를 작성한다.

템플릿이 기준 이미지를 쓰면 기준 설계 설명을, 맞춤 이미지(ImagePose)를 쓰면 그 구성의 설명을 만든다.
"""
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


SELECTED = dict(DUAL_PROFILE="surge-reg", DUAL_POLICY="trim")


def check(template=ROOT / "exam/template.yaml", images=ROOT / "exam/images.json"):
    """분리한 PDF 환경에서는 프로젝트 가상 환경의 공식 로컬 검사기를 호출한다. 맞춤 이미지 여부를 돌려준다."""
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
    reference = not details["images"] and task["Image"] == {"Ref": "ReferenceImageUri"} and "Environment" not in task
    custom = (set(details["images"]) == {"Pose"} and task["Image"] == {"Ref": "ImagePose"}
              and {e["Name"]: e["Value"] for e in task.get("Environment", [])} == SELECTED
              and not task.get("Command") and not task.get("EntryPoint"))
    if (reference == custom
            or not verified["ok"] or verified["security_points"] != 10 or verified["ops_points"] != 5
            or abs(verified["max_hourly_usd"] - 7.9345) > .00001
            or [int(host[key]) for key in ("MinSize", "DesiredCapacity", "MaxSize")] != [2, 8, 8]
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
    if custom:
        return dict(custom=True, **selected_evidence())
    reference_evidence()
    return dict(custom=False)


def selected_evidence():
    """맞춤 이미지 설명에 쓰는 수치가 측정 요약과 같은지 확인하고 본문에 넣을 값을 돌려준다."""
    folder = ROOT / "local/measurements"
    cover = json.loads((folder / "l4-endurance-reg-coverage-20261223.json").read_text())
    fleet = json.loads((folder / "l4-endurance-reg-fleet-20261223.json").read_text())
    baked = json.loads((folder / "l4-baked-reg-run22-20261224.json").read_text())
    moved = json.loads((folder / "l4-loaded-reg-run23-driver595-20261224.json").read_text())
    stages = {"1": (63, 63, 0), "2": (1125, 1125, 0), "3": (6250, 6250, 0),
              "4": (62500, 21719, 600), "5": (225000, 19706, 523)}
    for key, (sent, correct, wrong) in stages.items():
        row = cover["stages"][key]
        if (row["sent"], row["correct"], row["wrong"], row["http_503"]) != (sent, correct, wrong, sent - correct - wrong):
            raise ValueError("최종 후보의 단계별 요청·정답 기록이 달라졌습니다.")
    measured = fleet["source"]["measured"]
    if (cover["candidate"] != "surge-reg-trim" or cover["checked_windows"] != 222
            or round(cover["measured"]["accuracy"] * 100, 2) != 97.75
            or round(cover["overload"]["wrong"] / cover["overload"]["judged"] * 100, 1) != 2.6
            or [round(measured[k]) for k in ("p50_ms", "p95_ms", "p99_ms")] != [106, 158, 202]):
        raise ValueError("최종 후보의 정확도 또는 지연 기록이 달라져 설명을 갱신해야 합니다.")
    return baked_evidence(baked, moved)


def baked_evidence(baked, moved):
    """엔진을 이미지에 넣어 기동한 L4 기록 두 건에서 본문에 쓰는 기동 시간을 확인해 돌려준다.

    baked는 L4에서 엔진을 만들고 그 자리에서 이미지를 조립해 기동한 기록이다. moved는 같은 엔진으로 따로 조립한
    최종 이미지를 드라이버가 다른 L4에 그대로 옮겨 기동한 기록이며, 본문에는 이 이미지의 시간을 쓴다.
    """
    rows = ((baked, "local_baked_container_verification", 4), (moved, "local_loaded_image_verification", 0))
    for row, mode, made in rows:
        build, capture, stages = row["build"], row["http"]["capture"], row["http"]["stages"]
        if (row["mode"] != mode or (row["profile"], row["policy"]) != (SELECTED["DUAL_PROFILE"], SELECTED["DUAL_POLICY"])
                or (build["generated"], build["preflight_loads"]) != (made, 4) or not capture["ready"]
                or not row["startup_within_plan"] or capture["status_codes"].keys() - {"200", "503"}
                or build["manifest_sha256"] != baked["build"]["manifest_sha256"]
                or build["plan_bytes"] != baked["build"]["plan_bytes"]
                or any(stages[k]["correct"] != stages[k]["planned"] for k in ("before", "low", "loss", "return"))):
            raise ValueError("고정 엔진 기동 기록이 달라져 설명을 갱신해야 합니다.")
    ready = round(moved["http"]["capture"]["ready_s"])
    # 한 대의 한계를 넘긴 두 구간(혼합 정밀도 엔진이 답한 구간)의 200 응답 중 오답 비율이다.
    busy = [row["http"]["stages"][k] for row in (baked, moved) for k in ("high", "peak")]
    wrong = round(sum(s["wrong"] for s in busy) / sum(s["judged"] for s in busy) * 100, 1)
    if ((baked["gpu"], moved["gpu"]) != ("NVIDIA L4, 580.196.07", "NVIDIA L4, 595.112.07")
            or len(moved["build"]["layers"]) != 24 or round(baked["build"]["compile_s"]) != 286
            or round(baked["http"]["capture"]["ready_s"]) != 50 or ready != 49 or wrong != 2.1):
        raise ValueError("엔진을 만든 호스트나 옮긴 호스트의 기록이 달라져 설명을 갱신해야 합니다.")
    return dict(ready=ready, busy_wrong=wrong, compile_s=round(baked["build"]["compile_s"]),
                image=moved["build"]["image"])


def reference_evidence():
    source = json.loads((ROOT / "local/measurements/l4-kernels-20261223.json").read_text())
    direct = source["scores"]["final-search-float-b4"]
    peak = source["scores"]["http-search-float-main-peak"]
    switch = source["scores"]["transition-search-float-main"]
    # 전체 커널 탐색이 시간 제한에 걸렸으므로, 이 설정의 직접·HTTP 기록 8건을 모두 대조한다.
    proof = [s for key, s in source["scores"].items() if "search-float-" in key]
    built = source["placements"][direct["placement_id"]]["fast"]
    stages = {"low": (4, 4), "normal": (168, 168), "loss": (192, 192),
              "return": (168, 168), "high": (2090, 253), "peak": (7500, 250)}
    for role, (sent, correct) in stages.items():
        row = source["scores"]["http-search-float-main-" + role]
        if (row["sent"], row["correct"], row["wrong"], row["failed"]) != (sent, correct, 0, sent - correct):
            raise ValueError("FP32의 HTTP 요청 수와 정답 기록이 달라졌습니다.")
    if set(built) != {"det", "pose"} or any(
            e["options"]["precision"] != "fp32" or e["tf32"] is not False or e["int8"] is not False
            or e["runtime"]["gpu"] != "NVIDIA L4" or e["formats"]["fp16_conv_io"] != 0
            or e["formats"]["fp32_conv_io"] <= 0 for e in built.values()):
        raise ValueError("검출과 관절의 L4 FP32 실행 조건이 다릅니다.")
    if (source["state"]["mode"] != "L4" or source["checked"] != 75 or len(source["missing"]) != 17
            or len(proof) != 8 or any(s["placement_id"] != direct["placement_id"] for s in proof)
            or [s["correct"] for s in switch["stages"]] != [210, 240, 210] or direct["batch"] != 4
            or direct["n"] != 1000 or direct["correct"] != 1000 or direct["timeouts"]
            or round(direct["images_per_second"], 2) != 24.00
            or (peak["rps"], peak["seconds"], peak["sent"]) != (750, 10, 7500)
            or (peak["correct"], peak["wrong"], peak["failed"], peak["http_503"]) != (250, 0, 7250, 7250)):
        raise ValueError("L4 비교의 실행 환경과 정답·실패 수가 바뀌어 설명을 갱신해야 합니다.")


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
        self.text(LEFT, 806, "서버 설계서    /    명세 2.1    /    2026. 12. 24.", 8.5, "M", MUTED)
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
    if facts["custom"]:
        p.title(450, "사진 한 장을 처리하는 순서", "맞춤 추론 이미지   /   결과 캐시 없음")
        p.row(469, "01    접수", ["ALB가 처리 중인 요청이 가장 적은 정상 태스크로 POST /infer를 전달한다.",
                                 "서버는 평시 12건, 혼잡 시 8건까지 받고 넘치면 즉시 503으로 거절한다."])
        p.row(531, "02    사람 검출", ["RTMDet-x TensorRT 엔진이 최대 4장을 묶어 점수 0.3 이상인 사람 중",
                                    "최고점 상자를 고른다. 사람이 없으면 이미지 전체를 관절 모델에 전달한다."])
        p.row(593, "03    관절 추정", ["RTMW3D-x 엔진이 384 × 288 입력에서 전신 관절 133개를 추정한다.",
                                    "두 모델 모두 평시에는 FP32, 0.2초에 10건 이상 몰리면 혼합 정밀도 엔진을 쓴다."])
        p.row(655, "04    응답", ["요청 ID와 133쌍의 2D 좌표, 133개의 3D 좌표를 JSON으로 반환한다.",
                                 "10초 안에 HTTP 200을 받고 평균 오차가 3.5px와 25mm 이하여야 정답이다."])
        p.line(LEFT, 717, RIGHT, 717)
        p.note(743, "배포 기준은 exam/template.yaml의 ImagePose다. 엔진 4개는 L4에서 미리 만들어 이미지에 넣었다.")
        p.note(760, "출처    과제 명세 4·5·6·11장, exam/template.yaml, exam/images.json, inference/server.py")
        p.finish()
        return
    p.title(450, "사진 한 장을 처리하는 순서", "기준 이미지   /   결과 캐시 없음")
    p.row(469, "01    접수", ["클라이언트는 POST /infer로 JPEG 원본과 X-Request-Id를 보낸다.",
                             "ALB는 처리 중인 요청 수가 가장 적은 정상 태스크로 요청을 전달한다."])
    p.row(531, "02    사람 검출", ["RTMDet-x가 점수 0.3 이상인 사람 중 최고점의 상자 하나를 고른다.",
                                "조건에 맞는 사람이 없으면 이미지 전체를 관절 모델에 전달한다."])
    p.row(593, "03    관절 추정", ["RTMW3D-x가 384 × 288 입력에서 전신 관절을 추정한다.",
                                "2D 좌표는 원본 사진의 픽셀, 3D 좌표는 카메라 기준 미터 단위로 변환한다."])
    p.row(655, "04    응답", ["요청 ID와 133쌍의 2D 좌표, 133개의 3D 좌표를 JSON으로 반환한다.",
                             "10초 안에 HTTP 200을 받고 평균 오차가 3.5px와 25mm 이하여야 정답이다."])
    p.line(LEFT, 717, RIGHT, 717)
    p.note(743, "배포 기준은 exam/template.yaml의 ReferenceImageUri다. 맞춤 추론 이미지는 연결하지 않았다.")
    p.note(760, "출처    과제 명세 4·5·6·11장, exam/template.yaml, exam/images.json")
    p.finish()


def operations(c, facts):
    p = Page(c, 2, "확장 및 장애 복구", "요청이 늘기 전에 GPU 8대를 준비한다",
             "기동 지연을 줄이기 위해 최대 용량으로 시작하고 수요가 급감하면 2대까지 줄인다.")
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
    p.row(407, "확장과 축소", ["분당 250건 이상이면 8대, 200건 미만이 20분간 이어지면 2대로 조정한다.",
                              "직전 2분 중 한 분이 5천 건 이상이었고 현재 요청이 1건 이상이면 조기 축소를",
                              "검토한다. 요청 수와 ALB 자체 5xx의 합이 200 미만이고 정상 2대 이상이어야 한다."])
    p.row(486, "장애 감지", ["ALB는 5초마다 /health를 확인한다(제한 2초, 제외 기준 연속 2회). 검사 주기로 보면",
                            "즉시 실패 시 5~10초, 무응답 시 7~12초가 걸린다. 서버는 종료 신호를 받으면 12초간",
                            "요청을 더 처리한다. 신호 없이 꺼지면 제외 전 요청은 실패한다. 복구 시간은 미측정이다."])
    if facts["custom"]:
        p.row(565, "대체와 복구", ["ASG가 호스트를 보충하고 ECS가 태스크를 배치한다. 새 태스크는 이미지에 넣은",
                                  f"엔진을 읽어 준비한다. 드라이버가 다른 L4로 옮긴 이미지는 {facts['ready']}초가 걸렸다. 엔진을",
                                  "열지 못하면 새로 만든다(약 5분). 최초 기동이 이 경로면 기동 제한 10분을 넘길 수 있다."])
    else:
        p.row(565, "대체와 복구", ["ASG가 호스트를 보충하고 ECS가 태스크를 배치한다. ALB가 준비된 대상으로",
                                  "요청을 보낸다. 축소할 때는 영역 균형을 고려해 새 호스트부터 줄인다.",
                                  "배포 실패 시 이전에 완료된 배포가 있어야 자동으로 되돌릴 수 있다."])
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
    # 비교 대상은 공식 기준 설계(policy_kit의 reference_template.yaml)다.
    capacity = ["용량 공급자의 목표 추적(태스크 2~4개, 대상당 분당 90건)을 호스트마다 태스크",
                "하나인 DAEMON 서비스와 8대 시작 구성으로 바꿨다. 호스트는 경보로 2~8대를 오간다.",
                "ALB 확인은 10초 간격·제한 5초에서 5초 간격·제한 2초로, 경보는 2개에서 7개로 바꿨다."]
    isolation = ["격리와 권한은 기준 설계와 같다. 허용한 보안그룹에서만 요청을 받고 공인 IP 없이",
                 "사설망에서 실행한다. 호스트는 IMDSv2와 암호화한 디스크를 쓴다. 컨테이너는 사용자",
                 "10001, 읽기 전용 루트, 쓰기 가능한 /tmp로 실행하고 추가 리눅스 권한은 모두 뺐다."]
    if facts["custom"]:
        p.title(404, "이번 회차에 바꾼 점", "1회차   /   기준 설계 대비")
        p.row(419, "추론 이미지", ["기준 이미지 대신 같은 가중치를 TensorRT 10.4 엔진으로 실행하는 이미지를 연결했다.",
                                  "상태 확인 유예를 900초로 늘리고 루트 디스크를 gp3 100GB에서 gp2 200GB로 바꿨다."])
        p.row(481, "용량과 상태 확인", capacity)
        p.row(560, "그대로 둔 것", isolation)
        p.line(LEFT, 639, RIGHT, 639)
        p.title(664, "현재 검증 범위", "로컬 정책 검사   /   보안 15개·운영 5개 통과")
        p.text(LEFT, 683, "별도 L4 한 대에 8분의 1 부하를 37분간 보냈다. 1~3단계 7,438건은 모두 정답이었다.", 10.6)
        p.text(LEFT, 697, "4단계는 초당 72.4건, 5단계는 65.7건을 맞혔고 넘친 요청은 503으로 거절했다.", 10.6)
        p.text(LEFT, 711, "200 응답의 정확도는 97.75%, 정답 응답의 p50·p95·p99는 106·158·202ms였다.", 10.6)
        p.text(LEFT, 725, "게시한 이미지는 엔진을 다시 만들어 기동과 짧은 부하만 다시 쟀다. 그 부하의 혼잡 구간", 10.6)
        p.text(LEFT, 739, f"오답률은 {facts['busy_wrong']}%였다(37분 측정은 2.6%). 엔진을 만들 때마다 이 값이 달라진다.", 10.6)
        p.text(LEFT, 753, "AWS에서의 기동 시간과 8대 분산, 실제 장애 복구는 검증 전이다.", 11.0, "B", GOLD)
        p.line(LEFT, 762, RIGHT, 762)
        p.note(776, "출처    과제 명세 7·8·9장, 공식 정책 검사기, local/measurements의 l4-endurance-reg·l4-baked-reg·l4-loaded-reg 기록")
        p.finish()
        return
    p.title(416, "기준 설계에서 바꾼 점")
    p.row(431, "용량과 상태 확인", capacity)
    p.row(510, "그대로 둔 것", isolation)
    p.line(LEFT, 589, RIGHT, 589)
    p.title(625, "현재 검증 범위", "로컬 정책 검사   /   보안 15개·운영 5개 통과")
    p.text(LEFT, 652, "최고 부하 6,000건/초를 균등하게 처리하려면 한 대가 초당 750건, 한 대가 빠지면 약 857건을 맡는다.", 10.6)
    p.text(LEFT, 670, "별도 L4에서 TensorRT FP32는 초당 24장으로 연습 사진 1,000장과 부하 전환 660건을 모두 맞혔다.", 10.6)
    p.text(LEFT, 688, "같은 서버에 초당 750건을 10초간 보냈을 때는 250건을 맞히고 7,250건을 거절했다.", 10.6)
    p.text(LEFT, 713, "기준 이미지의 AWS 처리량과 실제 장애 복구, 최고 부하 성공률은 검증 전이다.", 11.0, "B", GOLD)
    p.line(LEFT, 731, RIGHT, 731)
    p.note(755, "출처    과제 명세 7·8·9장, 공식 정책 검사기, l4-kernels-20261223.json의 search-float-main 측정 8건")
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
    print(args.output, len(result.getvalue()), "맞춤 이미지" if facts["custom"] else "기준 이미지")


if __name__ == "__main__":
    main()
