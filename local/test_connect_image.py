"""제출 파일에 이미지를 연결하는 변환이 두 곳만 바꾸고, 잘못된 입력에서는 파일을 건드리지 않는지 확인한다."""
import contextlib
import difflib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import connect_image as connect

ROOT = connect.ROOT
ADDRESS = "ghcr.io/owner/pose-service:offline"


class ConnectTests(unittest.TestCase):
    def setUp(self):
        self.text = (ROOT / "exam/template.yaml").read_text(encoding="utf-8")
        if json.loads((ROOT / "exam/images.json").read_text(encoding="utf-8")):
            # 이미 연결한 제출 파일이면 연결하기 전 형태로 되돌려 시험한다.
            for before, after in connect.CHANGES:
                self.assertEqual(self.text.count(after), 1)
                self.text = self.text.replace(after, before)

    def test_only_two_places_change(self):
        text, images, result = connect.connect(self.text, ADDRESS)
        changed = [line for line in difflib.unified_diff(self.text.splitlines(), text.splitlines(), n=0, lineterm="")
                   if line[:1] in "+-" and line[:3] not in ("+++", "---")]
        self.assertEqual(changed, [
            "-  ReferenceImageUri: {Type: String}",
            "+  ImagePose: {Type: String}",
            "-          Image: !Ref ReferenceImageUri",
            "+          Image: !Ref ImagePose",
        ])
        self.assertEqual(images, {"Pose": ADDRESS})
        self.assertTrue(result["custom_image"] and result["environment_matched"])
        self.assertEqual((result["security_points"], result["ops_points"], result["gpu_max"]), (10, 5, 8))
        self.assertEqual(result["environment_count"], 0)

    def test_bad_address_or_connected_template(self):
        for address in ("", "10.0.0.1/pose:1", "123456789012.dkr.ecr.ap-northeast-2.amazonaws.com/pose:1",
                        "ghcr.io/owner/pose service:1", None):
            with self.subTest(address=address), self.assertRaises(ValueError):
                connect.connect(self.text, address)
        text, _, _ = connect.connect(self.text, ADDRESS)
        with self.assertRaises(ValueError):
            connect.connect(text, ADDRESS)
        for before, after in (('Cpu: "3072"', 'Cpu: "2048"'), ('DesiredCapacity: "3"', 'DesiredCapacity: "8"')):
            self.assertEqual(self.text.count(before), 1)
            with self.subTest(after=after), self.assertRaises(ValueError):
                connect.connect(self.text.replace(before, after), ADDRESS)

    def test_candidates_from_a_disconnected_template_carry_no_leftover_variable(self):
        # 연결만 되돌린 템플릿에는 신호 변수가 남아 있다. 그 형태에서 만드는 후보는 요청한 변수만 가져야 한다.
        candidate, signal = connect.candidate, connect.contract.SIGNAL
        self.assertIn(signal["Name"], self.text)
        # 그 형태 그대로 기준 이미지로 배포하는 것도 배포 계약 검사를 통과한다.
        left = connect.contract.check(self.text, {}, expected_env={})
        self.assertEqual((left["custom_image"], left["host_signal"], left["environment_count"]), (False, True, 0))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "exam").mkdir()
            (root / "exam/template.yaml").write_text(self.text, encoding="utf-8")
            with patch.object(candidate, "ROOT", root):
                for image, asked, expected in ((None, False, None), (ADDRESS, False, None), (ADDRESS, True, [signal])):
                    with self.subTest(image=image, asked=asked):
                        text = candidate._render(image, 2, True, {}, signal=asked)[0]
                        task = candidate.kit.load_template(text)["Resources"]["Task"]["Properties"]
                        self.assertEqual(task["ContainerDefinitions"][0].get("Environment"), expected)

    def test_files_change_only_with_write(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "exam").mkdir()
            (root / "exam/template.yaml").write_text(self.text, encoding="utf-8")
            (root / "exam/images.json").write_text("{}\n", encoding="utf-8")
            with patch.object(connect, "ROOT", root), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(connect.main([ADDRESS]), 0)
                self.assertFalse(json.loads(out.getvalue())["written"])
                self.assertEqual((root / "exam/template.yaml").read_text(encoding="utf-8"), self.text)
                self.assertEqual((root / "exam/images.json").read_text(encoding="utf-8"), "{}\n")
                self.assertEqual(connect.main([ADDRESS, "--write"]), 0)
            expected = connect.connect(self.text, ADDRESS)[0]
            self.assertEqual((root / "exam/template.yaml").read_text(encoding="utf-8"), expected)
            self.assertEqual(json.loads((root / "exam/images.json").read_text(encoding="utf-8")), {"Pose": ADDRESS})
            # 한 번 연결한 뒤에는 다시 실행해도 파일을 바꾸지 않고 거부한다.
            with patch.object(connect, "ROOT", root), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                connect.main([ADDRESS, "--write"])
            self.assertEqual((root / "exam/template.yaml").read_text(encoding="utf-8"), expected)


if __name__ == "__main__":
    unittest.main()
