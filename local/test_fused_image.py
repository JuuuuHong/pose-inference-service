"""제출 파일에 연결한 이미지가 지금 소스로 만든 것인지, 이미지에 필요한 파일이 빠지지 않았는지 확인한다."""
import ast
import json
from pathlib import Path
import re
import unittest

import fused_image


LOCAL = Path(__file__).resolve().parent
# exam/images.json에 연결한 주소, 그 이미지를 확인한 기록(fused_image.py --check --record), L4에서 띄워 잰 기록이다.
# 이미지를 바꿀 때 함께 바꾼다. 주소에 올린 내용이 이 기록과 같은지는 올린 직후 레지스트리에서 받은 설정과 계층으로 대조한다. 네트워크가
# 필요해 이 시험은 하지 않는다. 태그에는 linux/amd64 매니페스트 하나만 올리므로 태그의 해시는 기록의 번호와 다르다.
ADDRESS, RECORD, PROOF = "docker.io/juuhong/app-runtime:t26", "image-t26-20261229.json", "l4-image-20261229.json"


class ImageTests(unittest.TestCase):
    def test_connected_image_was_built_from_current_code(self):
        """코드나 빌드 파일만 고치고 예전 이미지를 연결해 둔 상태를 잡는다. 저장소에 넣지 않는 모델은 있을 때만 대조한다."""
        images = json.loads((LOCAL.parent / "exam/images.json").read_text(encoding="utf-8"))
        if not images:
            self.skipTest("기준 이미지를 쓰는 상태에서는 대조할 맞춤 이미지가 없습니다.")
        self.assertEqual(images, {"Pose": ADDRESS}, "연결한 주소와 확인한 기록을 함께 바꾸지 않았습니다.")
        record = json.loads((LOCAL / "measurements" / RECORD).read_bytes())
        self.assertEqual(record["recipes"], fused_image.recipes(), "이미지를 만든 뒤 빌드 파일이 바뀌었습니다.")
        sources = fused_image.sources()
        self.assertEqual(set(record["files"]), set(sources), "이미지에 들어가는 파일의 목록이 바뀌었습니다.")
        now = {name: fused_image.digest(path) for name, path in sources.items() if name.endswith(".py") or path.is_file()}
        self.assertEqual({name: record["files"][name] for name in now}, now, "이미지를 만든 뒤 그 안에 들어가는 파일이 바뀌었습니다.")

    def test_connected_image_has_run_on_the_gpu(self):
        """L4에서 띄워 보지 않은 이미지를 연결해 둔 상태를 잡는다."""
        record, proof = (json.loads((LOCAL / "measurements" / name).read_bytes()) for name in (RECORD, PROOF))
        self.assertEqual(proof["image_id"], record["image_id"], "연결한 이미지를 L4에서 띄워 확인한 기록이 없습니다.")

    def test_modules_loaded_at_startup_are_in_the_image(self):
        """함수 안에서만 불러오는 모듈은 서비스가 쓰지 않는 도구용이라 세지 않는다."""
        inside = {name.removesuffix(".py"): path for name, path in fused_image.sources().items() if name.endswith(".py")}
        ours = {path.stem for folder in (LOCAL, LOCAL.parent / "inference") for path in folder.glob("*.py")}

        def loaded(body):
            for node in body:
                if isinstance(node, ast.Import):
                    yield from (alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    yield node.module
                elif isinstance(node, (ast.If, ast.Try)) and "__main__" not in ast.unparse(getattr(node, "test", node)):
                    yield from loaded([*node.body, *node.orelse])

        for name, path in inside.items():
            with self.subTest(name=name):
                self.assertLessEqual(ours & set(loaded(ast.parse(path.read_text(encoding="utf-8")).body)), set(inside))

    def test_kernels_are_compiled_between_the_models_and_the_code(self):
        """코드만 고쳤을 때 모델 계층과, 커널과 상관없는 코드를 고쳤을 때 커널 계층을 다시 만들지 않는다."""
        text = (LOCAL.parent / "inference/Dockerfile.fused").read_text(encoding="utf-8")
        steps = re.findall(r"^(?:COPY|USER|RUN|CMD) .*$", text, re.M)
        kernels = steps.pop(1).removeprefix("COPY ").removesuffix(" ./").split()
        self.assertEqual(steps, ["COPY results/ results/", 'RUN ["python", "-s", "-B", "fused_image.py", "--kernels"]',
                                 "COPY *.py ./", "USER 10001:10001",
                                 'RUN ["python", "-s", "-B", "fused_image.py", "--inside"]',
                                 'CMD ["python", "-s", "-B", "fused_service.py"]'])
        # 커널을 만드는 데 쓰는 파일이 이 목록에 있어야 그것을 고쳤을 때 커널도 다시 만든다.
        self.assertLessEqual({"fused_conv.py", "fused_heads.py", "fused_kernels.py", "fused_engine.py", "fused_graph.py",
                              "fused_tiles.json"}, set(kernels))
        self.assertLessEqual(set(kernels), set(fused_image.CODE))


if __name__ == "__main__":
    unittest.main()
