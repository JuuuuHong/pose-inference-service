"""배포 입력 복사 시 원본 변경·덮어쓰기를 막는다."""
from pathlib import Path
import tempfile
import unittest

from stage_files import copy_input


class CopyInputTest(unittest.TestCase):
    def test_immutable_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            src, dest = (Path(directory) / n for n in ("graph.onnx", "staged.onnx"))
            src.write_bytes(b"original")
            copy_input(src, dest)
            self.assertEqual(src.read_bytes(), dest.read_bytes())
            dest.write_bytes(b"changed")
            self.assertEqual(src.read_bytes(), b"original")
            with self.assertRaises(ValueError):
                copy_input(src, dest)

    def test_links_and_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src, dest, alias = (root / n for n in ("source", "dest", "alias"))
            src.write_bytes(b"original")
            alias.symlink_to(src)
            dest.symlink_to(root / "missing")
            for source, target in ((alias, root / "new"), (src, dest), (root, root / "new")):
                with self.assertRaises(ValueError):
                    copy_input(source, target)
            self.assertFalse((root / "new").exists())
            self.assertFalse((root / "missing").exists())


if __name__ == "__main__":
    unittest.main()
