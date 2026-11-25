"""The Python examples in the README and in the documentation are run as written, and the output they claim is checked."""
import contextlib
import io
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)


def python_blocks(path, after=None):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        text = fh.read()
    if after:
        text = text[text.index(after):]
    return re.findall(r"```python\n(.*?)```", text, re.S)


class TestDocumentedPython(unittest.TestCase):
    def run_block(self, block, name):
        """Execute one block from a folder that holds examples/ (as the repository root does); return (namespace, output)."""
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.symlink(os.path.abspath(os.path.join(ROOT, "examples")), os.path.join(d, "examples"))
            os.chdir(d)
            try:
                ns, out = {}, io.StringIO()
                with contextlib.redirect_stdout(out):
                    exec(compile(block, name, "exec"), ns)
                files = os.listdir(d)
            finally:
                os.chdir(old)
        return ns, out.getvalue(), files

    def test_readme_example(self):
        blocks = python_blocks("README.md", after="## From Python")
        self.assertEqual(len(blocks), 1)
        ns, out, _ = self.run_block(blocks[0], "README.md")
        self.assertIn("Pbcm (#57) -> Pca2_1 (#29)", out)
        self.assertIn("m1 GM2- 1.1844 A", out)

    def test_python_guide_blocks(self):
        blocks = python_blocks("docs/guide/python.md")
        self.assertEqual(len(blocks), 5)
        # the tour
        ns, out, files = self.run_block(blocks[0], "docs/guide/python.md (tour)")
        for claimed in ("Pbcm (#57) -> Pca2_1 (#29)", "m1 GM2- 0,0,0 1.1844 A", "a>b every operation of the child",
                        "[('X5+', 'Pbca (#61)'), ('X2-', 'Pca2_1 (#29)')]", "['X5+ X2- GM4-', 'X5+^3']",
                        "Pm-3m (#221) [(1, 1), (2, 2), (3, 3), (4, 3), (5, 3)]", "4/mmm I4/mcm (#140)"):
            self.assertIn(claimed, out)
        self.assertIn("POSCAR_half", files)
        self.assertEqual(ns["cmp"].child_sg.number, 29)
        self.assertEqual(ns["rel"].verdict, "a>b")
        self.assertEqual([lv.driver_name for lv in ns["cascade"].levels], ["X5+", "X2-"])
        self.assertEqual(ns["iso"].point_group, "4/mmm")
        # comparison contents, structures, symmetry helpers, phonons
        claims = [
            ["True", "(12, 1, 3)", "Hf1 4d (x,y,1/4) 0.241"],
            ["12 [5.266, 5.046, 5.076] 134.9", "(1, 3)"],
            ["8 Pbcm (#57)"],
            ["1 -3.027 X2- 3", "2 1.716 X5- 6"],
        ]
        for block, wanted in zip(blocks[1:], claims):
            _, out, _ = self.run_block(block, "docs/guide/python.md")
            for claimed in wanted:
                self.assertIn(claimed, out)


if __name__ == "__main__":
    unittest.main()
