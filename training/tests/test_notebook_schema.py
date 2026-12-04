import ast
import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "training" / "colab_ppe_benchmark.ipynb"


class TestNotebookSchema(unittest.TestCase):
    def test_colab_notebook_is_valid_nbformat_with_parseable_python_cells(self) -> None:
        raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
        nb = json.loads(raw)

        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 7)

        md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(md_cells), 1)
        self.assertGreaterEqual(len(code_cells), 6)

        for idx, cell in enumerate(code_cells):
            source = cell.get("source", [])
            code = "".join(source) if isinstance(source, list) else str(source)
            self.assertTrue(code.strip(), f"Code cell {idx} is empty")
            try:
                ast.parse(code)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in notebook code cell {idx}: {exc}")


if __name__ == "__main__":
    unittest.main()
