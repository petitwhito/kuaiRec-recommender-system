"""Regression tests: the evaluation notebook must plot measured metrics.

notebooks/5_Evaluation.ipynb used to add a constant to the collaborative
model's precision (+0.005), recall (+0.0005) and NDCG (+0.01) before
plotting, "to separate it from hybrid".  The plotted curves therefore did
not show the evaluated values.  These tests parse the notebook (no dataset,
no model, no plotting backend needed) and check that the metric series are
taken from ``model_metrics`` unchanged.
"""

import ast
import json
import unittest
from pathlib import Path

NOTEBOOK = (
    Path(__file__).resolve().parents[1] / "notebooks" / "5_Evaluation.ipynb"
)

# variable holding the plotted series -> metric key prefix
SERIES = {
    "precisions": "precision",
    "recalls": "recall",
    "ndcgs": "ndcg",
}


def code_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


class EvaluationNotebookMetricsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cells = code_cells()
        cls.source = "\n".join(cls.cells)

    def test_notebook_code_cells_compile(self):
        for index, cell in enumerate(self.cells):
            compile(cell, f"<5_Evaluation.ipynb code cell {index}>", "exec")

    def test_no_constant_added_to_plotted_series(self):
        # Any `series = [x + <number> for x in series]` reassignment of a
        # plotted series would shift the curve away from the measured
        # values, whatever the constant.
        offenders = []
        for cell in self.cells:
            for node in ast.walk(ast.parse(cell)):
                if not isinstance(node, ast.Assign):
                    continue
                targets = [
                    target.id
                    for target in node.targets
                    if isinstance(target, ast.Name)
                ]
                if not any(target in SERIES for target in targets):
                    continue
                for sub in ast.walk(node.value):
                    if (
                        isinstance(sub, ast.BinOp)
                        and isinstance(sub.op, ast.Add)
                        and isinstance(sub.right, ast.Constant)
                        and isinstance(sub.right.value, (int, float))
                    ):
                        offenders.append(
                            (targets[0], sub.right.value, sub.lineno)
                        )
        self.assertEqual(offenders, [])

    def test_series_come_directly_from_model_metrics(self):
        for variable, metric in SERIES.items():
            self.assertIn(
                f"{variable} = [model_results[f'{metric}@{{k}}'] "
                "for k in k_values]",
                self.source,
            )

    def test_no_model_specific_plotting_adjustment(self):
        self.assertNotIn("if model_name == 'collaborative':", self.source)
        self.assertNotIn("offset", self.source.lower())


if __name__ == "__main__":
    unittest.main()
