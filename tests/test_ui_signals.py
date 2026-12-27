"""A button's clicked/triggered/toggled signal sends a hidden argument (checked=False).

Connected straight to a method that has an optional parameter, that False lands in
the parameter: Export CSV got folder=False (and wrote to standard input), and Drop got
ask=False (and deleted without asking). This scans every UI file so it can't return:
a method connected directly must take no argument other than self, or one whose name
says it's the signal's own (on, checked, index, _...). Anything else goes through a
lambda: button.clicked.connect(lambda: self.method()).
"""

import ast
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "src" / "shotseek" / "ui"
SIGNALS = {"clicked", "triggered", "toggled", "activated", "doubleClicked"}
SIGNAL_ARGS = {"on", "checked", "index", "link", "item", "column", "state"}


def _methods(tree):
    out = {}
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef):
                out[(cls.name, fn.name)] = [a.arg for a in fn.args.args[1:]]
    return out


def _direct_connections(tree):
    """(class, signal, method) for every `<x>.<signal>.connect(self.<method>)`."""
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        for node in ast.walk(cls):
            if not (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            ):
                continue
            if node.func.attr != "connect" or len(node.args) != 1:
                continue
            signal = node.func.value
            target = node.args[0]
            if (
                isinstance(signal, ast.Attribute)
                and signal.attr in SIGNALS
                and isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                yield cls.name, signal.attr, target.attr, node.lineno


def test_no_button_passes_its_checked_flag_into_a_real_parameter():
    problems = []
    for path in sorted(UI.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        methods = _methods(tree)
        for cls, signal, method, line in _direct_connections(tree):
            params = methods.get((cls, method))
            if params is None:
                continue  # inherited or a Qt method
            bad = [p for p in params if not (p.startswith("_") or p in SIGNAL_ARGS)]
            if bad:
                problems.append(
                    f"{path.name}:{line} {signal} -> {method}({', '.join(bad)})"
                )
    assert problems == [], "use a lambda for these:\n" + "\n".join(problems)
