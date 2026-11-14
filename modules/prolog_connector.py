"""
prolog_connector.py
-------------------
Bridge between Python and SWI-Prolog.

Primary backend : PySWIP (in-process SWI-Prolog)
Fallback backend: the `swipl` command line (used automatically if PySWIP
                  cannot be loaded, e.g. version/library mismatch).

Public API (identical for both backends)
    engine = PrologEngine()
    engine.set_facts({"problem_type": "classification", "target_classes": 2})
    engine.solve("score(A, S)", ["A", "S"])   -> [["random_forest", 7], ...]
"""
import json
import re
import subprocess
from pathlib import Path

PROLOG_DIR = Path(__file__).resolve().parent.parent / "prolog"
_SAFE = re.compile(r"^[a-z][a-z0-9_]*$|^\d+$")


def _convert(value):
    """Convert PySWIP objects (Atom, Functor, lists) to plain Python."""
    if isinstance(value, (list, tuple)):
        return [_convert(v) for v in value]
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, (int, float, str)):
        return value
    return str(value)


class PrologEngine:
    def __init__(self, backend="auto"):
        self.facts = {}
        self.backend = None
        self._prolog = None
        if backend in ("auto", "pyswip"):
            try:
                self._init_pyswip()
                self.backend = "pyswip"
            except Exception as exc:  # noqa: BLE001
                if backend == "pyswip":
                    raise
                self._pyswip_error = exc
        if self.backend is None:
            self._check_swipl()
            self.backend = "swipl-subprocess"

    # ------------------------------------------------------------ setup
    def _init_pyswip(self):
        from pyswip import Prolog  # imported lazily

        self._prolog = Prolog()
        path = (PROLOG_DIR / "load.pl").as_posix()
        list(self._prolog.query(f"consult('{path}')"))
        # sanity check
        assert list(self._prolog.query("algorithm(random_forest)"))

    @staticmethod
    def _check_swipl():
        try:
            subprocess.run(["swipl", "--version"], capture_output=True, check=True)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "SWI-Prolog was not found. Install it from https://www.swi-prolog.org "
                "and make sure `swipl` is on your PATH."
            ) from exc

    # ------------------------------------------------------------ facts
    def set_facts(self, facts: dict):
        """Replace all dataset facts. Values must be simple atoms or ints."""
        clean = {}
        for name, value in facts.items():
            if value is None:
                continue
            value = str(value).lower()
            if not (_SAFE.match(name) and _SAFE.match(value)):
                raise ValueError(f"Unsafe Prolog fact: {name}({value})")
            clean[name] = value
        self.facts = clean
        if self.backend == "pyswip":
            list(self._prolog.query("clear_dataset_facts"))
            for name, value in clean.items():
                list(self._prolog.query(f"assertz({name}({value}))"))

    # ------------------------------------------------------------ queries
    def solve(self, goal: str, variables):
        """Return every solution of `goal` as a list of [values-of-variables]."""
        template = "[" + ",".join(variables) + "]"
        full = f"findall({template}, ({goal}), L)"
        if self.backend == "pyswip":
            res = list(self._prolog.query(full))
            return _convert(res[0]["L"]) if res else []
        return self._solve_subprocess(full)

    def holds(self, goal: str) -> bool:
        if self.backend == "pyswip":
            return bool(list(self._prolog.query(goal)))
        return bool(self._solve_subprocess(f"findall(x, ({goal}), L)"))

    def _solve_subprocess(self, findall_goal):
        asserts = ",".join(f"assertz({n}({v}))" for n, v in self.facts.items()) or "true"
        load = f"consult('{(PROLOG_DIR / 'load.pl').as_posix()}'), " \
               f"consult('{(PROLOG_DIR / 'json_out.pl').as_posix()}')"
        program = f"{load}, ({asserts}), {findall_goal}, jv(L), nl"
        cmd = ["swipl", "-q", "-g", program, "-t", "halt"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if out.returncode != 0 and not out.stdout.strip():
            raise RuntimeError(out.stderr.strip() or "Prolog query failed")
        return json.loads(out.stdout.strip().splitlines()[-1])

    # ------------------------------------------------------------ helpers
    def one(self, goal, var):
        rows = self.solve(goal, [var])
        return rows[0][0] if rows else None
