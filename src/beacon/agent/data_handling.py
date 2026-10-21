"""Missing-data and filtering decisions written as literals in the analysis code.

A fill value, a missing-value code, a threshold that drops rows and a clip bound each decide which
data the answer is computed from, and each could reasonably have been set differently. Written as
a literal, such a decision is invisible to the sweep: it cannot be varied, so it is reported as
having no effect. This module finds them by parsing the code with fixed rules and no model, so
the run can ask for each one to be recorded as a choice and read through ``beacon_ws.choice``.

Four forms are flagged:

* **fill**: ``fillna`` with a literal number or boolean (a text fill only labels a missing value
  and is left alone); ``where`` or ``mask`` with a literal replacement;
  ``numpy.nan_to_num`` with a literal fill or its default one; ``numpy.where`` that puts a
  literal in place of missing values.
* **sentinel**: ``replace`` of numeric codes, or of any literal by a missing value; ``isin`` with
  a negative repeated-digit code; ``na_values`` holding a numeric code.
* **filter**: a comparison of a data column with a numeric literal (a column named by a string or
  by a variable, ``frame[name] > 0``), written as an operator, as
  ``gt``, ``ge``, ``lt``, ``le``, ``eq`` or ``ne``, as ``between``, or inside a ``query`` string.
* **clip**: ``clip`` or ``numpy.clip`` with a literal bound.

Everything else a literal does in analysis code is left alone: column names, indices, rounding
digits, unit conversions, plotting parameters and the size of the top set. A comparison inside
an ``assert``, the test of an ``if``, a ``while`` or a conditional expression, a ``print`` call
or an f-string checks the data rather than changing it and is not flagged, and neither is
``rank <= k``, which is the top set again. A value read through ``beacon_ws.choice`` is a
recorded choice: the scan sees a call where a literal would be, and nothing inside the call is
examined.

A named constant assigned once at the top of the code (``MIN_POP = 50``) counts as the literal it
holds, so hoisting a threshold into a name does not hide it.

A line that is structural rather than discretionary is kept by ending it with
``# structural: <reason>``, on any line of the flagged expression or on the line that assigns
its named constant. The reason is returned so the run can write it down.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass, field

#: The trailing comment that marks a flagged line as structural. The reason must not be empty.
STRUCTURAL = re.compile(r"#\s*structural\s*:(.*)$", re.IGNORECASE)

#: Names that are modules in analysis code, never data. ``np.nan`` is not a column.
MODULES = frozenset(
    {
        "np", "numpy", "pd", "pandas", "gpd", "geopandas", "math", "beacon_ws", "plt",
        "matplotlib", "scipy", "stats", "nx", "networkx", "shapely", "json", "os", "re",
    }
)

#: Attributes of a frame or a column that are not themselves data.
NOT_DATA = frozenset(
    {
        "shape", "size", "ndim", "empty", "index", "columns", "dtypes", "dtype", "loc", "iloc",
        "at", "iat", "str", "dt", "cat", "crs", "T",
    }
)

#: Methods that return the column they are called on, transformed value by value.
ELEMENTWISE = frozenset(
    {
        "abs", "astype", "round", "rank", "fillna", "clip", "mul", "div", "truediv", "add",
        "sub", "pct_change", "diff", "shift", "cumsum", "cumprod", "to_numpy", "copy",
    }
)

#: Comparison methods, with the operator each stands for.
COMPARISON_METHODS = {
    "gt": ast.Gt, "ge": ast.GtE, "lt": ast.Lt, "le": ast.LtE, "eq": ast.Eq, "ne": ast.NotEq,
}

#: How each form reads in a message to the agent.
DESCRIPTIONS = {
    "fill": "fills missing values with {literal}",
    "sentinel": "treats {literal} as a missing-value code",
    "filter": "keeps or drops rows by comparing a column with {literal}",
    "clip": "clips values at {literal}",
}


@dataclass(frozen=True)
class Flag:
    """One missing-data or filtering decision made with a literal."""

    line: int
    end_line: int
    form: str
    text: str
    literal: str
    #: Where a named constant holding the literal was assigned, when it was one.
    constant_line: int | None = None

    @property
    def key(self) -> tuple[str, str]:
        """What identifies this decision across resubmissions, whatever line it moves to."""
        return (self.form, self.text)

    def describe(self) -> str:
        shown = self.text if len(self.text) <= 120 else self.text[:117] + "..."
        where = f"line {self.line}"
        if self.constant_line is not None:
            where += f" (constant assigned on line {self.constant_line})"
        what = DESCRIPTIONS[self.form].format(literal=self.literal)
        return f"{where}: `{shown}` {what}"


@dataclass
class Scan:
    """What a scan found: decisions left as literals, and those marked structural."""

    flagged: list[Flag] = field(default_factory=list)
    structural: list[tuple[Flag, str]] = field(default_factory=list)


@dataclass(frozen=True)
class _Literal:
    text: str
    value: float
    line: int | None = None


def scan(code: str) -> Scan:
    """Every missing-data or filtering literal in ``code``, split by whether it is marked.

    Code that does not parse yields nothing: running it will fail on its own, and that error is
    the one the agent needs to see first.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return Scan()

    finder = _Finder(_constants(tree))
    finder.frames = _frames(tree)
    finder.aliases = _aliases(tree, finder.frames)
    finder.visit(tree, exempt=False)
    reasons = _structural_comments(code)

    found = Scan()
    seen: set[tuple[str, str, int]] = set()
    for flag in sorted(finder.flags, key=lambda f: (f.line, f.form, f.text)):
        if (flag.form, flag.text, flag.line) in seen:
            continue
        seen.add((flag.form, flag.text, flag.line))
        lines = list(range(flag.line, flag.end_line + 1))
        if flag.constant_line is not None:
            lines.append(flag.constant_line)
        reason = next((reasons[n] for n in lines if reasons.get(n)), "")
        if reason:
            found.structural.append((flag, reason))
        else:
            found.flagged.append(flag)
    return found


def note_for(flags: list[Flag]) -> str:
    """The note that asks the agent to record each flagged decision as a choice.

    It goes with a successful result: the answer was saved and is the one the run delivers.
    """
    listed = "\n".join(f"    {flag.describe()}" for flag in flags)
    return (
        "Your result was saved and is the one the run will use. These lines decide how missing "
        f"or out-of-range data are treated with literal values that are not recorded choices:"
        f"\n{listed}\n\n"
        "Each of these could reasonably have been set differently, and a literal cannot be "
        "varied, so the run would report it as having no effect. Record each one with "
        "record_choice, giving the value you used as 'taken' and the reasonable alternatives "
        "(another fill, dropping the rows, a different threshold), read it in the code, for "
        "example `min_population = beacon_ws.choice('min_population', 0)`, and run the cell "
        "again. If a literal is structural rather than a decision, for example a code the "
        "publisher documents as meaning missing or a bound the quantity cannot cross, keep it "
        "and end that line with `# structural: <reason>`; the reason is written to the run's "
        "notes. Lines left as they are will be listed in the run's review."
    )


# -- the scan -------------------------------------------------------------------------------


class _Finder:
    """Walks the tree once, carrying whether the current node only checks the data."""

    def __init__(self, constants: dict[str, _Literal]) -> None:
        self.constants = constants
        self.aliases: set[str] = set()
        #: Names that hold a table, so ``table[key]`` with a variable key is still a column.
        self.frames: set[str] = set()
        self.flags: list[Flag] = []

    def visit(self, node: ast.AST, *, exempt: bool) -> None:
        if isinstance(node, ast.Assert):
            for child in ast.iter_child_nodes(node):
                self.visit(child, exempt=True)
            return
        if isinstance(node, (ast.If, ast.While)):
            self.visit(node.test, exempt=True)
            for child in [*node.body, *node.orelse]:
                self.visit(child, exempt=exempt)
            return
        if isinstance(node, ast.IfExp):
            # The test of a conditional expression picks a branch; it does not filter data.
            self.visit(node.test, exempt=True)
            self.visit(node.body, exempt=exempt)
            self.visit(node.orelse, exempt=exempt)
            return
        if isinstance(node, ast.Call) and _is_choice(node):
            return
        if isinstance(node, ast.JoinedStr) or (isinstance(node, ast.Call) and _is_print(node)):
            exempt = True
        if not exempt:
            if isinstance(node, ast.Compare):
                self._compare(node)
            elif isinstance(node, ast.Call):
                self._call(node)
        for child in ast.iter_child_nodes(node):
            self.visit(child, exempt=exempt)

    # -- forms ------------------------------------------------------------------------------

    def _compare(self, node: ast.Compare) -> None:
        literals: list[_Literal] = []
        operands = [node.left, *node.comparators]
        for op, left, right in zip(node.ops, operands, operands[1:]):
            if isinstance(op, (ast.Is, ast.IsNot, ast.In, ast.NotIn)):
                continue
            if self._is_column(left) and (number := self._number(right)) is not None:
                if not (_mentions_rank(left) and isinstance(op, (ast.Lt, ast.LtE))):
                    literals.append(number)
            elif self._is_column(right) and (number := self._number(left)) is not None:
                if not (_mentions_rank(right) and isinstance(op, (ast.Gt, ast.GtE))):
                    literals.append(number)
        if literals:
            self._flag(node, _form_for(literals), literals)

    def _call(self, node: ast.Call) -> None:
        for keyword in node.keywords:
            if keyword.arg == "na_values" and (codes := self._codes(keyword.value)):
                self._flag(node, "sentinel", codes)

        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        owner = func.value if isinstance(func, ast.Attribute) else None
        on_module = isinstance(owner, ast.Name) and owner.id in MODULES

        if name == "fillna" and not on_module:
            value = _argument(node, 0, "value")
            if value is not None and (literal := self._fill_value(value)) is not None:
                self._flag(node, "fill", [literal])
        elif name in {"where", "mask"} and not on_module:
            other = _argument(node, 1, "other")
            if other is not None and (literal := self._fill_value(other)) is not None:
                self._flag(node, "fill", [literal])
        elif name == "where" and on_module and len(node.args) == 3:
            condition, *branches = node.args
            if _tests_missing(condition):
                literals = [lit for b in branches if (lit := self._fill_value(b)) is not None]
                if literals:
                    self._flag(node, "fill", literals)
        elif name == "nan_to_num":
            fill = _argument(node, None, "nan")
            if fill is None:
                self._flag(node, "fill", [_Literal("0 (the default)", 0.0)])
            elif (literal := self._number(fill)) is not None:
                self._flag(node, "fill", [literal])
        elif name == "replace" and owner is not None and not _is_text(owner):
            self._replace(node)
        elif name == "isin" and owner is not None and self._is_column(owner):
            values = _argument(node, 0, "values")
            codes = [c for c in self._codes(values) if _is_sentinel(c.value)] if values else []
            if codes:
                self._flag(node, "sentinel", codes)
        elif name == "clip":
            if on_module:
                bounds = [_argument(node, 1, "a_min"), _argument(node, 2, "a_max")]
                bounds += [_argument(node, None, "min"), _argument(node, None, "max")]
            else:
                bounds = [_argument(node, 0, "lower"), _argument(node, 1, "upper")]
            literals = [lit for b in bounds if b is not None and (lit := self._number(b))]
            if literals:
                self._flag(node, "clip", literals)
        elif name in COMPARISON_METHODS and owner is not None and self._is_column(owner):
            other = _argument(node, 0, "other")
            literal = self._number(other) if other is not None else None
            if literal is not None and not (
                _mentions_rank(owner) and name in {"lt", "le"}
            ):
                self._flag(node, _form_for([literal]), [literal])
        elif (
            name == "between"
            and owner is not None
            and self._is_column(owner)
            and not _mentions_rank(owner)
        ):
            bounds = [_argument(node, 0, "left"), _argument(node, 1, "right")]
            literals = [lit for b in bounds if b is not None and (lit := self._number(b))]
            if literals:
                self._flag(node, "filter", literals)
        elif name == "query" and owner is not None and not on_module:
            expression = _argument(node, 0, "expr")
            if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
                literals = _query_literals(expression.value)
                if literals:
                    self._flag(node, _form_for(literals), literals)

    def _replace(self, node: ast.Call) -> None:
        target = _argument(node, 0, "to_replace")
        if target is None:
            return
        codes = self._codes(target)
        if codes:
            self._flag(node, "sentinel", codes)
            return
        value = _argument(node, 1, "value")
        if value is not None and _is_missing(value) and _is_literal(target):
            self._flag(node, "sentinel", [_Literal(ast.unparse(target), 0.0)])

    # -- what a node is ---------------------------------------------------------------------

    def _is_column(self, node: ast.AST) -> bool:
        """Whether ``node`` is data from a frame: a column, or a column transformed."""
        if isinstance(node, ast.Subscript):
            index = node.slice
            if _is_string(index) or (
                isinstance(index, ast.List) and index.elts and all(map(_is_string, index.elts))
            ):
                return True
            if (
                isinstance(index, ast.Tuple)
                and index.elts
                and isinstance(node.value, ast.Attribute)
                and node.value.attr in {"loc", "at"}
                and _is_string(index.elts[-1])
            ):
                return True
            if (
                isinstance(index, ast.Name)
                and isinstance(node.value, ast.Name)
                and node.value.id in self.frames
            ):
                return True
            return self._is_column(node.value)
        if isinstance(node, ast.Attribute):
            if node.attr in NOT_DATA:
                return False
            if isinstance(node.value, ast.Name):
                return node.value.id not in MODULES
            return self._is_column(node.value)
        if isinstance(node, ast.Name):
            return node.id in self.aliases
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = node.func.value
            if isinstance(owner, ast.Name) and owner.id in MODULES:
                return bool(node.args) and self._is_column(node.args[0])
            return node.func.attr in ELEMENTWISE and self._is_column(owner)
        if isinstance(node, ast.BinOp):
            return self._is_column(node.left) or self._is_column(node.right)
        if isinstance(node, ast.UnaryOp):
            return self._is_column(node.operand)
        return False

    def _number(self, node: ast.AST) -> _Literal | None:
        if isinstance(node, ast.Name):
            return self.constants.get(node.id)
        return _numeric(node)

    def _fill_value(self, node: ast.AST) -> _Literal | None:
        """A literal used as a fill: a number or a boolean, or a dict holding one.

        A text fill is not one. It labels a missing value ("unknown") rather than standing in
        for a quantity, so nothing computed from the data moves with it.
        """
        if (number := self._number(node)) is not None:
            return number
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return _Literal(repr(node.value), 0.0)
        if isinstance(node, ast.Dict) and any(
            v is not None and self._fill_value(v) is not None for v in node.values
        ):
            return _Literal(ast.unparse(node), 0.0)
        return None

    def _codes(self, node: ast.AST) -> list[_Literal]:
        """The numeric codes in a value to replace: a number, a collection, or a mapping."""
        if (number := self._number(node)) is not None:
            return [number]
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return [code for element in node.elts for code in self._codes(element)]
        if isinstance(node, ast.Dict):
            if all(k is not None and _is_string(k) for k in node.keys):
                return [code for value in node.values for code in self._codes(value)]
            return [code for key in node.keys if key is not None for code in self._codes(key)]
        return []

    def _flag(self, node: ast.AST, form: str, literals: list[_Literal]) -> None:
        constant_line = next((lit.line for lit in literals if lit.line is not None), None)
        self.flags.append(
            Flag(
                line=node.lineno,
                end_line=getattr(node, "end_lineno", None) or node.lineno,
                form=form,
                text=ast.unparse(node),
                literal=", ".join(lit.text for lit in literals),
                constant_line=constant_line,
            )
        )


# -- helpers --------------------------------------------------------------------------------


def _numeric(node: ast.AST) -> _Literal | None:
    """A number written in place: ``5``, ``0.25``, ``-999``."""
    if isinstance(node, ast.Constant) and _is_number(node.value):
        return _Literal(ast.unparse(node), float(node.value))
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and _is_number(node.operand.value)
    ):
        sign = -1.0 if isinstance(node.op, ast.USub) else 1.0
        return _Literal(ast.unparse(node), sign * float(node.operand.value))
    return None


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_string(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _is_text(node: ast.AST) -> bool:
    """A string, or a pandas ``.str`` accessor: ``replace`` there edits text, not values."""
    return _is_string(node) or (isinstance(node, ast.Attribute) and node.attr == "str")


def _is_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return node.value is not None
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return bool(node.elts) and all(_is_literal(e) for e in node.elts)
    return _numeric(node) is not None


def _is_sentinel(value: float) -> bool:
    """A negative code of one repeated digit, the way publishers write missing: -999."""
    if value >= 0 or value != int(value):
        return False
    digits = str(int(-value))
    return len(digits) >= 2 and len(set(digits)) == 1


def _form_for(literals: list[_Literal]) -> str:
    return "sentinel" if any(_is_sentinel(lit.value) for lit in literals) else "filter"


def _is_missing(node: ast.AST) -> bool:
    """``np.nan``, ``pd.NA``, ``math.nan``, ``None`` or ``float('nan')``."""
    if isinstance(node, ast.Constant):
        return node.value is None
    if isinstance(node, ast.Attribute):
        return node.attr in {"nan", "NaN", "NA", "NaT"}
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "float" and node.args:
        argument = node.args[0]
        return isinstance(argument, ast.Constant) and str(argument.value).strip().lower() == "nan"
    return False


def _tests_missing(node: ast.AST) -> bool:
    """Whether a condition asks which values are missing."""
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            func = child.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in {"isna", "isnull", "notna", "notnull", "isnan"}:
                return True
    return False


def _mentions_rank(node: ast.AST) -> bool:
    """Whether an expression is a rank, which compared with a number selects the top set."""
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and "rank" in str(child.value).lower():
            return True
        if isinstance(child, ast.Name) and "rank" in child.id.lower():
            return True
        if isinstance(child, ast.Attribute) and "rank" in child.attr.lower():
            return True
    return False


def _argument(node: ast.Call, position: int | None, keyword: str) -> ast.AST | None:
    for item in node.keywords:
        if item.arg == keyword:
            return item.value
    if position is not None and len(node.args) > position:
        return node.args[position]
    return None


def _is_choice(node: ast.Call) -> bool:
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    return name == "choice"


def _is_print(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id == "print"
    return isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and (
        func.value.id in {"logging", "logger", "log"}
    )


def _query_literals(expression: str) -> list[_Literal]:
    """Numbers compared with a column inside a ``DataFrame.query`` string."""
    cleaned = re.sub(r"`[^`]*`", "_column", expression)
    cleaned = re.sub(r"@\w+", "_variable", cleaned)
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return []
    literals: list[_Literal] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left, *node.comparators]
        for op, left, right in zip(node.ops, operands, operands[1:]):
            sides = ((left, right, (ast.Lt, ast.LtE)), (right, left, (ast.Gt, ast.GtE)))
            for column, other, top_set in sides:
                if not isinstance(column, ast.Name) or column.id == "_variable":
                    continue
                number = _numeric(other)
                if number is None:
                    continue
                if "rank" in column.id.lower() and isinstance(op, top_set):
                    continue
                literals.append(number)
    return literals


def _constants(tree: ast.Module) -> dict[str, _Literal]:
    """Names assigned exactly once, at the top of the code, to a number."""
    stores: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            stores[node.id] = stores.get(node.id, 0) + 1
    constants: dict[str, _Literal] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target, value = statement.targets[0], statement.value
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            target, value = statement.target, statement.value
        else:
            continue
        if not isinstance(target, ast.Name) or stores.get(target.id) != 1:
            continue
        number = _numeric(value)
        if number is not None:
            constants[target.id] = _Literal(
                f"{target.id} = {number.text}", number.value, statement.lineno
            )
    return constants


#: Calls that return a table, read from a file, the workspace or another table.
_TABLE_CALLS = frozenset(
    {
        "load", "load_result", "read_parquet", "read_csv", "read_file", "read_excel",
        "DataFrame", "GeoDataFrame", "merge", "join", "copy", "dropna", "query", "assign",
        "sort_values", "reset_index", "set_index", "to_crs", "sjoin", "concat", "dissolve",
    }
)


def _frames(tree: ast.Module) -> set[str]:
    """Names that hold a table: indexed by a column name, or bound to a call that makes one."""
    frames: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if _is_string(node.slice):
                frames.add(node.value.id)
        if (
            isinstance(node, ast.Attribute)
            and node.attr in {"loc", "iloc"}
            and isinstance(node.value, ast.Name)
        ):
            frames.add(node.value.id)
    assignments = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
    ]
    for assignment in assignments:
        value = assignment.value
        if isinstance(value, ast.Call):
            func = value.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in _TABLE_CALLS:
                frames.add(assignment.targets[0].id)
    return frames - MODULES


def _aliases(tree: ast.Module, frames: set[str] | None = None) -> set[str]:
    """Names bound to a column, so ``svi = frame['score']`` then ``svi >= 0`` is still seen."""
    finder = _Finder({})
    finder.frames = set(frames or ())
    assignments = sorted(
        (n for n in ast.walk(tree) if isinstance(n, ast.Assign) and len(n.targets) == 1),
        key=lambda n: (n.lineno, n.col_offset),
    )
    for assignment in assignments:
        target = assignment.targets[0]
        if isinstance(target, ast.Name) and finder._is_column(assignment.value):
            finder.aliases.add(target.id)
    return finder.aliases


def _structural_comments(code: str) -> dict[int, str]:
    """Line number to reason, for every ``# structural: <reason>`` comment."""
    reasons: dict[int, str] = {}
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type != tokenize.COMMENT:
                continue
            match = STRUCTURAL.search(token.string)
            if match:
                reasons[token.start[0]] = match.group(1).strip()
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return reasons
