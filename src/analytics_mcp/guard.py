"""SQL guardrail: only one read-only SELECT over allowed tables and functions (SPEC §3).

The query is parsed with sqlglot (Postgres dialect) and checked on the syntax tree, never
on the text, so comments, string literals and odd casing cannot hide anything. The SQL that
runs is regenerated from the checked tree and must pass the same checks again, unchanged,
so what Postgres executes is what was checked.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from analytics_mcp.seed import SCHEMA

logger = logging.getLogger(__name__)

ALLOWED_FUNCTIONS: frozenset[str] = frozenset(
    {
        # aggregates
        "count", "sum", "avg", "min", "max", "stddev", "percentile_cont", "percentile_disc",
        "mode", "string_agg", "array_agg", "bool_and", "bool_or",
        # dates (sqlglot reads now() as CURRENT_TIMESTAMP)
        "date_trunc", "date_part", "extract", "age", "make_date", "to_char", "now",
        "current_date", "current_timestamp", "generate_series",
        # maths
        "round", "floor", "ceil", "abs", "greatest", "least", "coalesce", "nullif", "ln",
        "power", "sqrt",
        # strings
        "lower", "upper", "length", "substring", "trim", "concat",
        # window functions
        "row_number", "rank", "dense_rank", "lag", "lead", "first_value", "last_value", "ntile",
    }
)  # fmt: skip

# Nodes sqlglot models as functions that are plain SQL syntax (casts are allowed).
_SYNTAX_NODES = (exp.Connector, exp.Case, exp.If, exp.Cast, exp.Exists, exp.Collate)

# Statements that write, change the schema, change settings or control transactions.
_FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter,
    exp.TruncateTable, exp.Grant, exp.Revoke, exp.Copy, exp.Set, exp.Command,
    exp.Transaction, exp.Commit, exp.Rollback, exp.Analyze, exp.Comment, exp.Use, exp.Pragma,
)  # fmt: skip

_LEADING_NAME = re.compile(r'\s*"?([A-Za-z_][A-Za-z0-9_$]*)')


@dataclass(frozen=True)
class GuardResult:
    ok: bool
    sql: str | None  # the SQL that will actually run (LIMIT max_rows + 1 applied), when ok
    reason: str | None  # plain-English reason, when not ok


class _Rejected(Exception):
    """Internal: carries the reason a query is rejected."""


def check_sql(sql: str, allowed_tables: frozenset[str], max_rows: int = 1000) -> GuardResult:
    """Accept one read-only SELECT (or set operation, optionally with WITH) that touches
    only `allowed_tables` and `ALLOWED_FUNCTIONS`, and cap its row count at max_rows + 1:
    one row more than is returned, so the database layer can tell the result was cut."""
    try:
        guarded = _guarded_sql(sql, allowed_tables, max_rows)
        # sqlglot copies a few tokens into its output as raw text (a string after
        # INTERVAL ... TO, for example), so the regenerated SQL could hold more than the
        # checked tree. The SQL that will run must pass the same checks and regenerate
        # unchanged.
        if _guarded_sql(guarded, allowed_tables, max_rows) != guarded:
            raise _Rejected("The query could not be checked reliably; rewrite it in plain SQL.")
    except _Rejected as rejection:
        logger.info("query rejected: %s", rejection)
        return GuardResult(ok=False, sql=None, reason=str(rejection))
    except Exception:  # fail closed: a query the guard cannot check does not run
        logger.exception("guard failed on a query")
        return GuardResult(ok=False, sql=None, reason="The query could not be checked.")
    return GuardResult(ok=True, sql=guarded, reason=None)


def _guarded_sql(sql: str, allowed_tables: frozenset[str], max_rows: int) -> str:
    """Check `sql` (raising _Rejected) and return it regenerated with the LIMIT applied."""
    tree = _parse_single_select(sql)
    _check_no_writes(tree)
    _check_tables(tree, allowed_tables)
    _check_functions(tree)
    _check_field_selections(tree)
    _check_types(tree)
    _cap_limit(tree, max_rows)
    return tree.sql(dialect="postgres", comments=False)


# --------------------------------------------------------------------------------------
# Statement shape
# --------------------------------------------------------------------------------------


def _parse_single_select(sql: str) -> exp.Expression:
    if not sql or not sql.strip():
        raise _Rejected("The query is empty.")
    try:
        parsed = sqlglot.parse(sql, read="postgres")
    except ParseError as exc:
        raise _Rejected(f"The SQL could not be parsed: {_parse_problem(exc)}.") from None
    except Exception:  # any tokenizer or parser failure means the query is not accepted
        raise _Rejected("The SQL could not be parsed.") from None
    statements = [s for s in parsed if s is not None and not isinstance(s, exp.Semicolon)]
    if not statements:
        raise _Rejected("The query is empty.")
    if len(statements) > 1:
        raise _Rejected(
            f"Only one statement is allowed per query; found {len(statements)} statements."
        )
    [tree] = statements
    if not isinstance(tree, exp.Select | exp.SetOperation):
        raise _Rejected(
            "Only read-only SELECT queries are allowed (optionally with WITH, UNION, "
            "INTERSECT or EXCEPT)."
        )
    return tree


def _parse_problem(exc: ParseError) -> str:
    if not exc.errors:
        return "invalid syntax"
    error = exc.errors[0]
    return f"{error.get('description')} at line {error.get('line')}, column {error.get('col')}"


def _check_no_writes(tree: exp.Expression) -> None:
    node = next(tree.find_all(*_FORBIDDEN_NODES), None)
    if node is not None:
        raise _Rejected(
            "Only read-only queries are allowed: data-modifying, DDL, settings and "
            f"transaction statements are not, even inside a WITH clause (found {node.key})."
        )
    if any(tree.find_all(exp.Into)):
        raise _Rejected("SELECT ... INTO is not allowed: it creates a table.")
    if any(tree.find_all(exp.Lock)):
        raise _Rejected("Row-locking clauses (FOR UPDATE / FOR SHARE) are not allowed.")


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------


def _check_tables(tree: exp.Expression, allowed_tables: frozenset[str]) -> None:
    for table in tree.find_all(exp.Table):
        if isinstance(table.this, exp.Func):  # a table function such as generate_series
            if table.args.get("db") or table.args.get("catalog"):
                raise _Rejected("Schema-qualified function names are not allowed.")
            continue
        _check_table(table, allowed_tables)


def _check_table(table: exp.Table, allowed_tables: frozenset[str]) -> None:
    if not isinstance(table.this, exp.Identifier):
        raise _Rejected(f"Unsupported table reference: {table.sql(dialect='postgres')}.")
    name = _identifier(table.this)
    if table.args.get("catalog") is not None:
        raise _Rejected(
            f"Table {table.sql(dialect='postgres')} names a database; only tables in schema "
            f"{SCHEMA} can be queried."
        )
    schema = table.args.get("db")
    if schema is not None:
        schema_name = _identifier(schema)
        if schema_name != SCHEMA:
            raise _Rejected(
                f"Schema {schema_name} is not allowed (table {name}); only tables in schema "
                f"{SCHEMA} can be queried."
            )
    elif name in _visible_cte_names(table):
        return
    if name not in allowed_tables:
        raise _Rejected(
            f"Table {name} is not available. Allowed tables: {', '.join(sorted(allowed_tables))}."
        )


def _visible_cte_names(node: exp.Expression) -> set[str]:
    """The CTE names an unqualified table reference at `node` can refer to, following
    Postgres scoping: a query sees its own WITH list; a CTE body sees only the CTEs before
    it, or all of them (itself included) under WITH RECURSIVE."""
    visible: set[str] = set()
    child, parent = node, node.parent
    while parent is not None:
        if isinstance(parent, exp.With):
            names = _cte_names(parent)
            if not parent.args.get("recursive"):
                names = names[: _position(parent.expressions, child)]
            visible.update(names)
        else:
            with_ = parent.args.get("with_")
            if isinstance(with_, exp.With) and child is not with_:
                visible.update(_cte_names(with_))
        child, parent = parent, parent.parent
    return visible


def _cte_names(with_: exp.With) -> list[str]:
    return [_identifier(cte.args["alias"].this) for cte in with_.expressions]


def _position(nodes: list[exp.Expression], node: exp.Expression) -> int:
    return next((i for i, candidate in enumerate(nodes) if candidate is node), len(nodes))


def _identifier(node: exp.Expression) -> str:
    """A name the way Postgres resolves it: unquoted names fold to lower case."""
    if isinstance(node, exp.Identifier) and node.quoted:
        return node.this
    return node.name.lower()


# --------------------------------------------------------------------------------------
# Functions
# --------------------------------------------------------------------------------------


def _check_functions(tree: exp.Expression) -> None:
    if any(tree.find_all(exp.Operator)):  # sqlglot keeps OPERATOR(...)'s contents as raw text
        raise _Rejected("OPERATOR(...) syntax is not allowed; write the operator itself.")
    for func in tree.find_all(exp.Func):
        if isinstance(func.parent, exp.Dot) and func is func.parent.expression:
            raise _Rejected(
                f"Schema-qualified function names are not allowed: {func.parent.sql('postgres')}."
            )
        name = _function_name(func)
        if name is not None and name not in ALLOWED_FUNCTIONS:
            raise _Rejected(
                f"Function {name} is not allowed. Allowed functions: "
                f"{', '.join(sorted(ALLOWED_FUNCTIONS))}, and casts."
            )


def _function_name(func: exp.Func) -> str | None:
    """The name of the function Postgres will call, or None when the node is SQL syntax.

    Functions sqlglot does not know keep the name as written; for the others it is the name
    sqlglot generates for Postgres (e.g. CURRENT_TIMESTAMP for now(), TO_CHAR for its
    internal TimeToStr). Nodes rendered as an operator (~, ->, COLLATE) are syntax.
    """
    if isinstance(func, exp.Anonymous):
        if isinstance(func.this, exp.Identifier):
            return _identifier(func.this)
        return func.name.lower()
    if isinstance(func, _SYNTAX_NODES):
        return None
    generated = func.sql(dialect="postgres")
    # "left <operator> right"; without the space, `corr(corr, x)` with a column named corr
    # would pass as an operator.
    if isinstance(func, exp.Binary) and generated.startswith(
        func.left.sql(dialect="postgres") + " "
    ):
        return None
    match = _LEADING_NAME.match(generated)
    return match.group(1).lower() if match else func.key


# --------------------------------------------------------------------------------------
# Field selection: Postgres's other function-call syntax
# --------------------------------------------------------------------------------------


def _check_field_selections(tree: exp.Expression) -> None:
    """Reject the field notation Postgres resolves as a function call: `(expr).f` means
    f(expr), and `g.f` for a function in FROM aliased g means f(g) unless f is one of its
    columns, so `(1.5::float8).pg_sleep` or `g.pg_advisory_lock` would call functions
    that are not allowed. (For a table, CTE or subquery, `t.f` can only reach functions
    that read the row itself, such as to_json, because the row is a composite value.)"""
    for dot in tree.find_all(exp.Dot):
        if isinstance(dot.expression, exp.Identifier) and not isinstance(dot.this, exp.Identifier):
            raise _Rejected(
                f"Field selection on an expression is not allowed: {dot.sql(dialect='postgres')} "
                "(Postgres runs it as a function call). Select the column directly."
            )
    outputs = _function_columns(tree)
    for column in tree.find_all(exp.Column):
        qualifier = column.args.get("table")
        if qualifier is None or not isinstance(column.this, exp.Identifier):
            continue
        columns = outputs.get(_identifier(qualifier))
        if columns is not None and _identifier(column.this) not in columns:
            raise _Rejected(
                f"{column.sql(dialect='postgres')} is not a column of the function in FROM "
                f"named {_identifier(qualifier)} (columns: {', '.join(sorted(columns))}); "
                "Postgres would run it as a function call."
            )


def _function_columns(tree: exp.Expression) -> dict[str, set[str]]:
    """Alias -> output column names of every function used as a table in FROM."""
    outputs: dict[str, set[str]] = {}
    for source in tree.find_all(exp.Table, exp.Lateral):
        if not isinstance(source.this, exp.Func):
            continue
        alias = source.args.get("alias")
        if alias is not None and alias.this is not None:
            name = _identifier(alias.this)
        else:  # Postgres names it after the function
            name = _function_name(source.this) or source.this.key
        if alias is not None and alias.columns:
            columns = {_identifier(c) for c in alias.columns}
        else:
            columns = {name, "ordinality"} if source.args.get("ordinality") else {name}
        outputs.setdefault(name, set()).update(columns)
    return outputs


# --------------------------------------------------------------------------------------
# Types
# --------------------------------------------------------------------------------------

# Casts to the object-identifier types (regclass, regrole, regproc, ...) look names up in
# the system catalogs, e.g. `16384::oid::regrole` reveals a role name.
_CATALOG_TYPE = re.compile(r'(?:.*\.)?"?reg[a-z]*"?(?:\[\])*', re.IGNORECASE)


def _check_types(tree: exp.Expression) -> None:
    for datatype in tree.find_all(exp.DataType):
        if _CATALOG_TYPE.fullmatch(datatype.sql(dialect="postgres")):
            raise _Rejected(
                f"Casts to the system catalog type {datatype.sql(dialect='postgres')} are not "
                "allowed: they read the system catalogs."
            )


# --------------------------------------------------------------------------------------
# Row limit
# --------------------------------------------------------------------------------------


def _cap_limit(tree: exp.Expression, max_rows: int) -> None:
    """Add LIMIT max_rows + 1, or lower an existing plain-integer LIMIT / FETCH FIRST to it."""
    cap = max_rows + 1
    current = tree.args.get("limit")
    if current is None:
        requested = cap
    elif isinstance(current, exp.Fetch):
        requested = _fetch_rows(current)
    else:
        requested = _integer(current.expression)
    tree.set("limit", exp.Limit(expression=exp.Literal.number(min(requested, cap))))


def _fetch_rows(fetch: exp.Fetch) -> int:
    options = fetch.args.get("limit_options")
    if options is not None and (options.args.get("percent") or options.args.get("with_ties")):
        raise _Rejected("FETCH ... PERCENT and WITH TIES are not supported; use LIMIT n.")
    count = fetch.args.get("count")
    return 1 if count is None else _integer(count)


def _integer(node: exp.Expression | None) -> int:
    if isinstance(node, exp.Literal) and node.is_int:
        return int(node.this)
    raise _Rejected("LIMIT must be a plain non-negative integer.")
