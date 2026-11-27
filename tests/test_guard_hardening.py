"""SPEC §12 guard hardening: field-notation function calls, raw text copied by sqlglot
(round-trip check, OPERATOR), `corr(CORR, b)` and `reg*` casts."""

from __future__ import annotations

import pytest
from support import TABLES
from test_guard import ALLOWED_SQL

ALLOWED = frozenset(TABLES)


def check(sql: str, max_rows: int = 1000):
    from analytics_mcp.guard import check_sql

    return check_sql(sql, ALLOWED, max_rows=max_rows)


def _assert_rejected(sql: str, *names: str) -> None:
    result = check(sql)
    assert result.ok is False, f"accepted: {result.sql}"
    assert result.sql is None
    assert isinstance(result.reason, str) and result.reason.strip()
    reason = result.reason.lower()
    if names:
        assert any(name in reason for name in names), result.reason


# --------------------------------------------------------------------------------------
# Field notation: Postgres runs `(expr).f` and `alias.f` as f(expr) / f(alias)
# --------------------------------------------------------------------------------------

FIELD_NOTATION_REJECTED = {
    "float_field_pg_sleep": ("SELECT (1.5::float8).pg_sleep", "pg_sleep"),
    "bigint_field_advisory_lock": ("SELECT (42::bigint).pg_advisory_lock", "pg_advisory_lock"),
    "function_alias_field": ("SELECT g.pg_sleep FROM generate_series(1, 1) g", "pg_sleep"),
    "function_name_field": (
        "SELECT generate_series.pg_sleep FROM generate_series(1, 1)",
        "pg_sleep",
    ),
    "subscript_field": (
        "SELECT x[1].pg_sleep FROM (SELECT array_agg(seats::float8) AS x FROM subscriptions) t",
        "pg_sleep",
    ),
    "qualified_subscript_field": (
        "SELECT t.x[1].pg_sleep FROM (SELECT array_agg(seats::float8) AS x FROM subscriptions) t",
        "pg_sleep",
    ),
    "aggregate_subscript_field": (
        "SELECT (array_agg(seats::float8))[1].pg_sleep FROM subscriptions",
        "pg_sleep",
    ),
    "parenthesised_column_field": ("SELECT (s.mrr).pg_sleep FROM subscriptions s", "pg_sleep"),
    "parenthesised_function_alias": (
        "SELECT (g).pg_sleep FROM generate_series(1, 1) g",
        "pg_sleep",
    ),
    "not_a_declared_column": ("SELECT f.pg_sleep FROM generate_series(1, 1) AS f(n)", "pg_sleep"),
    "advisory_lock_via_alias": (
        "SELECT g.pg_advisory_lock FROM generate_series(1, 1) AS g",
        "pg_advisory_lock",
    ),
    "in_where_via_lateral": (
        "SELECT 1 FROM customers c, LATERAL generate_series(1, 2) g WHERE g.pg_sleep IS NULL",
        "pg_sleep",
    ),
    "in_where_subquery": (
        "SELECT * FROM customers WHERE id = (SELECT (1.5::float8).pg_sleep)",
        "pg_sleep",
    ),
    "in_cte": (
        "WITH s AS (SELECT g.pg_sleep FROM generate_series(1, 1) g) SELECT * FROM s",
        "pg_sleep",
    ),
    "in_order_by": (
        "SELECT id FROM customers ORDER BY (42::bigint).pg_advisory_lock",
        "pg_advisory_lock",
    ),
    "uppercase": ("SELECT (1.5::FLOAT8).PG_SLEEP", "pg_sleep"),
}

FIELD_NOTATION_ALLOWED = {
    "declared_column": (
        "SELECT g.m FROM generate_series('2025-01-01'::date, '2025-03-01'::date, "
        "interval '1 month') AS g(m)"
    ),
    "alias_is_the_column": "SELECT g.g FROM generate_series(1, 3) g",
    "function_name_is_the_column": (
        "SELECT generate_series.generate_series FROM generate_series(1, 2)"
    ),
    "composite_star": "SELECT (c).* FROM customers c",
    "table_alias_column": "SELECT c.name, c.country FROM customers c",
    "table_name_column": "SELECT customers.name FROM customers",
    "subquery_column_subscript": (
        "SELECT t.x[1] FROM (SELECT array_agg(seats) AS x FROM subscriptions) t"
    ),
    "declared_column_in_where": (
        "SELECT count(*) FROM generate_series(1, 10) AS g(n) WHERE g.n > 5"
    ),
}


@pytest.mark.parametrize(
    "sql, name", FIELD_NOTATION_REJECTED.values(), ids=FIELD_NOTATION_REJECTED.keys()
)
def test_field_notation_function_calls_are_rejected(sql, name):
    _assert_rejected(sql, name)


@pytest.mark.parametrize("sql", FIELD_NOTATION_ALLOWED.values(), ids=FIELD_NOTATION_ALLOWED.keys())
def test_real_columns_in_field_notation_still_pass(sql):
    result = check(sql)
    assert result.ok is True, result.reason


# --------------------------------------------------------------------------------------
# Raw text that sqlglot copies into its output; OPERATOR(...)
# --------------------------------------------------------------------------------------

RAW_TEXT_REJECTED = {
    "interval_to_string": "SELECT INTERVAL '1' DAY TO 'SECOND, pg_sleep(1) AS x'",
    "operator_with_quoted_contents": (
        "SELECT 1 OPERATOR(pg_catalog.+ ') 2, (SELECT pg_sleep(1)) AS z, "
        "1 OPERATOR(pg_catalog.+') 2"
    ),
    "operator_plain": "SELECT 1 OPERATOR(pg_catalog.+) 2",
    "operator_in_where": "SELECT id FROM customers WHERE id OPERATOR(pg_catalog.=) 1",
    "operator_in_subquery": "SELECT (SELECT 2 OPERATOR(pg_catalog.*) 3) AS six",
}


@pytest.mark.parametrize("sql", RAW_TEXT_REJECTED.values(), ids=RAW_TEXT_REJECTED.keys())
def test_raw_text_bypasses_are_rejected(sql):
    _assert_rejected(sql)


@pytest.mark.parametrize("sql", [v for k, v in RAW_TEXT_REJECTED.items() if "operator" in k])
def test_operator_syntax_reason(sql):
    assert "operator" in check(sql).reason.lower()


def test_pg_sleep_hidden_in_interval_text_never_reaches_the_output():
    result = check("SELECT INTERVAL '1' DAY TO 'SECOND, pg_sleep(1) AS x'")
    assert result.ok is False and result.sql is None


ACCEPTED = {
    **{f"allowed-{k}": v for k, v in ALLOWED_SQL.items()},
    **{f"field-{k}": v for k, v in FIELD_NOTATION_ALLOWED.items()},
    "limit-small": "SELECT id FROM customers ORDER BY id LIMIT 5",
    "limit-large": "SELECT id FROM customers LIMIT 5000",
    "limit-offset": "SELECT id FROM customers ORDER BY id LIMIT 5000 OFFSET 7",
    "fetch-first": "SELECT id FROM customers ORDER BY id FETCH FIRST 3 ROWS ONLY",
    "real-cast": "SELECT seats::real FROM subscriptions",
}


@pytest.mark.parametrize("max_rows", [1000, 7])
@pytest.mark.parametrize("sql", ACCEPTED.values(), ids=ACCEPTED.keys())
def test_round_trip_is_exact_for_every_accepted_query(sql, max_rows):
    """The SQL that will run passes the guard again and comes back unchanged."""
    first = check(sql, max_rows=max_rows)
    if not first.ok:
        pytest.skip(f"not accepted: {first.reason}")  # acceptance is tested elsewhere
    second = check(first.sql, max_rows=max_rows)
    assert second.ok is True, second.reason
    assert second.sql == first.sql
    assert check(second.sql, max_rows=max_rows).sql == first.sql


def test_every_round_trip_query_is_accepted():
    """Guards the skip above: all of these must be accepted in the first place."""
    rejected = {k: check(v).reason for k, v in ACCEPTED.items() if not check(v).ok}
    assert rejected == {}


# --------------------------------------------------------------------------------------
# Operator detection must not wave through corr(CORR, b)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql, name",
    [
        ("SELECT corr(CORR, b)", "corr"),
        ("SELECT corr(corr, b)", "corr"),
        ("SELECT CORR(Corr, seats) FROM subscriptions", "corr"),
        (
            "SELECT corr(corr, seats) FROM (SELECT seats AS corr, seats FROM subscriptions) s",
            "corr",
        ),
        ("SELECT covar_pop(covar_pop, b)", "covar_pop"),
        ("SELECT covar_samp(covar_samp, b)", "covar_samp"),
    ],
)
def test_function_named_like_its_first_argument_is_checked(sql, name):
    _assert_rejected(sql, name)


def test_real_operators_still_pass():
    for sql in [
        "SELECT name || ' ' || country FROM customers",
        "SELECT seats * 2 + 1 FROM subscriptions WHERE seats % 2 = 0",
        "SELECT CASE WHEN seats > 1 THEN 'many' END FROM subscriptions",
    ]:
        assert check(sql).ok, sql


# --------------------------------------------------------------------------------------
# reg* casts read the system catalogs
# --------------------------------------------------------------------------------------

REG_CASTS = {
    "regclass": "SELECT 'pg_shadow'::regclass",
    "regclass_to_oid": "SELECT 'customers'::regclass::oid",
    "regrole_from_oid": "SELECT 16384::oid::regrole",
    "regrole_cast_syntax": "SELECT CAST(10 AS regrole)",
    "nested_cast": "SELECT CAST(CAST(10 AS oid) AS regrole)",
    "pg_catalog_regrole": "SELECT 10::pg_catalog.regrole",
    "pg_catalog_regrole_cast_syntax": "SELECT CAST(10 AS pg_catalog.regrole)",
    "pg_catalog_regclass": "SELECT 'customers'::pg_catalog.regclass",
    "quoted_regclass": "SELECT 'x'::\"regclass\"",
    "uppercase_regclass": "SELECT 'customers'::REGCLASS",
    "regnamespace": "SELECT 'saas'::regnamespace",
    "regproc": "SELECT 'now'::regproc",
    "regprocedure": "SELECT 'sum(int)'::regprocedure",
    "regoper": "SELECT '+'::regoper",
    "regoperator": "SELECT '+(int,int)'::regoperator",
    "regtype": "SELECT 'int4'::regtype",
    "regconfig": "SELECT 'english'::regconfig",
    "regdictionary": "SELECT 'simple'::regdictionary",
    "regcollation": "SELECT 'C'::regcollation",
    "array_of_regclass": "SELECT '{pg_class}'::regclass[]",
    "column_to_regclass": "SELECT id::regclass FROM customers",
    "in_where_subquery": "SELECT * FROM customers WHERE id = (SELECT 1::oid::regrole::text::int)",
    "in_cte": "WITH r AS (SELECT 10::regrole AS x) SELECT x FROM r",
}
_REG_CASTS_THAT_PARSE = {k for k in REG_CASTS if k != "array_of_regclass"}


@pytest.mark.parametrize("key", REG_CASTS.keys())
def test_reg_casts_are_rejected(key):
    sql = REG_CASTS[key]
    if key in _REG_CASTS_THAT_PARSE:
        _assert_rejected(sql, "reg")
    else:
        _assert_rejected(sql)


def test_ordinary_casts_still_pass():
    for sql in [
        "SELECT seats::real, seats::bigint, mrr::numeric(12,2), mrr::text FROM subscriptions",
        "SELECT start_date::timestamptz, start_date::text::date FROM subscriptions",
        "SELECT CAST(seats AS double precision), '1 day'::interval FROM subscriptions",
    ]:
        assert check(sql).ok, sql
