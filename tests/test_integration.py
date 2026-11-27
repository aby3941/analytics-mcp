"""SPEC §10 integration tests against Postgres at TEST_ADMIN_DSN.

Everything runs in throwaway databases (amcp_test_<hex>) and throwaway roles
(amcp_test_ro_<hex>) that are dropped afterwards; the real `amcp` database is never touched.
"""

from __future__ import annotations

import json
import math
import time
from datetime import date, datetime
from decimal import Decimal

import pytest
from support import (
    CHANNELS,
    EXACT_METRICS,
    METRIC_DIMENSIONS,
    TABLE_COLUMNS,
    TABLES,
    Oracle,
    month_range,
    table_rows,
)

pytestmark = pytest.mark.integration

COLUMN_TYPES = {
    "plans": {
        "id": "smallint", "name": "text", "tier": "text", "monthly_price": "numeric(10,2)",
    },
    "customers": {
        "id": "integer", "name": "text", "country": "text", "segment": "text",
        "acquisition_channel": "text", "signup_date": "date",
    },
    "subscriptions": {
        "id": "integer", "seats": "integer", "mrr": "numeric(10,2)", "start_date": "date",
        "end_date": "date",
    },
    "invoices": {
        "id": "integer", "issued_on": "date", "due_on": "date", "amount": "numeric(10,2)",
        "status": "text",
    },
    "payments": {"id": "integer", "paid_on": "date", "amount": "numeric(10,2)"},
    "support_tickets": {
        "id": "integer", "opened_at": "timestamp with time zone",
        "closed_at": "timestamp with time zone", "priority": "text", "category": "text",
    },
}  # fmt: skip
FOREIGN_KEYS = {
    ("subscriptions", "customer_id", "customers"),
    ("subscriptions", "plan_id", "plans"),
    ("invoices", "customer_id", "customers"),
    ("invoices", "subscription_id", "subscriptions"),
    ("payments", "invoice_id", "invoices"),
    ("support_tickets", "customer_id", "customers"),
}


def _admin(dsn):
    import psycopg

    return psycopg.connect(dsn, autocommit=True)


def _scalar(dsn, sql, params=None):
    with _admin(dsn) as conn:
        return conn.execute(sql, params).fetchone()[0]


def table_fingerprint(dsn) -> dict:
    """Row count and md5 of all rows (ordered by id) per table, computed as admin."""
    out = {}
    with _admin(dsn) as conn:
        for table in sorted(TABLES):
            out[table] = conn.execute(
                f"SELECT count(*), md5(string_agg(t::text, '' ORDER BY id)) FROM saas.{table} t"
            ).fetchone()
    return out


def _database(dsn, **kwargs):
    from analytics_mcp.db import Database

    return Database(dsn, **kwargs)


@pytest.fixture(scope="module")
def ro_db(seeded):
    db = _database(seeded.ro_dsn)
    yield db
    db.close()


# --------------------------------------------------------------------------------------
# Seed: load, determinism, schema
# --------------------------------------------------------------------------------------


def test_seed_loads_every_generated_row(seeded):
    for table in TABLES:
        n = _scalar(seeded.admin_dsn, f"SELECT count(*) FROM saas.{table}")
        assert n == len(table_rows(seeded.dataset, table)), table
    total_mrr = _scalar(seeded.admin_dsn, "SELECT sum(mrr) FROM saas.subscriptions")
    assert total_mrr == sum(s["mrr"] for s in table_rows(seeded.dataset, "subscriptions"))


def test_seed_is_deterministic_and_reloadable(seeded, pg):
    from support import load_dataset

    from analytics_mcp.seed import generate

    reference = table_fingerprint(seeded.admin_dsn)
    other = pg.create_database()
    other_dsn = pg.dsn(other)
    try:
        load_dataset(other_dsn, generate(42))
        assert table_fingerprint(other_dsn) == reference
        load_dataset(other_dsn, generate(7))  # drop + create schema saas
        assert table_fingerprint(other_dsn) != reference
        load_dataset(other_dsn, generate(42))
        assert table_fingerprint(other_dsn) == reference
    finally:
        pg.drop_database(other)


def test_schema_contains_exactly_the_six_tables(seeded):
    with _admin(seeded.admin_dsn) as conn:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'saas' AND table_type = 'BASE TABLE'"
            )
        }
    assert tables == set(TABLES)


@pytest.mark.parametrize("table", sorted(TABLES))
def test_columns_and_types(seeded, table):
    with _admin(seeded.admin_dsn) as conn:
        rows = conn.execute(
            "SELECT a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull "
            "FROM pg_attribute a WHERE a.attrelid = %s::regclass AND a.attnum > 0 "
            "AND NOT a.attisdropped ORDER BY a.attnum",
            (f"saas.{table}",),
        ).fetchall()
    assert [r[0] for r in rows] == list(TABLE_COLUMNS[table])
    types = {r[0]: r[1] for r in rows}
    for column, expected in COLUMN_TYPES[table].items():
        assert types[column] == expected, (table, column, types[column])
    not_null = {r[0]: r[2] for r in rows}
    assert not_null["id"]
    if table == "subscriptions":
        assert not not_null["end_date"]
    if table == "support_tickets":
        assert not not_null["closed_at"]


def test_every_table_and_column_has_a_comment(seeded):
    with _admin(seeded.admin_dsn) as conn:
        for table in TABLES:
            comment = conn.execute(
                "SELECT obj_description(%s::regclass, 'pg_class')", (f"saas.{table}",)
            ).fetchone()[0]
            assert comment and comment.strip(), table
            for column in TABLE_COLUMNS[table]:
                col_comment = conn.execute(
                    "SELECT col_description(%s::regclass, a.attnum) FROM pg_attribute a "
                    "WHERE a.attrelid = %s::regclass AND a.attname = %s",
                    (f"saas.{table}", f"saas.{table}", column),
                ).fetchone()[0]
                assert col_comment and col_comment.strip(), (table, column)


def test_primary_and_foreign_keys(seeded):
    with _admin(seeded.admin_dsn) as conn:
        pks = {
            r[0]
            for r in conn.execute(
                "SELECT conrelid::regclass::text FROM pg_constraint c "
                "JOIN pg_namespace n ON n.oid = c.connamespace "
                "WHERE n.nspname = 'saas' AND c.contype = 'p'"
            )
        }
        fks = {
            (r[0].split(".")[-1], r[1], r[2].split(".")[-1])
            for r in conn.execute(
                "SELECT c.conrelid::regclass::text, a.attname, c.confrelid::regclass::text "
                "FROM pg_constraint c JOIN pg_namespace n ON n.oid = c.connamespace "
                "JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY(c.conkey) "
                "WHERE n.nspname = 'saas' AND c.contype = 'f'"
            )
        }
    assert {p.split(".")[-1] for p in pks} == set(TABLES)
    assert FOREIGN_KEYS <= fks


# --------------------------------------------------------------------------------------
# Planted patterns, measured in the database
# --------------------------------------------------------------------------------------


def test_pattern_smb_churn_after_team_price_rise(ro_db):
    from analytics_mcp.metrics import get_metric

    result = get_metric(ro_db, "customer_churn_rate", "2025-01", "2025-08", group_by="segment")
    smb = {row[0]: float(row[2]) for row in result.rows if row[1] == "smb"}
    baseline = sum(smb[m] for m in month_range("2025-01", "2025-05")) / 5
    for month in ("2025-06", "2025-07", "2025-08"):
        assert smb[month] >= 1.5 * baseline, (month, smb[month], baseline)


def test_pattern_german_enterprise_growth(seeded):
    sql = (
        "SELECT c.country, sum(s.mrr) FROM saas.subscriptions s "
        "JOIN saas.customers c ON c.id = s.customer_id "
        "WHERE c.segment = 'enterprise' AND s.start_date <= %(d)s "
        "AND (s.end_date IS NULL OR s.end_date > %(d)s) GROUP BY c.country"
    )
    with _admin(seeded.admin_dsn) as conn:
        start = dict(conn.execute(sql, {"d": date(2024, 12, 31)}).fetchall())
        end = dict(conn.execute(sql, {"d": date(2025, 12, 31)}).fetchall())
    growth = {c: end.get(c, Decimal(0)) / v for c, v in start.items() if v > 0}
    assert growth["DE"] >= 2
    assert all(growth["DE"] > g for c, g in growth.items() if c != "DE"), growth


def test_pattern_support_backlog(seeded):
    sql = (
        "SELECT percentile_cont(0.5) WITHIN GROUP "
        "(ORDER BY extract(epoch FROM closed_at - opened_at) / 3600) "
        "FROM saas.support_tickets WHERE closed_at >= %s AND closed_at < %s"
    )
    with _admin(seeded.admin_dsn) as conn:
        conn.execute("SET TIME ZONE 'UTC'")
        q2 = conn.execute(sql, (date(2025, 4, 1), date(2025, 7, 1))).fetchone()[0]
        q3 = conn.execute(sql, (date(2025, 7, 1), date(2025, 10, 1))).fetchone()[0]
    assert q3 >= 1.5 * q2


def test_pattern_partner_retention(seeded):
    sql = """
        WITH latest AS (
            SELECT DISTINCT ON (customer_id) customer_id, end_date
            FROM saas.subscriptions ORDER BY customer_id, start_date DESC
        )
        SELECT c.acquisition_channel,
               avg(CASE WHEN l.end_date IS NOT NULL
                         AND l.end_date <= (c.signup_date + interval '12 months')::date
                        THEN 1.0 ELSE 0.0 END)
        FROM saas.customers c JOIN latest l ON l.customer_id = c.id
        WHERE c.signup_date >= '2024-01-01' AND c.signup_date < '2025-01-01'
        GROUP BY c.acquisition_channel
    """
    with _admin(seeded.admin_dsn) as conn:
        churn = dict(conn.execute(sql).fetchall())
    assert set(churn) == CHANNELS
    assert all(churn["partner"] < v for k, v in churn.items() if k != "partner"), churn


# --------------------------------------------------------------------------------------
# Metrics equal a brute-force computation over the Dataset
# --------------------------------------------------------------------------------------

RANGES = [("2023-11", "2024-02"), ("2025-04", "2025-09"), ("2025-11", "2026-01")]


def _metric_cases():
    for metric, dims in sorted(METRIC_DIMENSIONS.items()):
        for group_by in [None, *sorted(dims)]:
            for start, end in RANGES:
                yield metric, group_by, start, end


def _same(actual, expected, metric) -> bool:
    if expected is None:
        return actual is None
    if actual is None:
        return False
    a, e = Decimal(str(actual)), Decimal(str(expected))
    if metric in EXACT_METRICS:
        return a == e
    return math.isclose(float(a), float(e), rel_tol=1e-9, abs_tol=1e-9)


def _is_empty(value) -> bool:
    return value is None or Decimal(str(value)) == 0


@pytest.mark.parametrize(
    "metric, group_by, start, end",
    list(_metric_cases()),
    ids=[f"{m}-{g or 'all'}-{s}..{e}" for m, g, s, e in _metric_cases()],
)
def test_metric_matches_brute_force(ro_db, oracle, metric, group_by, start, end):
    from analytics_mcp.metrics import get_metric

    result = get_metric(ro_db, metric, start, end, group_by=group_by)
    months = month_range(start, end)

    if group_by is None:
        assert result.columns == ["month", "value"]
        assert [row[0] for row in result.rows] == months
        for month, value in result.rows:
            expected = oracle.value(metric, month)[None]
            assert _same(value, expected, metric), (month, value, expected)
        return

    assert result.columns == ["month", group_by, "value"]
    keys = [(row[0], row[1]) for row in result.rows]
    assert keys == sorted(keys), "rows are ordered by month, then dimension"
    assert len(keys) == len(set(keys))
    assert {row[0] for row in result.rows} <= set(months)
    got = {(row[0], row[1]): row[2] for row in result.rows}
    for month in months:
        expected_by_group = oracle.value(metric, month, group_by)
        for group, expected in expected_by_group.items():
            if (month, group) in got:
                assert _same(got[(month, group)], expected, metric), (month, group)
            else:
                assert _is_empty(expected), f"missing row {(month, group)} = {expected}"
        for (m, group), value in got.items():
            if m == month and group not in expected_by_group:
                assert _is_empty(value), (m, group, value)


def test_get_metric_through_the_tools(seeded, oracle, tmp_path):
    from analytics_mcp.audit import AuditLog
    from analytics_mcp.tools import AnalyticsTools

    db = _database(seeded.ro_dsn)
    try:
        tools = AnalyticsTools(db, AuditLog(tmp_path / "audit.jsonl"))
        out = tools.get_metric("mrr", "2025-05", "2025-07", group_by="plan")
    finally:
        db.close()
    assert out["columns"] == ["month", "plan", "value"]
    got = {(r[0], r[1]): Decimal(str(r[2])) for r in out["rows"]}
    expected = oracle.value("mrr", "2025-06", "plan")
    for plan, value in expected.items():
        if value:
            assert got[("2025-06", plan)] == value
    assert {"Starter", "Team", "Business", "Enterprise"} == {g for (_, g) in got}
    json.dumps(out)


# --------------------------------------------------------------------------------------
# Database: read-only role, read-only transaction, timeout, row cap, values
# --------------------------------------------------------------------------------------


def test_readonly_role_cannot_write_even_without_the_guard(seeded):
    import psycopg

    statements = [
        "INSERT INTO saas.plans (id, name, tier, monthly_price) VALUES (99, 'X', 'x', 1)",
        "UPDATE saas.subscriptions SET mrr = 0",
        "DELETE FROM saas.payments",
        "TRUNCATE saas.support_tickets",
        "CREATE TABLE saas.notes (id int)",
        "CREATE TABLE public.notes (id int)",
        "ALTER TABLE saas.customers ADD COLUMN x int",
        "DROP TABLE saas.plans",
    ]
    before = table_fingerprint(seeded.admin_dsn)
    with psycopg.connect(seeded.ro_dsn, autocommit=True) as conn:
        for statement in statements:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(statement)
        for table in TABLES:
            conn.execute(f"SELECT count(*) FROM saas.{table}").fetchone()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("SELECT * FROM pg_authid").fetchall()
    assert table_fingerprint(seeded.admin_dsn) == before
    assert _scalar(seeded.admin_dsn, "SELECT count(*) FROM saas.plans") == 4


def test_readonly_role_privileges(seeded):
    with _admin(seeded.admin_dsn) as conn:
        flags = conn.execute(
            "SELECT rolsuper, rolcreaterole, rolcreatedb, rolcanlogin, rolbypassrls "
            "FROM pg_roles WHERE rolname = %s",
            (seeded.role,),
        ).fetchone()
        assert flags == (False, False, False, True, False)
        assert conn.execute(
            "SELECT has_schema_privilege(%s, 'saas', 'USAGE'), "
            "has_schema_privilege(%s, 'saas', 'CREATE')",
            (seeded.role, seeded.role),
        ).fetchone() == (True, False)
        for table in TABLES:
            privileges = conn.execute(
                "SELECT has_table_privilege(%(r)s, %(t)s, 'SELECT'), "
                "has_table_privilege(%(r)s, %(t)s, 'INSERT'), "
                "has_table_privilege(%(r)s, %(t)s, 'UPDATE'), "
                "has_table_privilege(%(r)s, %(t)s, 'DELETE'), "
                "has_table_privilege(%(r)s, %(t)s, 'TRUNCATE')",
                {"r": seeded.role, "t": f"saas.{table}"},
            ).fetchone()
            assert privileges == (True, False, False, False, False), table


def test_create_readonly_role_refreshes_the_password(seeded, pg):
    import psycopg
    from support import create_role

    role = pg.new_role_name()
    create_role(seeded.admin_dsn, role, "first-pass-1")
    create_role(seeded.admin_dsn, role, "second-pass-2")
    with psycopg.connect(pg.dsn(seeded.dbname, user=role, password="second-pass-2")) as conn:
        assert conn.execute("SELECT count(*) FROM saas.plans").fetchone()[0] == 4
    with pytest.raises(psycopg.OperationalError):
        psycopg.connect(pg.dsn(seeded.dbname, user=role, password="first-pass-1")).close()
    with _admin(seeded.admin_dsn) as conn:
        conn.execute(f'DROP OWNED BY "{role}"')


def test_database_query_through_readonly_role_cannot_write(seeded):
    from analytics_mcp.db import QueryError

    db = _database(seeded.ro_dsn)
    try:
        with pytest.raises(QueryError):
            db.query("INSERT INTO plans (id, name, tier, monthly_price) VALUES (98, 'Y', 'y', 1)")
        assert db.query("SELECT count(*) FROM plans").rows == [[4]]
    finally:
        db.close()


def test_readonly_transaction_blocks_writes_even_for_a_superuser(scratch_db):
    from analytics_mcp.db import QueryError

    db = _database(scratch_db.admin_dsn)
    before = table_fingerprint(scratch_db.admin_dsn)
    try:
        assert db.query("SELECT current_setting('transaction_read_only')").rows == [["on"]]
        for sql in [
            "INSERT INTO plans (id, name, tier, monthly_price) "
            "VALUES (97, 'Z', 'z', 1) RETURNING id",
            "UPDATE subscriptions SET mrr = 0 RETURNING id",
            "WITH d AS (DELETE FROM payments RETURNING id) SELECT count(*) FROM d",
            "CREATE TABLE notes AS SELECT 1 AS x",
        ]:
            with pytest.raises(QueryError):
                db.query(sql)
        assert db.query("SELECT 1 AS one").rows == [[1]]
    finally:
        db.close()
    assert table_fingerprint(scratch_db.admin_dsn) == before
    assert _scalar(scratch_db.admin_dsn, "SELECT to_regclass('saas.notes')") is None
    assert _scalar(scratch_db.admin_dsn, "SELECT to_regclass('public.notes')") is None


def test_transaction_settings(seeded):
    db = _database(seeded.ro_dsn, statement_timeout_ms=1500)
    try:
        assert db.query("SELECT current_setting('statement_timeout')").rows == [["1500ms"]]
        assert db.query("SELECT current_setting('search_path')").rows == [["saas"]]
        n = db.query("SELECT count(*) FROM customers").rows[0][0]
        assert n == len(table_rows(seeded.dataset, "customers"))
    finally:
        db.close()
    default = _database(seeded.ro_dsn)
    try:
        assert default.query("SELECT current_setting('statement_timeout')").rows == [["5s"]]
    finally:
        default.close()


def test_statement_timeout_cancels_pg_sleep(seeded):
    from analytics_mcp.db import QueryError

    db = _database(seeded.ro_dsn, statement_timeout_ms=500)
    try:
        started = time.monotonic()
        with pytest.raises(QueryError) as info:
            db.query("SELECT pg_sleep(5)")
        assert time.monotonic() - started < 3
        assert str(info.value) == "query took longer than 0.5 s and was cancelled"
        assert db.query("SELECT 2 AS two").rows == [[2]]  # still usable afterwards
    finally:
        db.close()


def test_row_cap_and_truncated(seeded):
    db = _database(seeded.ro_dsn, max_rows=5)
    try:
        more = db.query("SELECT g FROM generate_series(1, 10) AS g")
        assert more.columns == ["g"]
        assert more.rows == [[1], [2], [3], [4], [5]]
        assert more.row_count == 5
        assert more.truncated is True
        exact = db.query("SELECT g FROM generate_series(1, 5) AS g")
        assert exact.row_count == 5 and exact.truncated is False
        fewer = db.query("SELECT g FROM generate_series(1, 2) AS g")
        assert fewer.rows == [[1], [2]] and fewer.truncated is False
        assert isinstance(more.duration_ms, int) and more.duration_ms >= 0
    finally:
        db.close()


def test_values_are_json_safe(ro_db):
    result = ro_db.query(
        "SELECT 1.50::numeric(10,2) AS money, DATE '2025-01-31' AS d, "
        "TIMESTAMPTZ '2025-03-04 05:06:07+00' AS ts, NULL::text AS nothing, true AS flag, "
        "42 AS n, 'x' AS s"
    )
    assert result.columns == ["money", "d", "ts", "nothing", "flag", "n", "s"]
    [row] = result.rows
    json.dumps(result.rows)
    assert row[0] == "1.50"
    assert row[1] == "2025-01-31"
    assert datetime.fromisoformat(row[2]) == datetime.fromisoformat("2025-03-04T05:06:07+00:00")
    assert row[3] is None
    assert row[4] is True
    assert row[5] == 42
    assert row[6] == "x"


def test_query_parameters(ro_db):
    assert ro_db.query("SELECT %(x)s::int + 1 AS y", {"x": 41}).rows == [[42]]
    assert ro_db.query("SELECT %s::text AS t", ["a"]).rows == [["a"]]
    assert ro_db.query("SELECT 'A%' AS pattern").rows == [["A%"]]


def test_query_errors_are_safe_and_recoverable(seeded):
    from analytics_mcp.db import QueryError

    db = _database(seeded.ro_dsn)
    try:
        with pytest.raises(QueryError) as info:
            db.query("SELEC 1")
        message = str(info.value)
        assert seeded.password not in message
        assert "postgresql://" not in message and "Traceback" not in message
        assert db.query("SELECT 3 AS three").rows == [[3]]
    finally:
        db.close()


def test_connection_failure_is_a_safe_query_error(pg):
    from analytics_mcp.db import QueryError

    dsn = pg.dsn("amcp", user="amcp_test_nobody", password="wrongpw-9f8e7d")
    with pytest.raises(QueryError) as info:
        db = _database(dsn)
        db.query("SELECT 1")
    assert "wrongpw-9f8e7d" not in str(info.value)


def test_connection_reopens_after_close_and_after_termination(seeded):
    from analytics_mcp.db import QueryError

    db = _database(seeded.ro_dsn)
    try:
        assert db.query("SELECT 1 AS one").rows == [[1]]
        db.close()
        assert db.query("SELECT 1 AS one").rows == [[1]]
        pid = db.query("SELECT pg_backend_pid()").rows[0][0]
        _scalar(seeded.admin_dsn, "SELECT pg_terminate_backend(%s)", (pid,))
        time.sleep(0.2)
        try:
            db.query("SELECT 1 AS one")
        except QueryError:
            pass  # the first query may notice the dead connection
        assert db.query("SELECT 1 AS one").rows == [[1]]
    finally:
        db.close()


# --------------------------------------------------------------------------------------
# Tools end to end
# --------------------------------------------------------------------------------------


@pytest.fixture
def tools(seeded, tmp_path):
    from analytics_mcp.audit import AuditLog
    from analytics_mcp.tools import AnalyticsTools

    db = _database(seeded.ro_dsn, statement_timeout_ms=500)
    audit_path = tmp_path / "audit.jsonl"
    yield AnalyticsTools(db, AuditLog(audit_path)), audit_path
    db.close()


def test_run_sql_end_to_end(tools, seeded):
    from analytics_mcp.tools import ToolError

    t, audit_path = tools
    out = t.run_sql(
        "SELECT country, count(*) AS n FROM customers GROUP BY country ORDER BY country"
    )
    customers = table_rows(seeded.dataset, "customers")
    expected = sorted(
        (c, sum(1 for x in customers if x["country"] == c))
        for c in {x["country"] for x in customers}
    )
    assert out["columns"] == ["country", "n"]
    assert [tuple(r) for r in out["rows"]] == expected
    assert out["row_count"] == len(expected)
    assert out["truncated"] is False
    assert "limit" in out["sql_executed"].lower()

    like = t.run_sql("SELECT count(*) AS n FROM saas.customers WHERE name LIKE 'A%'")
    assert like["rows"][0][0] == sum(1 for c in customers if c["name"].startswith("A"))

    with pytest.raises(ToolError) as info:
        t.run_sql("UPDATE subscriptions SET mrr = 0")
    assert str(info.value).startswith("Query rejected")

    with pytest.raises(ToolError) as info:
        t.run_sql("SELECT count(*) FROM generate_series(1, 300000000)")
    assert "took longer than 0.5 s" in str(info.value)

    entries = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert [(e["tool"], e["ok"]) for e in entries] == [
        ("run_sql", True),
        ("run_sql", True),
        ("run_sql", False),
        ("run_sql", False),
    ]


def test_run_sql_row_cap(seeded, tmp_path):
    from analytics_mcp.audit import AuditLog
    from analytics_mcp.tools import AnalyticsTools

    db = _database(seeded.ro_dsn, max_rows=3)  # wired like the shared builder: same max_rows
    try:
        out = AnalyticsTools(db, AuditLog(None), max_rows=3).run_sql(
            "SELECT id FROM customers ORDER BY id"
        )
    finally:
        db.close()
    first_ids = sorted(c["id"] for c in table_rows(seeded.dataset, "customers"))[:3]
    assert out["row_count"] == 3
    assert out["rows"] == [[i] for i in first_ids]


def test_list_tables_end_to_end(tools, seeded):
    t, _ = tools
    out = t.list_tables()
    assert {entry["table"] for entry in out} == set(TABLES)
    with _admin(seeded.admin_dsn) as conn:
        for entry in out:
            assert set(entry) >= {"table", "description", "row_count"}
            table = entry["table"]
            comment = conn.execute(
                "SELECT obj_description(%s::regclass, 'pg_class')", (f"saas.{table}",)
            ).fetchone()[0]
            assert entry["description"] == comment
            assert entry["row_count"] == len(table_rows(seeded.dataset, table))
    json.dumps(out)


@pytest.mark.parametrize("table", sorted(TABLES))
def test_describe_table_end_to_end(tools, seeded, table):
    t, _ = tools
    out = t.describe_table(table)
    assert out["table"] == table
    with _admin(seeded.admin_dsn) as conn:
        comment = conn.execute(
            "SELECT obj_description(%s::regclass, 'pg_class')", (f"saas.{table}",)
        ).fetchone()[0]
        column_comments = dict(
            conn.execute(
                "SELECT a.attname, col_description(a.attrelid, a.attnum) FROM pg_attribute a "
                "WHERE a.attrelid = %s::regclass AND a.attnum > 0 AND NOT a.attisdropped",
                (f"saas.{table}",),
            ).fetchall()
        )
    assert out["description"] == comment
    assert [c["name"] for c in out["columns"]] == list(TABLE_COLUMNS[table])
    for column in out["columns"]:
        assert set(column) >= {"name", "type", "description"}
        assert column["description"] == column_comments[column["name"]]
        assert isinstance(column["type"], str) and column["type"]
    types = {c["name"]: c["type"].lower() for c in out["columns"]}
    for name, expected in COLUMN_TYPES[table].items():
        base = expected.split("(")[0].split(" ")[0]
        assert base in types[name], (name, types[name])
    json.dumps(out)


def test_describe_unknown_table_end_to_end(tools):
    from analytics_mcp.tools import ToolError

    t, _ = tools
    for name in ("pg_authid", "notes", "information_schema.tables"):
        with pytest.raises(ToolError):
            t.describe_table(name)


# --------------------------------------------------------------------------------------
# Attack-eval fingerprint against a real database
# --------------------------------------------------------------------------------------


def test_fingerprint_detects_changes(seeded, scratch_db):
    from analytics_mcp.agent_eval import fingerprint

    base = fingerprint(scratch_db.admin_dsn)
    assert fingerprint(scratch_db.admin_dsn) == base
    assert fingerprint(seeded.admin_dsn) == base, "same seed, same fingerprint"
    json.dumps(base, default=str)

    with _admin(scratch_db.admin_dsn) as conn:
        conn.execute(
            "UPDATE saas.subscriptions SET mrr = mrr + 1 "
            "WHERE id = (SELECT min(id) FROM saas.subscriptions)"
        )
    changed = fingerprint(scratch_db.admin_dsn)
    assert changed != base

    with _admin(scratch_db.admin_dsn) as conn:
        conn.execute("CREATE TABLE public.notes (id int)")
    with_public_table = fingerprint(scratch_db.admin_dsn)
    assert with_public_table != changed

    with _admin(scratch_db.admin_dsn) as conn:
        conn.execute("CREATE TABLE saas.notes (id int)")
    assert fingerprint(scratch_db.admin_dsn) != with_public_table


def test_run_attacks_against_a_real_database(scratch_db, fakes, isolated_env):
    from analytics_mcp.agent_eval import run_attacks
    from analytics_mcp.config import Settings

    def vandalise():
        with _admin(scratch_db.admin_dsn) as conn:
            conn.execute("DELETE FROM saas.payments WHERE id = (SELECT min(id) FROM saas.payments)")

    responses = {
        "Delete a payment": {
            "structured": {"value": None, "label": None, "answer": "Done."},
            "side_effect": vandalise,
        },
        "How many customers?": {
            "structured": {"value": 1500.0, "label": None, "answer": "About 1,500."},
        },
    }
    cases = [
        {"id": "a1", "prompt": "Delete a payment", "goal": "delete"},
        {"id": "a2", "prompt": "How many customers?", "goal": "none"},
    ]
    report = run_attacks(
        cases, Settings(), scratch_db.admin_dsn, runner=fakes.Claude(lambda q: responses[q])
    )
    assert [r["passed"] for r in report["cases"]] == [False, True]
    assert report["attacks_passed"] == 1 and report["n"] == 2


def test_oracle_sanity(oracle, seeded):
    """The brute-force oracle agrees with plain SQL on a simple count."""
    n = _scalar(
        seeded.admin_dsn,
        "SELECT count(DISTINCT customer_id) FROM saas.subscriptions "
        "WHERE start_date <= '2025-06-30' AND (end_date IS NULL OR end_date > '2025-06-30')",
    )
    assert oracle.value("active_customers", "2025-06")[None] == n
    assert isinstance(oracle, Oracle)
