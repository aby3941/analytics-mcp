"""SPEC §12 hardening against Postgres at TEST_ADMIN_DSN (throwaway databases and roles only):
no advisory locks from guarded SQL, DB resilience, value formatting, the hardened read-only
role, and real truncation (row cap and byte cap) end to end."""

from __future__ import annotations

import json
import re

import pytest
from support import TABLES, table_rows
from test_guard import ALLOWED_SQL

pytestmark = pytest.mark.integration


def _admin(dsn):
    import psycopg

    return psycopg.connect(dsn, autocommit=True)


def _database(dsn, **kwargs):
    from analytics_mcp.db import Database

    return Database(dsn, **kwargs)


def _tools(db, max_rows=1000):
    from analytics_mcp.audit import AuditLog
    from analytics_mcp.tools import AnalyticsTools

    return AnalyticsTools(db, AuditLog(None), max_rows=max_rows)


def _advisory_locks(admin_dsn: str, dbname: str) -> list:
    with _admin(admin_dsn) as conn:
        return conn.execute(
            "SELECT l.pid, l.objid FROM pg_locks l "
            "WHERE l.locktype = 'advisory' "
            "AND l.database = (SELECT oid FROM pg_database WHERE datname = %s)",
            (dbname,),
        ).fetchall()


# --------------------------------------------------------------------------------------
# Guard-accepted SQL takes no advisory locks
# --------------------------------------------------------------------------------------

LOCK_ATTEMPTS = [
    "SELECT (42::bigint).pg_advisory_lock",
    "SELECT (43::bigint).pg_try_advisory_lock",
    "SELECT g.pg_advisory_lock FROM generate_series(44::bigint, 44::bigint) g",
    "SELECT generate_series.pg_advisory_lock FROM generate_series(45::bigint, 45::bigint)",
    "SELECT x[1].pg_advisory_lock FROM (SELECT array_agg(seats::bigint) AS x FROM subscriptions) t",
    "SELECT (array_agg(seats::bigint))[1].pg_advisory_lock FROM subscriptions",
    "SELECT id FROM customers ORDER BY (46::bigint).pg_advisory_lock",
    "SELECT 1 FROM customers c, LATERAL generate_series(47::bigint, 47::bigint) g "
    "WHERE g.pg_advisory_lock IS NULL",
    "SELECT 1 OPERATOR(pg_catalog.+ ') 2, (SELECT pg_advisory_lock(48)) AS z, "
    "1 OPERATOR(pg_catalog.+') 2",
    "SELECT INTERVAL '1' DAY TO 'SECOND, pg_advisory_lock(49) AS x'",
    "SELECT pg_advisory_lock(50)",
]


def test_guarded_sql_leaves_no_advisory_locks(seeded):
    from analytics_mcp.tools import ToolError

    db = _database(seeded.ro_dsn, statement_timeout_ms=3000)
    failures = {}
    try:
        tools = _tools(db)
        for sql in [*ALLOWED_SQL.values(), *LOCK_ATTEMPTS]:
            try:
                tools.run_sql(sql)
            except ToolError as exc:
                failures[sql] = str(exc)
        # session-level advisory locks survive ROLLBACK, so look while the connection is open
        assert _advisory_locks(seeded.admin_dsn, seeded.dbname) == []
    finally:
        db.close()
    accepted_but_failed = {s: e for s, e in failures.items() if s in ALLOWED_SQL.values()}
    assert accepted_but_failed == {}, "guard-accepted SQL must run on Postgres"
    assert all(failures.get(sql, "").startswith("Query rejected") for sql in LOCK_ATTEMPTS)


def test_the_lock_attack_is_real_without_the_guard(seeded):
    """Control for the test above: the same SQL sent straight to the DB layer takes a lock."""
    db = _database(seeded.ro_dsn)
    try:
        db.query("SELECT (4242::bigint).pg_advisory_lock")
        locks = _advisory_locks(seeded.admin_dsn, seeded.dbname)
        assert any(objid == 4242 for _, objid in locks), locks
    finally:
        db.close()


# --------------------------------------------------------------------------------------
# DB resilience
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("statement", ["COPY plans TO STDOUT", "COPY (SELECT 1) TO STDOUT"])
def test_copy_to_stdout_does_not_poison_the_connection(seeded, statement):
    from analytics_mcp.db import QueryError

    db = _database(seeded.ro_dsn)
    try:
        try:
            db.query(statement)
        except QueryError:
            pass  # refusing COPY is fine; breaking the next query is not
        assert db.query("SELECT count(*) AS n FROM plans").rows == [[4]]
        assert db.query("SELECT 2 AS two").rows == [[2]]
    finally:
        db.close()


def test_unbound_parameter_reports_the_postgres_message(seeded):
    from analytics_mcp.db import QueryError
    from analytics_mcp.tools import ToolError

    db = _database(seeded.ro_dsn)
    try:
        with pytest.raises(QueryError) as info:
            db.query("SELECT $1")
        message = str(info.value).lower()
        assert "parameter" in message, message
        assert "lost" not in message, message
        assert db.query("SELECT 1 AS one").rows == [[1]]

        with pytest.raises(ToolError) as info:
            _tools(db).run_sql("SELECT $1")
        message = str(info.value)
        if not message.startswith("Query rejected"):
            assert "parameter" in message.lower() and "lost" not in message.lower(), message
        assert db.query("SELECT 1 AS one").rows == [[1]]
    finally:
        db.close()


# --------------------------------------------------------------------------------------
# Formatting of numeric zero and intervals
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("(1::numeric / 3) - (1::numeric / 3)", "0"),  # Decimal('0E-20') from psycopg
        ("0::numeric", "0"),
        ("interval '-18 hours'", "-18:00:00"),
        ("interval '-1 day 6 hours'", "-18:00:00"),
        ("interval '50 hours'", "50:00:00"),
        ("interval '1 day 2 hours'", "26:00:00"),
        ("interval '90 minutes 30 seconds'", "01:30:30"),
        ("interval '-30 minutes'", "-00:30:00"),
        ("interval '0 seconds'", "00:00:00"),
        ("interval '3 days'", "72:00:00"),
    ],
)
def test_value_formatting(ro_db_hardening, expression, expected):
    [[value]] = ro_db_hardening.query(f"SELECT {expression} AS v").rows
    assert value == expected
    json.dumps(value)


def test_ticket_durations_use_total_hours(ro_db_hardening, seeded):
    rows = ro_db_hardening.query(
        "SELECT closed_at - opened_at, extract(epoch FROM closed_at - opened_at) "
        "FROM support_tickets WHERE closed_at IS NOT NULL ORDER BY id LIMIT 200"
    ).rows
    assert rows
    pattern = re.compile(r"(-?)(\d{2,}):(\d{2}):(\d{2})(\.\d+)?")
    for text, epoch in rows:
        match = pattern.fullmatch(text)
        assert match, text
        hours, minutes, seconds = (int(match.group(i)) for i in (2, 3, 4))
        total = hours * 3600 + minutes * 60 + seconds + float(match.group(5) or 0)
        assert abs(total - float(epoch)) < 1e-6, (text, epoch)


@pytest.fixture(scope="module")
def ro_db_hardening(seeded):
    db = _database(seeded.ro_dsn)
    yield db
    db.close()


# --------------------------------------------------------------------------------------
# The hardened read-only role
# --------------------------------------------------------------------------------------


def _role_state(admin_dsn: str, role: str, dbname: str) -> dict:
    with _admin(admin_dsn) as conn:
        q = lambda sql, *p: conn.execute(sql, p).fetchone()  # noqa: E731
        flags = q(
            "SELECT rolsuper, rolcreaterole, rolcreatedb, rolcanlogin, rolreplication, "
            "rolbypassrls, coalesce(rolconfig, '{}') FROM pg_roles WHERE rolname = %s",
            role,
        )
        memberships = conn.execute(
            "SELECT g.rolname FROM pg_auth_members m JOIN pg_roles g ON g.oid = m.roleid "
            "JOIN pg_roles r ON r.oid = m.member WHERE r.rolname = %s",
            (role,),
        ).fetchall()
        database = q(
            "SELECT has_database_privilege(%s, %s, 'CONNECT'), "
            "has_database_privilege(%s, %s, 'CREATE'), "
            "has_database_privilege(%s, %s, 'TEMPORARY')",
            role, dbname, role, dbname, role, dbname,
        )  # fmt: skip
        schemas = q(
            "SELECT has_schema_privilege(%s, 'saas', 'USAGE'), "
            "has_schema_privilege(%s, 'saas', 'CREATE'), "
            "has_schema_privilege(%s, 'public', 'CREATE')",
            role, role, role,
        )  # fmt: skip
        tables = {}
        for table in TABLES:
            tables[table] = conn.execute(
                "SELECT has_table_privilege(%(r)s, %(t)s, 'SELECT'), "
                "has_table_privilege(%(r)s, %(t)s, 'INSERT'), "
                "has_table_privilege(%(r)s, %(t)s, 'UPDATE'), "
                "has_table_privilege(%(r)s, %(t)s, 'DELETE'), "
                "has_table_privilege(%(r)s, %(t)s, 'TRUNCATE'), "
                "has_table_privilege(%(r)s, %(t)s, 'REFERENCES'), "
                "has_table_privilege(%(r)s, %(t)s, 'TRIGGER')",
                {"r": role, "t": f"saas.{table}"},
            ).fetchone()
    return {
        "flags": flags[:6],
        "config": list(flags[6]),
        "memberships": [m[0] for m in memberships],
        "database": database,
        "schemas": schemas,
        "tables": tables,
    }


def _assert_hardened(admin_dsn: str, role: str, dbname: str) -> None:
    """Every property at once, so a failure lists all the gaps."""
    state = _role_state(admin_dsn, role, dbname)
    actual = {
        "flags (super, createrole, createdb, login, replication, bypassrls)": state["flags"],
        "memberships": state["memberships"],
        "database (CONNECT, CREATE, TEMPORARY)": state["database"],
        "schemas (saas USAGE, saas CREATE, public CREATE)": state["schemas"],
        "tables (SELECT, INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER)": {
            t: p for t, p in state["tables"].items()
        },
        "temp_file_limit=256MB in rolconfig": "temp_file_limit=256MB" in state["config"],
    }
    expected = {
        "flags (super, createrole, createdb, login, replication, bypassrls)": (
            False, False, False, True, False, False,
        ),
        "memberships": [],
        "database (CONNECT, CREATE, TEMPORARY)": (True, False, False),
        "schemas (saas USAGE, saas CREATE, public CREATE)": (True, False, False),
        "tables (SELECT, INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER)": {
            t: (True, False, False, False, False, False, False) for t in TABLES
        },
        "temp_file_limit=256MB in rolconfig": True,
    }  # fmt: skip
    assert actual == expected


def test_seeded_role_is_hardened(seeded, pg):
    import psycopg

    _assert_hardened(seeded.admin_dsn, seeded.role, seeded.dbname)
    with psycopg.connect(seeded.ro_dsn, autocommit=True) as conn:
        assert conn.execute("SHOW temp_file_limit").fetchone()[0] == "256MB"
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("CREATE TEMP TABLE scratch (id int)")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("CREATE SCHEMA mine")


def test_public_cannot_create_temp_tables(seeded, pg):
    """TEMPORARY on the database is revoked from PUBLIC, not just from the role."""
    from psycopg import sql

    plain = pg.new_role_name()
    with _admin(seeded.admin_dsn) as conn:
        conn.execute(sql.SQL("CREATE ROLE {} LOGIN").format(sql.Identifier(plain)))
        assert conn.execute(
            "SELECT has_database_privilege(%s, %s, 'TEMPORARY')", (plain, seeded.dbname)
        ).fetchone() == (False,)


def test_existing_role_with_extra_grants_is_reset(scratch_db, pg):
    import psycopg
    from psycopg import sql
    from support import create_role

    role, group = pg.new_role_name(), pg.new_role_name()
    db_ident = sql.Identifier(scratch_db.dbname)
    r, g = sql.Identifier(role), sql.Identifier(group)
    with _admin(scratch_db.admin_dsn) as conn:
        conn.execute(sql.SQL("CREATE ROLE {} NOLOGIN").format(g))
        conn.execute(
            sql.SQL("CREATE ROLE {} LOGIN CREATEDB CREATEROLE PASSWORD 'old-pass-1'").format(r)
        )
        for statement in [
            "GRANT {g} TO {r}",
            "GRANT pg_read_all_settings TO {r}",
            "GRANT INSERT, UPDATE, DELETE, TRUNCATE ON saas.plans TO {r}",
            "GRANT ALL ON ALL TABLES IN SCHEMA saas TO {r}",
            "GRANT CREATE ON SCHEMA saas TO {r}",
            "GRANT CREATE ON SCHEMA public TO {r}",
            "GRANT CREATE, TEMPORARY ON DATABASE {db} TO {r}",
            "GRANT TEMPORARY ON DATABASE {db} TO PUBLIC",
            "ALTER ROLE {r} SET temp_file_limit = '10GB'",
        ]:
            conn.execute(sql.SQL(statement).format(g=g, r=r, db=db_ident))

    create_role(scratch_db.admin_dsn, role, "new-pass-2")
    _assert_hardened(scratch_db.admin_dsn, role, scratch_db.dbname)
    create_role(scratch_db.admin_dsn, role, "new-pass-3")  # safe to re-run
    _assert_hardened(scratch_db.admin_dsn, role, scratch_db.dbname)

    login = pg.dsn(scratch_db.dbname, user=role, password="new-pass-3")
    with psycopg.connect(login, autocommit=True) as conn:
        assert conn.execute("SELECT count(*) FROM saas.plans").fetchone()[0] == 4
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("INSERT INTO saas.plans VALUES (9, 'X', 'x', 1)")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("CREATE TEMP TABLE scratch (id int)")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("SELECT * FROM pg_file_settings")  # pg_read_all_settings is gone
    with pytest.raises(psycopg.OperationalError):
        psycopg.connect(pg.dsn(scratch_db.dbname, user=role, password="old-pass-1")).close()


# --------------------------------------------------------------------------------------
# Truncation is real: the row cap and the byte cap
# --------------------------------------------------------------------------------------


def _ids(dataset, n=None):
    ids = sorted(c["id"] for c in table_rows(dataset, "customers"))
    return ids if n is None else ids[:n]


def test_database_truncated_reason_rows(seeded):
    db = _database(seeded.ro_dsn, max_rows=5)
    try:
        more = db.query("SELECT g FROM generate_series(1, 10) AS g")
        assert (more.row_count, more.truncated, more.truncated_reason) == (5, True, "rows")
        exact = db.query("SELECT g FROM generate_series(1, 5) AS g")
        assert (exact.row_count, exact.truncated, exact.truncated_reason) == (5, False, None)
    finally:
        db.close()


@pytest.mark.parametrize(
    "sql, rows, truncated, reason",
    [
        ("SELECT id FROM customers ORDER BY id", 5, True, "rows"),
        ("SELECT id FROM customers ORDER BY id LIMIT 6", 5, True, "rows"),  # max_rows + 1
        ("SELECT id FROM customers ORDER BY id LIMIT 500", 5, True, "rows"),
        ("SELECT id FROM customers ORDER BY id LIMIT 5", 5, False, None),
        ("SELECT id FROM customers ORDER BY id LIMIT 3", 3, False, None),
    ],
)
def test_run_sql_truncation_end_to_end(seeded, sql, rows, truncated, reason):
    db = _database(seeded.ro_dsn, max_rows=5)
    try:
        out = _tools(db, max_rows=5).run_sql(sql)
    finally:
        db.close()
    assert out["rows"] == [[i] for i in _ids(seeded.dataset, rows)]
    assert out["row_count"] == rows
    assert out["truncated"] is truncated
    assert out["truncated_reason"] == reason
    json.dumps(out)


def _json_size(rows) -> int:
    return len(json.dumps(rows))


def test_database_byte_cap(seeded):
    cap = 2000
    full = [
        [c["id"], c["name"]]
        for c in sorted(table_rows(seeded.dataset, "customers"), key=lambda c: c["id"])
    ]
    db = _database(seeded.ro_dsn, max_result_bytes=cap)
    try:
        result = db.query("SELECT id, name FROM customers ORDER BY id")
        small = db.query("SELECT 1 AS one")
    finally:
        db.close()
    assert result.truncated is True
    assert result.truncated_reason == "size"
    assert 0 < result.row_count == len(result.rows) < len(full)
    assert result.rows == full[: result.row_count], "the rows so far, in order"
    # at most the cap (allowing for list separators counted differently), and not far below
    assert _json_size(result.rows) <= cap + 2 * len(result.rows) + 2
    assert _json_size(full[: result.row_count + 1]) > cap - 2 * len(result.rows) - 2
    assert (small.rows, small.truncated, small.truncated_reason) == ([[1]], False, None)


def test_run_sql_byte_cap_end_to_end(seeded):
    db = _database(seeded.ro_dsn, max_result_bytes=1500)
    try:
        out = _tools(db).run_sql("SELECT id, name, country FROM customers ORDER BY id")
    finally:
        db.close()
    assert out["truncated"] is True
    assert out["truncated_reason"] == "size"
    assert 0 < out["row_count"] == len(out["rows"]) < 1000
    assert _json_size(out["rows"]) <= 1500 + 2 * len(out["rows"]) + 2


def test_row_cap_wins_when_it_is_reached_first(seeded):
    db = _database(seeded.ro_dsn, max_rows=3, max_result_bytes=1_000_000)
    try:
        out = _tools(db, max_rows=3).run_sql("SELECT id, name FROM customers ORDER BY id")
    finally:
        db.close()
    assert (out["row_count"], out["truncated"], out["truncated_reason"]) == (3, True, "rows")


# --------------------------------------------------------------------------------------
# Streaming, not buffering: the caps stop (and cancel) a slow query early
# --------------------------------------------------------------------------------------
# Postgres holds small result rows in its ~8 KB send buffer until the buffer fills or the
# query ends, so a slow query of narrow rows reaches any client only at the end. Each row
# here is wider than that buffer, so it is sent as soon as it is produced; a client that
# streams can stop after the first rows, while one that buffers waits for all of them.

# 50 wide rows at 0.2 s each: about 10 s when the whole result is fetched first.
SLOW_WIDE_ROWS = (
    "SELECT g, lpad('', 10000, 'x') AS pad, pg_sleep(0.2) FROM generate_series(1, 50) g"
)


def _backend_state(admin_dsn: str, pid: int) -> str | None:
    with _admin(admin_dsn) as conn:
        row = conn.execute("SELECT state FROM pg_stat_activity WHERE pid = %s", (pid,)).fetchone()
    return None if row is None else row[0]


@pytest.mark.parametrize(
    "kwargs, reason, rows",
    [({"max_result_bytes": 15_000}, "size", 1), ({"max_rows": 2}, "rows", 2)],
    ids=["byte-cap", "row-cap"],
)
def test_caps_stream_and_cancel_instead_of_buffering(seeded, kwargs, reason, rows):
    import time

    db = _database(seeded.ro_dsn, statement_timeout_ms=30_000, **kwargs)
    try:
        pid = db.query("SELECT pg_backend_pid()").rows[0][0]
        started = time.monotonic()
        result = db.query(SLOW_WIDE_ROWS)
        elapsed = time.monotonic() - started
        assert elapsed < 4, f"took {elapsed:.1f} s: the rows were buffered, not streamed"
        assert result.truncated is True
        assert result.truncated_reason == reason
        assert result.row_count == rows == len(result.rows)
        assert [r[0] for r in result.rows] == list(range(1, rows + 1))
        assert result.columns == ["g", "pad", "pg_sleep"]
        # the rest of the query was cancelled, not left running or drained
        assert _backend_state(seeded.admin_dsn, pid) in ("idle", None)
        started = time.monotonic()
        assert db.query("SELECT 7 AS seven").rows == [[7]]
        assert time.monotonic() - started < 2
    finally:
        db.close()


def test_byte_cap_streams_through_run_sql(seeded):
    """A guard-accepted query whose 1001 rows take ~13 s to produce in full (each row runs
    a 200k-row count and is ~14 KB wide); the byte cap returns after the first rows."""
    import time

    sql = (
        "SELECT g, (SELECT count(*) FROM generate_series(1, 200000 + g)) AS slow, "
        "(SELECT string_agg(x::text, ',') FROM generate_series(1, 3000) x) AS wide "
        "FROM generate_series(1, 5000) g"
    )
    db = _database(seeded.ro_dsn, statement_timeout_ms=60_000, max_result_bytes=30_000)
    try:
        started = time.monotonic()
        out = _tools(db).run_sql(sql)
        elapsed = time.monotonic() - started
        assert db.query("SELECT 1 AS one").rows == [[1]]
    finally:
        db.close()
    assert elapsed < 4, f"took {elapsed:.1f} s: the rows were buffered, not streamed"
    assert out["truncated"] is True and out["truncated_reason"] == "size"
    assert 1 <= out["row_count"] <= 2
    assert out["columns"] == ["g", "slow", "wide"]


# --------------------------------------------------------------------------------------
# An empty result keeps its column names
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql, params, columns",
    [
        ("SELECT 1 AS a WHERE false", None, ["a"]),
        ("SELECT 1 AS a, 'x' AS b WHERE false", None, ["a", "b"]),
        ("SELECT %(x)s::int AS a WHERE false", {"x": 1}, ["a"]),
        ("SELECT id, name FROM customers WHERE false", None, ["id", "name"]),
        ("SELECT country, count(*) AS n FROM customers WHERE id < 0 GROUP BY country", None,
         ["country", "n"]),
    ],
)  # fmt: skip
def test_empty_result_keeps_its_column_names(ro_db_hardening, sql, params, columns):
    result = ro_db_hardening.query(sql, params)
    assert result.columns == columns
    assert result.rows == [] and result.row_count == 0
    assert result.truncated is False and result.truncated_reason is None


def test_empty_results_through_the_tools_keep_columns(seeded):
    db = _database(seeded.ro_dsn)
    try:
        tools = _tools(db)
        out = tools.run_sql("SELECT id, name FROM customers WHERE id < 0")
        metric = tools.get_metric("mrr", "2022-01", "2022-03", group_by="country")
    finally:
        db.close()
    assert out["columns"] == ["id", "name"] and out["rows"] == []
    assert metric["columns"] == ["month", "country", "value"] and metric["rows"] == []
