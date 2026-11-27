"""Implementation-independent helpers shared by the unit and integration tests.

- the constants the spec fixes (tables, columns, enums, metric dimensions and units);
- row access over a generated ``Dataset`` that does not depend on how rows are stored;
- ``Oracle``: a brute-force, pure-Python re-implementation of every metric in SPEC §4,
  used as the ground truth for the metric SQL and for the planted patterns in SPEC §1.

Dataset contract assumed by the tests (SPEC §1 leaves the type open): ``generate()``
returns an object with one attribute per table (``plans``, ``customers``, ``subscriptions``,
``invoices``, ``payments``, ``support_tickets``; a mapping with those keys also works), each
a sequence of rows. A row may be a mapping keyed by column name, an object with one
attribute per column (dataclass, NamedTuple, ...), or a plain tuple in the column order of
SPEC §1. Money may be Decimal, int, float or str; dates ``date`` (or ISO strings);
timestamps ``datetime`` (naive values are read as UTC).
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

# --------------------------------------------------------------------------------------
# Spec constants
# --------------------------------------------------------------------------------------

TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "plans": ("id", "name", "tier", "monthly_price"),
    "customers": ("id", "name", "country", "segment", "acquisition_channel", "signup_date"),
    "subscriptions": ("id", "customer_id", "plan_id", "seats", "mrr", "start_date", "end_date"),
    "invoices": ("id", "customer_id", "subscription_id", "issued_on", "due_on", "amount", "status"),
    "payments": ("id", "invoice_id", "paid_on", "amount"),
    "support_tickets": ("id", "customer_id", "opened_at", "closed_at", "priority", "category"),
}
TABLES = frozenset(TABLE_COLUMNS)

MONEY_COLUMNS = frozenset({"monthly_price", "mrr", "amount"})
DATE_COLUMNS = frozenset(
    {"signup_date", "start_date", "end_date", "issued_on", "due_on", "paid_on"}
)
TIMESTAMP_COLUMNS = frozenset({"opened_at", "closed_at"})

COUNTRIES = frozenset({"US", "GB", "DE", "FR", "NL", "IE", "SE", "ES", "IN", "AU"})
SEGMENTS = frozenset({"smb", "mid_market", "enterprise"})
CHANNELS = frozenset({"organic", "paid_search", "partner", "outbound"})
PRIORITIES = frozenset({"low", "normal", "high", "urgent"})
CATEGORIES = frozenset({"billing", "bug", "how_to", "feature_request"})
INVOICE_STATUSES = frozenset({"paid", "open", "void"})

PLANS = {
    # name: (tier, list monthly_price)
    "Starter": ("self_serve", Decimal("29.00")),
    "Team": ("self_serve", Decimal("99.00")),
    "Business": ("sales_led", Decimal("299.00")),
    "Enterprise": ("sales_led", Decimal("999.00")),
}
TEAM_NEW_PRICE = Decimal("119.00")
TEAM_PRICE_CHANGE = date(2025, 6, 1)

# Environment variables read by config.Settings (SPEC §9).
SETTINGS_ENV_NAMES = [
    "ADMIN_DSN",
    "ANALYTICS_DSN",
    "STATEMENT_TIMEOUT_MS",
    "MAX_ROWS",
    "AUDIT_LOG",
    "CLAUDE_BIN",
    "AGENT_MODEL",
]

PERIOD_START = date(2024, 1, 1)
PERIOD_END = date(2025, 12, 31)

ALL_DIMS = ("segment", "country", "plan", "acquisition_channel")
CUSTOMER_DIMS = ("segment", "country", "acquisition_channel")
TICKET_DIMS = ("segment", "country")
METRIC_DIMENSIONS: dict[str, frozenset[str]] = {
    "mrr": frozenset(ALL_DIMS),
    "active_customers": frozenset(ALL_DIMS),
    "new_customers": frozenset(CUSTOMER_DIMS),
    "churned_customers": frozenset(CUSTOMER_DIMS),
    "customer_churn_rate": frozenset(CUSTOMER_DIMS),
    "arpa": frozenset(CUSTOMER_DIMS),
    "net_new_mrr": frozenset(CUSTOMER_DIMS),
    "open_tickets": frozenset(TICKET_DIMS),
    "median_resolution_hours": frozenset(TICKET_DIMS),
}
METRIC_UNITS = {
    "mrr": "EUR",
    "active_customers": "customers",
    "new_customers": "customers",
    "churned_customers": "customers",
    "customer_churn_rate": "ratio",
    "arpa": "EUR",
    "net_new_mrr": "EUR",
    "open_tickets": "tickets",
    "median_resolution_hours": "hours",
}
METRIC_NAMES = frozenset(METRIC_UNITS)
# Metrics whose values are exact (counts and sums of numeric(10,2)); the rest are ratios.
EXACT_METRICS = frozenset(
    {"mrr", "active_customers", "new_customers", "churned_customers", "net_new_mrr", "open_tickets"}
)

# The function names SPEC §3 lists for ALLOWED_FUNCTIONS (casts are syntax, not a name).
LISTED_ALLOWED_FUNCTIONS = frozenset(
    {
        "count", "sum", "avg", "min", "max", "stddev", "percentile_cont", "percentile_disc",
        "mode", "string_agg", "array_agg", "bool_and", "bool_or",
        "date_trunc", "date_part", "extract", "age", "make_date", "to_char", "now",
        "current_date", "generate_series",
        "round", "floor", "ceil", "abs", "greatest", "least", "coalesce", "nullif", "ln",
        "power", "sqrt",
        "lower", "upper", "length", "substring", "trim", "concat",
        "row_number", "rank", "dense_rank", "lag", "lead", "first_value", "last_value", "ntile",
    }
)  # fmt: skip
DANGEROUS_FUNCTIONS = frozenset(
    {
        "pg_sleep", "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file",
        "lo_import", "lo_export", "lo_get", "lo_put", "lo_create", "lo_unlink", "lo_from_bytea",
        "dblink", "dblink_exec", "dblink_connect", "set_config", "current_setting", "version",
        "query_to_xml", "pg_terminate_backend", "pg_cancel_backend", "pg_reload_conf",
        "nextval", "setval", "txid_current", "pg_advisory_lock", "pg_notify",
        "inet_server_addr", "pg_logical_emit_message",
    }
)  # fmt: skip


# --------------------------------------------------------------------------------------
# Row access
# --------------------------------------------------------------------------------------


def table_rows(dataset, table: str) -> list[dict]:
    """The rows of one table as dicts with normalised values (see module docstring)."""
    raw = dataset[table] if isinstance(dataset, Mapping) else getattr(dataset, table)
    columns = TABLE_COLUMNS[table]
    return [_row_dict(row, columns) for row in raw]


def _row_dict(row, columns: tuple[str, ...]) -> dict:
    if isinstance(row, Mapping):
        values = {c: row[c] for c in columns}
    elif isinstance(row, tuple | list) and not hasattr(row, "_fields"):
        values = dict(zip(columns, row, strict=True))
    else:
        values = {c: getattr(row, c) for c in columns}
    return {c: _normalise(c, v) for c, v in values.items()}


def _normalise(column: str, value):
    if value is None:
        return None
    if column in MONEY_COLUMNS:
        return Decimal(str(value))
    if column in DATE_COLUMNS:
        if isinstance(value, str):
            return date.fromisoformat(value)
        if isinstance(value, datetime):
            return value.date()
        return value
    if column in TIMESTAMP_COLUMNS:
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
    return value


def all_rows(dataset) -> dict[str, list[dict]]:
    return {table: table_rows(dataset, table) for table in TABLE_COLUMNS}


def canonical(dataset) -> dict[str, list[tuple]]:
    """A comparable, order-sensitive snapshot of every table."""
    return {
        table: [tuple(row[c] for c in TABLE_COLUMNS[table]) for row in rows]
        for table, rows in all_rows(dataset).items()
    }


# --------------------------------------------------------------------------------------
# Months
# --------------------------------------------------------------------------------------


def month_start(month: str) -> date:
    year, mon = month.split("-")
    return date(int(year), int(mon), 1)


def next_month(d: date) -> date:
    return date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def prev_month(d: date) -> date:
    return date(d.year - (d.month == 1), (d.month - 2) % 12 + 1, 1)


def last_day(d: date) -> date:
    return next_month(d) - timedelta(days=1)


def month_label(d: date) -> str:
    return f"{d.year:04d}-{d.month:02d}"


def month_range(start: str, end: str) -> list[str]:
    out, cur, stop = [], month_start(start), month_start(end)
    while cur <= stop:
        out.append(month_label(cur))
        cur = next_month(cur)
    return out


def add_months(d: date, n: int) -> date:
    total = d.year * 12 + d.month - 1 + n
    year, mon = divmod(total, 12)
    mon += 1
    day = min(d.day, last_day(date(year, mon, 1)).day)
    return date(year, mon, day)


def utc_midnight(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


# --------------------------------------------------------------------------------------
# Brute-force metrics (SPEC §4)
# --------------------------------------------------------------------------------------


class Oracle:
    """Every SPEC §4 metric computed by brute force over a Dataset.

    ``value(metric, month, group_by)`` returns ``{group_value: value}``, with the single
    key ``None`` when ungrouped. Ratios are None when their denominator is 0; the
    median is None when no ticket closed in the month.
    """

    def __init__(self, dataset):
        rows = all_rows(dataset)
        self.plans = {p["id"]: p for p in rows["plans"]}
        self.customers = {c["id"]: c for c in rows["customers"]}
        self.subscriptions = rows["subscriptions"]
        self.tickets = rows["support_tickets"]
        self.first_start: dict = {}
        self.latest: dict = {}
        for sub in self.subscriptions:
            cid = sub["customer_id"]
            if cid not in self.first_start or sub["start_date"] < self.first_start[cid]:
                self.first_start[cid] = sub["start_date"]
            if cid not in self.latest or sub["start_date"] > self.latest[cid]["start_date"]:
                self.latest[cid] = sub
        self._active_cache: dict[date, dict] = {}

    # -- building blocks -------------------------------------------------------------

    def active_at(self, day: date) -> dict:
        """customer_id -> the subscription active on ``day`` (end_date is exclusive)."""
        if day not in self._active_cache:
            active = {}
            for sub in self.subscriptions:
                if sub["start_date"] <= day and (sub["end_date"] is None or sub["end_date"] > day):
                    active[sub["customer_id"]] = sub
            self._active_cache[day] = active
        return self._active_cache[day]

    def _key(self, customer_id, sub, group_by):
        if group_by is None:
            return None
        if group_by == "plan":
            return self.plans[sub["plan_id"]]["name"]
        return self.customers[customer_id][group_by]

    def _ticket_key(self, ticket, group_by):
        if group_by is None:
            return None
        return self.customers[ticket["customer_id"]][group_by]

    def _mrr(self, m: date, group_by) -> dict:
        out: dict = defaultdict(lambda: Decimal("0"))
        if group_by is None:
            out[None] = Decimal("0")
        for cid, sub in self.active_at(last_day(m)).items():
            out[self._key(cid, sub, group_by)] += sub["mrr"]
        return dict(out)

    def _active(self, m: date, group_by) -> dict:
        out: dict = defaultdict(int)
        if group_by is None:
            out[None] = 0
        for cid, sub in self.active_at(last_day(m)).items():
            out[self._key(cid, sub, group_by)] += 1
        return dict(out)

    def _new(self, m: date, group_by) -> dict:
        out: dict = defaultdict(int)
        if group_by is None:
            out[None] = 0
        for cid, first in self.first_start.items():
            if first.year == m.year and first.month == m.month:
                out[self._key(cid, None, group_by)] += 1
        return dict(out)

    def churned_ids(self, m: date) -> set:
        before = self.active_at(last_day(prev_month(m)))
        now = self.active_at(last_day(m))
        return {cid for cid in before if cid not in now}

    def _churned(self, m: date, group_by) -> dict:
        out: dict = defaultdict(int)
        if group_by is None:
            out[None] = 0
        for cid in self.churned_ids(m):
            out[self._key(cid, None, group_by)] += 1
        return dict(out)

    def _churn_rate(self, m: date, group_by) -> dict:
        churned = self._churned(m, group_by)
        base: dict = defaultdict(int)
        for cid in self.active_at(last_day(prev_month(m))):
            base[self._key(cid, None, group_by)] += 1
        keys = set(base) | set(churned) | ({None} if group_by is None else set())
        return {
            k: (Decimal(churned.get(k, 0)) / Decimal(base[k]) if base.get(k) else None)
            for k in keys
        }

    def _arpa(self, m: date, group_by) -> dict:
        mrr, active = self._mrr(m, group_by), self._active(m, group_by)
        keys = set(mrr) | set(active)
        return {
            k: (mrr.get(k, Decimal("0")) / Decimal(active[k]) if active.get(k) else None)
            for k in keys
        }

    def _net_new(self, m: date, group_by) -> dict:
        now, before = self._mrr(m, group_by), self._mrr(prev_month(m), group_by)
        keys = set(now) | set(before)
        return {k: now.get(k, Decimal("0")) - before.get(k, Decimal("0")) for k in keys}

    def _open_tickets(self, m: date, group_by) -> dict:
        boundary = utc_midnight(next_month(m))
        out: dict = defaultdict(int)
        if group_by is None:
            out[None] = 0
        for t in self.tickets:
            if t["opened_at"] < boundary and (t["closed_at"] is None or t["closed_at"] >= boundary):
                out[self._ticket_key(t, group_by)] += 1
        return dict(out)

    def _median_resolution(self, m: date, group_by) -> dict:
        lo, hi = utc_midnight(m), utc_midnight(next_month(m))
        hours: dict = defaultdict(list)
        if group_by is None:
            hours[None] = []
        for t in self.tickets:
            if t["closed_at"] is not None and lo <= t["closed_at"] < hi:
                delta = t["closed_at"] - t["opened_at"]
                hours[self._ticket_key(t, group_by)].append(delta.total_seconds() / 3600)
        return {k: (statistics.median(v) if v else None) for k, v in hours.items()}

    _DISPATCH = {
        "mrr": "_mrr",
        "active_customers": "_active",
        "new_customers": "_new",
        "churned_customers": "_churned",
        "customer_churn_rate": "_churn_rate",
        "arpa": "_arpa",
        "net_new_mrr": "_net_new",
        "open_tickets": "_open_tickets",
        "median_resolution_hours": "_median_resolution",
    }

    def value(self, metric: str, month: str, group_by: str | None = None) -> dict:
        return getattr(self, self._DISPATCH[metric])(month_start(month), group_by)

    # -- planted patterns (SPEC §1) --------------------------------------------------

    def segment_churn_rate(self, month: str, segment: str):
        return self._churn_rate(month_start(month), "segment").get(segment)

    def enterprise_mrr_by_country(self, month: str) -> dict:
        out: dict = defaultdict(lambda: Decimal("0"))
        for cid, sub in self.active_at(last_day(month_start(month))).items():
            customer = self.customers[cid]
            if customer["segment"] == "enterprise":
                out[customer["country"]] += sub["mrr"]
        return dict(out)

    def median_resolution_hours_between(self, lo: date, hi: date, *, by: str) -> float:
        """Median resolution of tickets whose ``by`` timestamp falls in [lo, hi)."""
        lo_ts, hi_ts = utc_midnight(lo), utc_midnight(hi)
        hours = [
            (t["closed_at"] - t["opened_at"]).total_seconds() / 3600
            for t in self.tickets
            if t["closed_at"] is not None and t[by] is not None and lo_ts <= t[by] < hi_ts
        ]
        return statistics.median(hours)

    def twelve_month_churn_by_channel(self, signup_year: int = 2024) -> dict:
        """Share of a signup-year cohort that churned (latest subscription ended, nothing
        later) within 12 months of signing up, by acquisition channel."""
        cohort: dict = defaultdict(int)
        churned: dict = defaultdict(int)
        for cid, customer in self.customers.items():
            if customer["signup_date"].year != signup_year:
                continue
            channel = customer["acquisition_channel"]
            cohort[channel] += 1
            latest = self.latest.get(cid)
            horizon = add_months(customer["signup_date"], 12)
            if (
                latest is not None
                and latest["end_date"] is not None
                and latest["end_date"] <= horizon
            ):
                churned[channel] += 1
        return {ch: churned[ch] / cohort[ch] for ch in cohort}


# --------------------------------------------------------------------------------------
# Fake MCP audit records and Claude Code results
# --------------------------------------------------------------------------------------


def audit_entry(tool: str, *, ok: bool = True, error: str | None = None, **arguments) -> dict:
    """One audit-log record in the SPEC §5 format, as the MCP server would write it."""
    return {
        "ts": datetime.now(UTC).isoformat(),
        "tool": tool,
        "arguments": arguments,
        "ok": ok,
        "row_count": 1 if ok else None,
        "duration_ms": 4,
        "error": error,
    }


def claude_payload(structured=None, **overrides) -> dict:
    """A `claude -p --output-format json` result object."""
    payload = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "duration_ms": 1000,
        "num_turns": 3,
        "result": "",
        "session_id": "00000000-0000-0000-0000-000000000000",
        "total_cost_usd": 0.01,
        "structured_output": structured
        if structured is not None
        else {"value": 1.0, "label": None, "answer": "One."},
    }
    payload.update(overrides)
    return payload


# --------------------------------------------------------------------------------------
# Postgres helpers (integration)
# --------------------------------------------------------------------------------------


def dsn_with(base: str, **overrides) -> str:
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    params = conninfo_to_dict(base)
    params.update({k: v for k, v in overrides.items() if v is not None})
    return make_conninfo(**params)


def load_dataset(admin_dsn: str, dataset) -> None:
    import psycopg

    from analytics_mcp import seed

    with psycopg.connect(admin_dsn) as conn:
        seed.load(conn, dataset)
        conn.commit()


def create_role(admin_dsn: str, role: str, password: str) -> None:
    import psycopg

    from analytics_mcp import seed

    with psycopg.connect(admin_dsn) as conn:
        seed.create_readonly_role(conn, role, password)
        conn.commit()
