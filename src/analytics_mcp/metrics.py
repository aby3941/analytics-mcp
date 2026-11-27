"""The semantic layer: named metrics with one agreed definition each (SPEC §4).

Every metric is a fixed SQL template. The month bounds are bound parameters and a
dimension can only be one of the fixed expressions in `DIMENSIONS`, so no caller input
ever becomes SQL text.

The grain is the calendar month. "Active at month end M" means
start_date <= last_day(M) AND (end_date IS NULL OR end_date > last_day(M)).
Ticket months are calendar months in UTC.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from analytics_mcp.db import Database, QueryResult

MAX_MONTHS = 36

_CUSTOMER_DIMENSIONS = ("segment", "country", "acquisition_channel")
_TICKET_DIMENSIONS = ("segment", "country")


@dataclass(frozen=True)
class Metric:
    name: str
    description: str  # plain-English definition shown to the AI
    unit: str  # "EUR" | "customers" | "ratio" | "tickets" | "hours"
    dimensions: tuple[str, ...]


DIMENSIONS: dict[str, str] = {
    "segment": "c.segment",
    "country": "c.country",
    "acquisition_channel": "c.acquisition_channel",
    "plan": "p.name",
}
_DIMENSION_JOINS = {
    "segment": "JOIN customers c ON c.id = f.customer_id",
    "country": "JOIN customers c ON c.id = f.customer_id",
    "acquisition_channel": "JOIN customers c ON c.id = f.customer_id",
    "plan": "JOIN plans p ON p.id = f.plan_id",
}

METRICS: dict[str, Metric] = {
    metric.name: metric
    for metric in (
        Metric(
            "mrr",
            "Monthly recurring revenue: the sum of subscriptions.mrr over subscriptions active "
            "at the end of the month.",
            "EUR",
            (*_CUSTOMER_DIMENSIONS, "plan"),
        ),
        Metric(
            "active_customers",
            "Number of distinct customers with a subscription active at the end of the month.",
            "customers",
            (*_CUSTOMER_DIMENSIONS, "plan"),
        ),
        Metric(
            "new_customers",
            "Number of customers whose first subscription started in the month.",
            "customers",
            _CUSTOMER_DIMENSIONS,
        ),
        Metric(
            "churned_customers",
            "Number of customers active at the end of the previous month and not active at "
            "the end of this month.",
            "customers",
            _CUSTOMER_DIMENSIONS,
        ),
        Metric(
            "customer_churn_rate",
            "churned_customers divided by the customers active at the end of the previous "
            "month, as a decimal share (0.034 = 3.4%); null when nobody was active.",
            "ratio",
            _CUSTOMER_DIMENSIONS,
        ),
        Metric(
            "arpa",
            "Average revenue per account: mrr divided by active_customers at the end of the "
            "month; null when nobody was active.",
            "EUR",
            _CUSTOMER_DIMENSIONS,
        ),
        Metric(
            "net_new_mrr",
            "mrr at the end of the month minus mrr at the end of the previous month.",
            "EUR",
            _CUSTOMER_DIMENSIONS,
        ),
        Metric(
            "open_tickets",
            "Support tickets opened on or before the end of the month and not closed by then.",
            "tickets",
            _TICKET_DIMENSIONS,
        ),
        Metric(
            "median_resolution_hours",
            "Median of closed_at minus opened_at, in hours, over the support tickets closed "
            "in the month; null when none closed.",
            "hours",
            _TICKET_DIMENSIONS,
        ),
    )
}


# --------------------------------------------------------------------------------------
# SQL templates
# --------------------------------------------------------------------------------------


def _active_at(alias: str, day: str) -> str:
    return f"{alias}.start_date <= {day} AND ({alias}.end_date IS NULL OR {alias}.end_date > {day})"


# One row per calendar month in the range, with its day and UTC timestamp bounds.
_MONTHS = """months AS (
    SELECT to_char(g.m, 'YYYY-MM') AS month,
           g.m::date AS month_start,
           (g.m + interval '1 month' - interval '1 day')::date AS month_end,
           (g.m - interval '1 day')::date AS prev_month_end,
           g.m AT TIME ZONE 'UTC' AS start_utc,
           (g.m + interval '1 month') AT TIME ZONE 'UTC' AS end_utc
    FROM generate_series(%(start_month)s::timestamp, %(end_month)s::timestamp,
                         interval '1 month') AS g(m)
)"""

# Per-month fact rows; every fact has a month and a customer_id (for the dimensions).
_ACTIVE_SUBSCRIPTIONS = f"""
    SELECT m.month, s.customer_id, s.plan_id, s.mrr
    FROM months m
    JOIN subscriptions s ON {_active_at("s", "m.month_end")}"""

_FIRST_SUBSCRIPTIONS = """
    SELECT m.month, firsts.customer_id
    FROM months m
    JOIN (SELECT customer_id, min(start_date) AS first_start
          FROM subscriptions GROUP BY customer_id) AS firsts
      ON firsts.first_start BETWEEN m.month_start AND m.month_end"""

_PREVIOUSLY_ACTIVE = f"""
    SELECT m.month, s.customer_id,
           NOT EXISTS (SELECT 1 FROM subscriptions n
                       WHERE n.customer_id = s.customer_id
                         AND {_active_at("n", "m.month_end")}) AS churned
    FROM months m
    JOIN subscriptions s ON {_active_at("s", "m.prev_month_end")}"""

_MRR_CHANGES = f"""
    SELECT m.month, s.customer_id,
           CASE WHEN {_active_at("s", "m.month_end")} THEN s.mrr ELSE 0 END
         - CASE WHEN {_active_at("s", "m.prev_month_end")} THEN s.mrr ELSE 0 END AS mrr_change
    FROM months m
    JOIN subscriptions s
      ON ({_active_at("s", "m.month_end")}) OR ({_active_at("s", "m.prev_month_end")})"""

_OPEN_TICKETS = """
    SELECT m.month, t.customer_id, t.id AS ticket_id
    FROM months m
    JOIN support_tickets t
      ON t.opened_at < m.end_utc AND (t.closed_at IS NULL OR t.closed_at >= m.end_utc)"""

_CLOSED_TICKETS = """
    SELECT m.month, t.customer_id, extract(epoch FROM t.closed_at - t.opened_at) / 3600 AS hours
    FROM months m
    JOIN support_tickets t ON t.closed_at >= m.start_utc AND t.closed_at < m.end_utc"""

# metric -> (facts, value over the facts f of one month and group)
_DEFINITIONS: dict[str, tuple[str, str]] = {
    "mrr": (_ACTIVE_SUBSCRIPTIONS, "coalesce(sum(f.mrr), 0)"),
    "active_customers": (_ACTIVE_SUBSCRIPTIONS, "count(DISTINCT f.customer_id)"),
    "arpa": (
        _ACTIVE_SUBSCRIPTIONS,
        "sum(f.mrr) / nullif(count(DISTINCT f.customer_id), 0)",
    ),
    "new_customers": (_FIRST_SUBSCRIPTIONS, "count(f.customer_id)"),
    "churned_customers": (_PREVIOUSLY_ACTIVE, "count(*) FILTER (WHERE f.churned)"),
    "customer_churn_rate": (
        _PREVIOUSLY_ACTIVE,
        "(count(*) FILTER (WHERE f.churned))::numeric / nullif(count(f.customer_id), 0)",
    ),
    "net_new_mrr": (_MRR_CHANGES, "coalesce(sum(f.mrr_change), 0)"),
    "open_tickets": (_OPEN_TICKETS, "count(f.ticket_id)"),
    "median_resolution_hours": (
        _CLOSED_TICKETS,
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY f.hours)",
    ),
}

# Ungrouped: every month appears (LEFT JOIN). Grouped: only groups with facts appear.
_UNGROUPED = """WITH {months},
facts AS ({facts})
SELECT m.month, {value} AS value
FROM months m
LEFT JOIN facts f ON f.month = m.month
GROUP BY m.month
ORDER BY m.month"""

_GROUPED = """WITH {months},
facts AS ({facts})
SELECT m.month, {dimension} AS {name}, {value} AS value
FROM months m
JOIN facts f ON f.month = m.month
{join}
GROUP BY m.month, {dimension}
ORDER BY m.month, {dimension} COLLATE "C"
"""


# --------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------


def metric_sql(
    metric: str, start_month: date, end_month: date, group_by: str | None
) -> tuple[str, dict]:
    """The SQL and bound parameters for `metric` per month from start_month to end_month
    (first days of months), optionally grouped by one supported dimension."""
    definition = _metric(metric)
    _check_dimension(definition, group_by)
    _check_range(start_month, end_month)
    facts, value = _DEFINITIONS[metric]
    if group_by is None:
        sql = _UNGROUPED.format(months=_MONTHS, facts=facts, value=value)
    else:
        sql = _GROUPED.format(
            months=_MONTHS,
            facts=facts,
            value=value,
            dimension=DIMENSIONS[group_by],
            name=group_by,
            join=_DIMENSION_JOINS[group_by],
        )
    return sql, {"start_month": start_month, "end_month": end_month}


def get_metric(
    db: Database, metric: str, start_month: str, end_month: str, group_by: str | None = None
) -> QueryResult:
    """Compute `metric` for each month from start_month to end_month ("YYYY-MM",
    inclusive). Raises ValueError with a helpful message for invalid arguments."""
    sql, params = metric_sql(metric, _parse_month(start_month), _parse_month(end_month), group_by)
    return db.query(sql, params)


def _parse_month(value: str) -> date:
    """'2025-06' -> date(2025, 6, 1)."""
    match = re.fullmatch(r"([0-9]{4})-([0-9]{2})", value) if isinstance(value, str) else None
    if match is None or not 1 <= int(match.group(2)) <= 12:
        raise ValueError(f"Invalid month {value!r}: use the format YYYY-MM, for example 2025-06.")
    return date(int(match.group(1)), int(match.group(2)), 1)


def _metric(name: str) -> Metric:
    if name not in METRICS:
        raise ValueError(f"Unknown metric {name!r}. Valid metrics: {', '.join(METRICS)}.")
    return METRICS[name]


def _check_dimension(metric: Metric, group_by: str | None) -> None:
    if group_by is not None and group_by not in metric.dimensions:
        raise ValueError(
            f"Metric {metric.name!r} cannot be grouped by {group_by!r}. Supported "
            f"dimensions: {', '.join(metric.dimensions)}."
        )


def _check_range(start_month: date, end_month: date) -> None:
    if end_month < start_month:
        raise ValueError("end_month must not be before start_month.")
    months = (end_month.year - start_month.year) * 12 + end_month.month - start_month.month + 1
    if months > MAX_MONTHS:
        raise ValueError(
            f"The range covers {months} months; at most {MAX_MONTHS} months are allowed."
        )
