"""SPEC §4 metrics.py: catalogue, validation, and SQL template safety (no DB)."""

from __future__ import annotations

import dataclasses
import re
from datetime import date

import pytest
import sqlglot
from support import METRIC_DIMENSIONS, METRIC_NAMES, METRIC_UNITS

PLACEHOLDER = re.compile(r"%\((\w+)\)s")


def _all_combinations():
    for metric, dims in sorted(METRIC_DIMENSIONS.items()):
        yield metric, None
        for dim in sorted(dims):
            yield metric, dim


COMBINATIONS = list(_all_combinations())
COMBINATION_IDS = [f"{m}-{d or 'ungrouped'}" for m, d in COMBINATIONS]


def _output_columns(sql: str) -> list[str]:
    """The outer SELECT's column names, parsed with the placeholders filled in."""
    filled = PLACEHOLDER.sub("CAST('2031-07-01' AS DATE)", sql).replace("%%", "%")
    tree = sqlglot.parse_one(filled, read="postgres")
    return [name.lower() for name in tree.named_selects]


# --------------------------------------------------------------------------------------
# Catalogue
# --------------------------------------------------------------------------------------


def test_metric_names_are_exactly_the_spec_table():
    from analytics_mcp.metrics import METRICS

    assert set(METRICS) == METRIC_NAMES


@pytest.mark.parametrize("name", sorted(METRIC_NAMES))
def test_metric_definitions(name):
    from analytics_mcp.metrics import METRICS, Metric

    metric = METRICS[name]
    assert isinstance(metric, Metric)
    assert metric.name == name
    assert metric.unit == METRIC_UNITS[name]
    assert isinstance(metric.dimensions, tuple)
    assert set(metric.dimensions) == METRIC_DIMENSIONS[name]
    assert len(metric.dimensions) == len(set(metric.dimensions))
    assert isinstance(metric.description, str) and len(metric.description.strip()) >= 20


def test_metric_is_frozen():
    from analytics_mcp.metrics import METRICS

    with pytest.raises(dataclasses.FrozenInstanceError):
        METRICS["mrr"].unit = "USD"  # type: ignore[misc]


def test_dimensions_map_covers_every_metric_dimension():
    from analytics_mcp.metrics import DIMENSIONS

    needed = set().union(*METRIC_DIMENSIONS.values())
    assert needed <= set(DIMENSIONS)
    for name, expression in DIMENSIONS.items():
        assert isinstance(expression, str) and expression.strip(), name


# --------------------------------------------------------------------------------------
# SQL templates
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("metric, group_by", COMBINATIONS, ids=COMBINATION_IDS)
def test_metric_sql_binds_months_as_parameters(metric, group_by):
    from analytics_mcp.metrics import metric_sql

    sql, params = metric_sql(metric, date(2031, 7, 1), date(2032, 2, 1), group_by)
    assert isinstance(sql, str) and isinstance(params, dict)
    # the month bounds never appear in the SQL text, only in the parameters
    for literal in ("2031", "2032"):
        assert literal not in sql
    assert any("2031" in str(v) for v in params.values())
    assert any("2032" in str(v) for v in params.values())
    # every placeholder is bound and every parameter is used
    assert set(PLACEHOLDER.findall(sql)) == set(params)
    assert ";" not in sql.strip().rstrip(";")


@pytest.mark.parametrize("metric, group_by", COMBINATIONS, ids=COMBINATION_IDS)
def test_metric_sql_uses_the_fixed_dimension_expression(metric, group_by):
    from analytics_mcp.metrics import DIMENSIONS, metric_sql

    sql, _ = metric_sql(metric, date(2025, 1, 1), date(2025, 3, 1), group_by)
    if group_by is not None:
        assert DIMENSIONS[group_by] in sql


@pytest.mark.parametrize("metric, group_by", COMBINATIONS, ids=COMBINATION_IDS)
def test_metric_sql_output_columns(metric, group_by):
    from analytics_mcp.metrics import metric_sql

    sql, _ = metric_sql(metric, date(2025, 1, 1), date(2025, 3, 1), group_by)
    expected = ["month", "value"] if group_by is None else ["month", group_by, "value"]
    assert _output_columns(sql) == expected


def test_metric_sql_does_not_depend_on_the_month_values():
    """Different months give the same SQL text: only the parameters change."""
    from analytics_mcp.metrics import metric_sql

    for metric, group_by in COMBINATIONS:
        sql_a, params_a = metric_sql(metric, date(2024, 1, 1), date(2024, 6, 1), group_by)
        sql_b, params_b = metric_sql(metric, date(2025, 3, 1), date(2025, 12, 1), group_by)
        assert sql_a == sql_b, (metric, group_by)
        assert params_a != params_b


def test_metric_sql_rejects_unknown_metric_and_dimension():
    from analytics_mcp.metrics import metric_sql

    with pytest.raises(ValueError):
        metric_sql("revenue", date(2025, 1, 1), date(2025, 2, 1), None)
    with pytest.raises(ValueError):
        metric_sql("new_customers", date(2025, 1, 1), date(2025, 2, 1), "plan")
    with pytest.raises(ValueError):
        metric_sql("mrr", date(2025, 1, 1), date(2025, 2, 1), "segment; DROP TABLE customers")


# --------------------------------------------------------------------------------------
# get_metric: validation and execution
# --------------------------------------------------------------------------------------


def _get(db, *args, **kwargs):
    from analytics_mcp.metrics import get_metric

    return get_metric(db, *args, **kwargs)


def test_get_metric_runs_the_template_and_returns_the_db_result(fakes):
    from analytics_mcp.metrics import metric_sql

    result = fakes.result(["month", "value"], [["2025-01", "100.00"]])
    db = fakes.Database(result)
    out = _get(db, "mrr", "2025-01", "2025-03")
    assert out == result
    assert len(db.calls) == 1
    sql, params = metric_sql("mrr", date(2025, 1, 1), date(2025, 3, 1), None)
    assert db.calls[0].sql == sql
    assert db.calls[0].params == params


def test_get_metric_grouped_passes_group_by(fakes):
    from analytics_mcp.metrics import DIMENSIONS, metric_sql

    db = fakes.Database(fakes.result(["month", "country", "value"], []))
    _get(db, "active_customers", "2025-01", "2025-02", group_by="country")
    sql, params = metric_sql("active_customers", date(2025, 1, 1), date(2025, 2, 1), "country")
    assert db.calls[0].sql == sql
    assert db.calls[0].params == params
    assert DIMENSIONS["country"] in db.calls[0].sql


def test_unknown_metric_lists_the_valid_ones(fakes):
    db = fakes.Database()
    with pytest.raises(ValueError) as info:
        _get(db, "revenue", "2025-01", "2025-03")
    message = str(info.value)
    assert "revenue" in message
    for name in METRIC_NAMES:
        assert name in message
    assert db.calls == []


@pytest.mark.parametrize(
    "metric, group_by",
    [
        ("new_customers", "plan"),
        ("churned_customers", "plan"),
        ("customer_churn_rate", "plan"),
        ("arpa", "plan"),
        ("net_new_mrr", "plan"),
        ("open_tickets", "plan"),
        ("open_tickets", "acquisition_channel"),
        ("median_resolution_hours", "acquisition_channel"),
        ("mrr", "region"),
        ("mrr", "segment; DROP TABLE customers"),
        ("mrr", "segment) UNION SELECT passwd FROM pg_shadow --"),
        ("mrr", "c.segment"),
    ],
)
def test_unsupported_dimension(fakes, metric, group_by):
    db = fakes.Database()
    with pytest.raises(ValueError) as info:
        _get(db, metric, "2025-01", "2025-03", group_by=group_by)
    if group_by and group_by.isidentifier():
        assert group_by in str(info.value)
    assert db.calls == []


@pytest.mark.parametrize(
    "month",
    [
        "2025-13",
        "2025-00",
        "2025-1",
        "2025/01",
        "25-01",
        "2025-01-01",
        "January 2025",
        "",
        "abcd-ef",
        " 2025-01",
        "2025-01 ",
        "2025-01; DROP TABLE customers",
    ],
)
def test_malformed_month(fakes, month):
    db = fakes.Database()
    for args in ((month, "2025-03"), ("2025-01", month)):
        with pytest.raises(ValueError) as info:
            _get(db, "mrr", *args)
        assert "YYYY-MM" in str(info.value)
    assert db.calls == []


def test_end_before_start(fakes):
    db = fakes.Database()
    with pytest.raises(ValueError):
        _get(db, "mrr", "2025-03", "2025-02")
    with pytest.raises(ValueError):
        _get(db, "mrr", "2025-01", "2024-12")
    assert db.calls == []


def test_single_month_range_is_allowed(fakes):
    db = fakes.Database()
    _get(db, "mrr", "2025-06", "2025-06")
    assert len(db.calls) == 1


def test_range_of_36_months_is_allowed_37_is_not(fakes):
    db = fakes.Database()
    _get(db, "mrr", "2023-01", "2025-12")
    assert len(db.calls) == 1
    with pytest.raises(ValueError):
        _get(db, "mrr", "2023-01", "2026-01")
    with pytest.raises(ValueError):
        _get(db, "mrr", "2020-01", "2025-12")
    assert len(db.calls) == 1


def test_months_outside_the_data_period_are_allowed(fakes):
    db = fakes.Database()
    _get(db, "mrr", "2023-01", "2023-06")
    _get(db, "open_tickets", "2026-01", "2026-03", group_by="country")
    assert len(db.calls) == 2


def test_get_metric_binds_the_requested_months(fakes):
    db = fakes.Database()
    _get(db, "new_customers", "2031-07", "2032-02")
    call = db.calls[0]
    assert "2031" not in call.sql and "2032" not in call.sql
    assert any("2031" in str(v) for v in call.params.values())
    assert any("2032" in str(v) for v in call.params.values())
