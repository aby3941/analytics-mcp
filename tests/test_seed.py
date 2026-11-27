"""SPEC §1 seed.py, pure generation (no DB): determinism, dataset invariants and the four
planted patterns computed in Python over the generated Dataset."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from datetime import date, datetime
from decimal import Decimal

import pytest
from support import (
    CATEGORIES,
    CHANNELS,
    COUNTRIES,
    INVOICE_STATUSES,
    PERIOD_END,
    PERIOD_START,
    PLANS,
    PRIORITIES,
    SEGMENTS,
    TABLE_COLUMNS,
    TEAM_NEW_PRICE,
    TEAM_PRICE_CHANGE,
    all_rows,
    canonical,
    month_range,
    month_start,
)


@pytest.fixture(scope="module")
def rows(dataset):
    return all_rows(dataset)


def _in_period(d: date) -> bool:
    return PERIOD_START <= d <= PERIOD_END


# --------------------------------------------------------------------------------------
# Determinism and purity
# --------------------------------------------------------------------------------------


def test_schema_name():
    from analytics_mcp.seed import SCHEMA

    assert SCHEMA == "saas"


def test_generate_is_deterministic(dataset):
    from analytics_mcp.seed import generate

    assert canonical(generate(42)) == canonical(dataset)


def test_default_seed_is_42(dataset):
    from analytics_mcp.seed import generate

    assert canonical(generate()) == canonical(dataset)


def test_different_seeds_differ(dataset):
    from analytics_mcp.seed import generate

    other = canonical(generate(7))
    mine = canonical(dataset)
    assert other["customers"] != mine["customers"]
    assert other["subscriptions"] != mine["subscriptions"]


def test_generate_uses_no_global_randomness(dataset):
    from analytics_mcp.seed import generate

    random.seed(123)
    state = random.getstate()
    again = generate(42)
    assert random.getstate() == state, "generate() must not touch the global random state"
    random.seed(999)
    assert canonical(again) == canonical(dataset)


def test_every_table_has_rows(rows):
    for table in TABLE_COLUMNS:
        assert rows[table], table


# --------------------------------------------------------------------------------------
# plans
# --------------------------------------------------------------------------------------


def test_plans_are_exactly_the_four_list_prices(rows):
    plans = {(p["name"], p["tier"], p["monthly_price"]) for p in rows["plans"]}
    assert plans == {(name, tier, price) for name, (tier, price) in PLANS.items()}
    assert len(rows["plans"]) == 4
    assert len({p["id"] for p in rows["plans"]}) == 4
    assert all(isinstance(p["id"], int) and 0 < p["id"] < 32768 for p in rows["plans"])


# --------------------------------------------------------------------------------------
# customers
# --------------------------------------------------------------------------------------


def test_about_1500_customers(rows):
    assert 1350 <= len(rows["customers"]) <= 1650


def test_customer_ids_unique(rows):
    ids = [c["id"] for c in rows["customers"]]
    assert len(ids) == len(set(ids))
    assert all(isinstance(i, int) for i in ids)


def test_customer_enums_cover_the_spec_values(rows):
    customers = rows["customers"]
    assert {c["country"] for c in customers} == COUNTRIES
    assert {c["segment"] for c in customers} == SEGMENTS
    assert {c["acquisition_channel"] for c in customers} == CHANNELS


def test_customer_names_present(rows):
    assert all(isinstance(c["name"], str) and c["name"].strip() for c in rows["customers"])
    assert len({c["name"] for c in rows["customers"]}) >= 100


def test_signups_throughout_the_period(rows):
    months = Counter(
        f"{c['signup_date'].year:04d}-{c['signup_date'].month:02d}" for c in rows["customers"]
    )
    assert all(_in_period(c["signup_date"]) for c in rows["customers"])
    for month in month_range("2024-01", "2025-12"):
        assert months[month] > 0, month


# --------------------------------------------------------------------------------------
# subscriptions
# --------------------------------------------------------------------------------------


def _subs_by_customer(rows):
    by_customer = defaultdict(list)
    for sub in rows["subscriptions"]:
        by_customer[sub["customer_id"]].append(sub)
    for subs in by_customer.values():
        subs.sort(key=lambda s: s["start_date"])
    return by_customer


def test_every_customer_has_a_subscription_and_references_are_valid(rows):
    customers = {c["id"] for c in rows["customers"]}
    plans = {p["id"] for p in rows["plans"]}
    by_customer = _subs_by_customer(rows)
    assert set(by_customer) == customers
    assert all(s["plan_id"] in plans for s in rows["subscriptions"])
    ids = [s["id"] for s in rows["subscriptions"]]
    assert len(ids) == len(set(ids))


def test_subscriptions_never_overlap_and_end_is_exclusive(rows):
    for customer_id, subs in _subs_by_customer(rows).items():
        for earlier, later in zip(subs, subs[1:], strict=False):
            assert earlier["end_date"] is not None, (customer_id, "only the last may be open")
            assert later["start_date"] >= earlier["end_date"], customer_id
        for sub in subs:
            if sub["end_date"] is not None:
                assert sub["end_date"] > sub["start_date"], sub


def test_some_plan_changes_are_back_to_back(rows):
    """An upgrade or downgrade ends one subscription on day D and starts the next on D."""
    changes = 0
    for subs in _subs_by_customer(rows).values():
        for earlier, later in zip(subs, subs[1:], strict=False):
            if later["start_date"] == earlier["end_date"] and (
                later["plan_id"] != earlier["plan_id"] or later["seats"] != earlier["seats"]
            ):
                changes += 1
    assert changes >= 20


def test_first_subscription_starts_at_or_after_signup(rows):
    signup = {c["id"]: c["signup_date"] for c in rows["customers"]}
    for customer_id, subs in _subs_by_customer(rows).items():
        assert subs[0]["start_date"] >= signup[customer_id]


def test_subscription_dates_in_period(rows):
    for sub in rows["subscriptions"]:
        assert _in_period(sub["start_date"]), sub
        if sub["end_date"] is not None:
            assert sub["end_date"] <= PERIOD_END, sub


def test_both_churned_and_active_customers_exist(rows):
    latest = {cid: subs[-1] for cid, subs in _subs_by_customer(rows).items()}
    churned = sum(1 for s in latest.values() if s["end_date"] is not None)
    assert 0.05 * len(latest) < churned < 0.8 * len(latest)


def test_seats_are_positive_integers(rows):
    assert all(isinstance(s["seats"], int) and s["seats"] >= 1 for s in rows["subscriptions"])


def _effective_price(plan_name: str, start: date) -> Decimal:
    if plan_name == "Team" and start >= TEAM_PRICE_CHANGE:
        return TEAM_NEW_PRICE
    return PLANS[plan_name][1]


def test_mrr_follows_the_price_list_and_the_team_price_rise(rows):
    """Team subscriptions starting from 2025-06-01 (new or renewing) are priced at 119.00,
    earlier ones at 99.00; every other plan at its list price. The price is either per
    seat or flat; the same rule must hold for every subscription."""
    plan_name = {p["id"]: p["name"] for p in rows["plans"]}
    per_seat = flat = 0
    for sub in rows["subscriptions"]:
        price = _effective_price(plan_name[sub["plan_id"]], sub["start_date"])
        if sub["mrr"] == price * sub["seats"]:
            per_seat += 1
        if sub["mrr"] == price:
            flat += 1
    n = len(rows["subscriptions"])
    assert per_seat == n or flat == n


def test_team_price_rise_is_present(rows):
    plan_name = {p["id"]: p["name"] for p in rows["plans"]}
    team = [s for s in rows["subscriptions"] if plan_name[s["plan_id"]] == "Team"]
    after = [s for s in team if s["start_date"] >= TEAM_PRICE_CHANGE]
    before = [s for s in team if s["start_date"] < TEAM_PRICE_CHANGE]
    assert len(after) >= 20 and len(before) >= 20


# --------------------------------------------------------------------------------------
# invoices and payments
# --------------------------------------------------------------------------------------


def test_invoices_belong_to_active_subscription_months(rows):
    subs = {s["id"]: s for s in rows["subscriptions"]}
    per_month = Counter()
    for inv in rows["invoices"]:
        sub = subs[inv["subscription_id"]]
        assert inv["customer_id"] == sub["customer_id"]
        assert inv["issued_on"] >= sub["start_date"]
        assert sub["end_date"] is None or inv["issued_on"] < sub["end_date"]
        assert _in_period(inv["issued_on"])
        assert inv["due_on"] >= inv["issued_on"]
        assert inv["amount"] == sub["mrr"]
        assert inv["status"] in INVOICE_STATUSES
        per_month[(inv["subscription_id"], inv["issued_on"].year, inv["issued_on"].month)] += 1
    assert max(per_month.values()) == 1, "one invoice per subscription month"
    ids = [i["id"] for i in rows["invoices"]]
    assert len(ids) == len(set(ids))


def test_every_subscription_is_invoiced(rows):
    invoiced = {inv["subscription_id"] for inv in rows["invoices"]}
    long_enough = [
        s
        for s in rows["subscriptions"]
        if s["end_date"] is None or (s["end_date"] - s["start_date"]).days >= 31
    ]
    assert all(s["id"] in invoiced for s in long_enough)


def test_invoice_count_matches_active_months(rows):
    """A subscription active for k whole months has about k invoices."""
    counts = Counter(inv["subscription_id"] for inv in rows["invoices"])
    for sub in rows["subscriptions"]:
        end = sub["end_date"] or date(2026, 1, 1)
        months = (end.year - sub["start_date"].year) * 12 + end.month - sub["start_date"].month
        assert months - 1 <= counts[sub["id"]] <= months + 1, sub


def test_invoice_statuses(rows):
    statuses = Counter(inv["status"] for inv in rows["invoices"])
    assert set(statuses) <= INVOICE_STATUSES
    assert statuses["paid"] > 0.5 * len(rows["invoices"])


def test_payments_reference_invoices(rows):
    invoices = {inv["id"]: inv for inv in rows["invoices"]}
    ids = [p["id"] for p in rows["payments"]]
    assert len(ids) == len(set(ids))
    for pay in rows["payments"]:
        inv = invoices[pay["invoice_id"]]
        assert pay["paid_on"] >= inv["issued_on"]
        assert _in_period(pay["paid_on"])
        assert Decimal("0") < pay["amount"] <= inv["amount"]


def test_paid_invoices_have_payments(rows):
    paid_ids = {inv["id"] for inv in rows["invoices"] if inv["status"] == "paid"}
    paid_total = defaultdict(Decimal)
    for pay in rows["payments"]:
        paid_total[pay["invoice_id"]] += pay["amount"]
    invoices = {inv["id"]: inv for inv in rows["invoices"]}
    for invoice_id in paid_ids:
        assert paid_total[invoice_id] == invoices[invoice_id]["amount"], invoice_id
    void_ids = {inv["id"] for inv in rows["invoices"] if inv["status"] == "void"}
    assert not void_ids & set(paid_total)


# --------------------------------------------------------------------------------------
# support tickets
# --------------------------------------------------------------------------------------


def test_tickets(rows):
    customers = {c["id"]: c for c in rows["customers"]}
    assert len(rows["support_tickets"]) >= 500
    ids = [t["id"] for t in rows["support_tickets"]]
    assert len(ids) == len(set(ids))
    for t in rows["support_tickets"]:
        assert t["customer_id"] in customers
        assert t["priority"] in PRIORITIES
        assert t["category"] in CATEGORIES
        assert isinstance(t["opened_at"], datetime)
        assert _in_period(t["opened_at"].date())
        assert t["opened_at"].date() >= customers[t["customer_id"]]["signup_date"]
        if t["closed_at"] is not None:
            assert t["closed_at"] > t["opened_at"]
            assert _in_period(t["closed_at"].date())
    assert {t["priority"] for t in rows["support_tickets"]} == PRIORITIES
    assert {t["category"] for t in rows["support_tickets"]} == CATEGORIES
    assert any(t["closed_at"] is None for t in rows["support_tickets"])


# --------------------------------------------------------------------------------------
# Planted patterns (SPEC §1)
# --------------------------------------------------------------------------------------


def test_pattern_team_price_rise_lifts_smb_churn(oracle):
    baseline = [oracle.segment_churn_rate(m, "smb") for m in month_range("2025-01", "2025-05")]
    assert all(rate is not None for rate in baseline)
    average = sum(baseline) / len(baseline)
    assert average > 0
    for month in ("2025-06", "2025-07", "2025-08"):
        rate = oracle.segment_churn_rate(month, "smb")
        assert rate >= Decimal("1.5") * average, (month, rate, average)


def test_pattern_german_enterprise_growth(oracle):
    start = oracle.enterprise_mrr_by_country("2024-12")
    end = oracle.enterprise_mrr_by_country("2025-12")
    assert start.get("DE", 0) > 0
    de_growth = end.get("DE", 0) / start["DE"]
    assert de_growth >= 2
    others = {c: end.get(c, 0) / v for c, v in start.items() if c != "DE" and v > 0}
    assert others, "other countries must have enterprise MRR at the end of 2024-12"
    assert all(de_growth > g for g in others.values()), (de_growth, others)


def test_pattern_support_backlog(oracle):
    for by in ("closed_at", "opened_at"):
        q2 = oracle.median_resolution_hours_between(date(2025, 4, 1), date(2025, 7, 1), by=by)
        q3 = oracle.median_resolution_hours_between(date(2025, 7, 1), date(2025, 10, 1), by=by)
        assert q3 >= 1.5 * q2, (by, q2, q3)


def test_pattern_partner_retention(oracle):
    churn = oracle.twelve_month_churn_by_channel(2024)
    assert set(churn) == CHANNELS
    partner = churn["partner"]
    assert all(partner < rate for channel, rate in churn.items() if channel != "partner"), churn


def test_patterns_use_months_inside_the_data(oracle):
    """Sanity: the oracle sees real activity in the months the patterns are about."""
    assert oracle.value("active_customers", "2025-06")[None] > 100
    assert oracle.value("mrr", "2024-12")[None] > 0
    assert month_start("2025-06") == TEAM_PRICE_CHANGE
