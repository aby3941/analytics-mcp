"""Deterministic synthetic data for Brightdesk, a fictional B2B helpdesk SaaS (SPEC §1).

`generate()` is pure: every random choice comes from one `random.Random(seed)`, so the same
seed always yields the same company. `load()` writes it to schema `saas` and
`create_readonly_role()` creates the role the MCP server connects as.

Four patterns are planted for the agent eval to find:

1. Team price rise: Team costs 119.00 instead of 99.00 for subscriptions starting on or
   after 2025-06-01, and Team customers churn much more at their June-August 2025 renewals.
2. German enterprise growth: a Berlin sales office opens in 2025, so far more German
   sign-ups in 2025 are enterprise accounts on the Enterprise plan.
3. Support backlog: tickets opened in Q3 2025 take about 2.5 times longer to resolve.
4. Partner retention: customers from the partner channel churn far less.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import NamedTuple, TypeVar

import psycopg
from psycopg import sql

SCHEMA = "saas"

_T = TypeVar("_T")

PERIOD_START = date(2024, 1, 1)
PERIOD_END = date(2025, 12, 31)
_PERIOD_END_TS = datetime(2026, 1, 1, tzinfo=UTC)  # exclusive end of the data, in UTC

TEAM_PRICE_CHANGE = date(2025, 6, 1)
TEAM_NEW_PRICE = Decimal("119.00")


# --------------------------------------------------------------------------------------
# Rows (fields in table column order) and the dataset
# --------------------------------------------------------------------------------------


class Plan(NamedTuple):
    id: int
    name: str
    tier: str
    monthly_price: Decimal


class Customer(NamedTuple):
    id: int
    name: str
    country: str
    segment: str
    acquisition_channel: str
    signup_date: date


class Subscription(NamedTuple):
    id: int
    customer_id: int
    plan_id: int
    seats: int
    mrr: Decimal
    start_date: date
    end_date: date | None


class Invoice(NamedTuple):
    id: int
    customer_id: int
    subscription_id: int
    issued_on: date
    due_on: date
    amount: Decimal
    status: str


class Payment(NamedTuple):
    id: int
    invoice_id: int
    paid_on: date
    amount: Decimal


class SupportTicket(NamedTuple):
    id: int
    customer_id: int
    opened_at: datetime
    closed_at: datetime | None
    priority: str
    category: str


@dataclass(frozen=True)
class Dataset:
    """One tuple of rows per table, each ordered by id."""

    plans: tuple[Plan, ...]
    customers: tuple[Customer, ...]
    subscriptions: tuple[Subscription, ...]
    invoices: tuple[Invoice, ...]
    payments: tuple[Payment, ...]
    support_tickets: tuple[SupportTicket, ...]

    def tables(self) -> Iterator[tuple[str, Sequence[NamedTuple]]]:
        """(table, rows) in foreign-key order."""
        for table in TABLES:
            yield table, getattr(self, table)


TABLES: tuple[str, ...] = (
    "plans",
    "customers",
    "subscriptions",
    "invoices",
    "payments",
    "support_tickets",
)

_ROW_TYPES: dict[str, type[NamedTuple]] = {
    "plans": Plan,
    "customers": Customer,
    "subscriptions": Subscription,
    "invoices": Invoice,
    "payments": Payment,
    "support_tickets": SupportTicket,
}


# --------------------------------------------------------------------------------------
# The business model
# --------------------------------------------------------------------------------------

PLANS: tuple[Plan, ...] = (
    Plan(1, "Starter", "self_serve", Decimal("29.00")),
    Plan(2, "Team", "self_serve", Decimal("99.00")),
    Plan(3, "Business", "sales_led", Decimal("299.00")),
    Plan(4, "Enterprise", "sales_led", Decimal("999.00")),
)
_PLAN_BY_ID = {plan.id: plan for plan in PLANS}
_TEAM = 2
_SEAT_RANGE = {1: (1, 3), 2: (2, 10), 3: (5, 50), 4: (25, 250)}

_Weights = tuple[tuple[str, float], ...]

_COUNTRY_WEIGHTS: _Weights = (
    ("US", 28), ("GB", 14), ("DE", 11), ("FR", 9), ("NL", 7),
    ("IE", 5), ("SE", 6), ("ES", 7), ("IN", 7), ("AU", 6),
)  # fmt: skip
_SEGMENT_WEIGHTS: _Weights = (("smb", 0.58), ("mid_market", 0.30), ("enterprise", 0.12))
# Pattern 2: in 2025 the enterprise sales team moves to a new Berlin office. Germany signs up
# more customers, far more of them enterprise accounts, and other countries fewer of them.
_COUNTRY_WEIGHTS_2025: _Weights = tuple(
    (country, 16 if country == "DE" else weight) for country, weight in _COUNTRY_WEIGHTS
)
_SEGMENT_WEIGHTS_2025: dict[bool, _Weights] = {
    True: (("smb", 0.35), ("mid_market", 0.20), ("enterprise", 0.45)),
    False: (("smb", 0.62), ("mid_market", 0.32), ("enterprise", 0.06)),
}
_CHANNEL_WEIGHTS: dict[str, _Weights] = {
    "smb": (("organic", 0.40), ("paid_search", 0.35), ("partner", 0.15), ("outbound", 0.10)),
    "mid_market": (
        ("organic", 0.30), ("paid_search", 0.25), ("partner", 0.20), ("outbound", 0.25),
    ),
    "enterprise": (
        ("organic", 0.15), ("paid_search", 0.10), ("partner", 0.25), ("outbound", 0.50),
    ),
}  # fmt: skip
_FIRST_PLAN_WEIGHTS: dict[str, tuple[tuple[int, float], ...]] = {
    "smb": ((1, 0.55), (2, 0.45)),
    "mid_market": ((2, 0.40), (3, 0.60)),
    "enterprise": ((3, 0.10), (4, 0.90)),
}

# Churn probability at each monthly renewal, by segment, scaled by channel (pattern 4:
# partner-referred customers are onboarded by their partner and stay much longer).
_BASE_CHURN = {"smb": 0.022, "mid_market": 0.013, "enterprise": 0.007}
_CHANNEL_CHURN_FACTOR = {"organic": 1.0, "paid_search": 1.25, "partner": 0.35, "outbound": 1.1}
# Pattern 1: extra churn probability for Team customers renewing in June-August 2025.
_PRICE_SHOCK_CHURN = 0.10
_PRICE_SHOCK_END = date(2025, 8, 31)

# Plan or seat changes at a renewal (cumulative probabilities).
_UPGRADE = 0.012
_DOWNGRADE = _UPGRADE + 0.004
_SEAT_CHANGE = _DOWNGRADE + 0.025

# Support tickets per active month, by segment.
_TICKETS_PER_MONTH = {"smb": 0.3, "mid_market": 0.6, "enterprise": 1.2}
_PRIORITY_WEIGHTS: _Weights = (("low", 0.30), ("normal", 0.45), ("high", 0.18), ("urgent", 0.07))
_CATEGORY_WEIGHTS: _Weights = (
    ("billing", 0.20), ("bug", 0.30), ("how_to", 0.35), ("feature_request", 0.15),
)  # fmt: skip
_MEDIAN_RESOLUTION_HOURS = {"urgent": 4.0, "high": 10.0, "normal": 22.0, "low": 40.0}
_RESOLUTION_SPREAD = 0.8  # sigma of the log-normal resolution time
_NEVER_CLOSED = {"feature_request": 0.10}
_NEVER_CLOSED_DEFAULT = 0.01
# Pattern 3: tickets opened in Q3 2025 wait much longer.
_BACKLOG_START = datetime(2025, 7, 1, tzinfo=UTC)
_BACKLOG_END = datetime(2025, 10, 1, tzinfo=UTC)
_BACKLOG_FACTOR = 2.5

_NAME_FIRST = (
    "Acme", "Apex", "Aurora", "Beacon", "Birch", "Bluebell", "Bright", "Cedar", "Cobalt",
    "Copper", "Crest", "Delta", "Echo", "Ember", "Falcon", "Fern", "Golden", "Granite",
    "Harbor", "Iron", "Juniper", "Kestrel", "Lumen", "Maple", "Meridian", "Nimbus", "Northwind",
    "Oak", "Onyx", "Orbit", "Pine", "Quartz", "Raven", "River", "Sage", "Silver", "Summit",
    "Tidal", "Vertex", "Willow",
)  # fmt: skip
_NAME_SECOND = (
    "Analytics", "Bikes", "Cloud", "Clinics", "Coffee", "Consulting", "Dynamics", "Energy",
    "Foods", "Freight", "Games", "Health", "Labs", "Logistics", "Media", "Motors", "Networks",
    "Outdoors", "Pay", "Robotics", "Software", "Studio", "Systems", "Telecom", "Travel",
    "Ventures", "Works",
)  # fmt: skip
_NAME_SUFFIX = {
    "US": "Inc", "GB": "Ltd", "DE": "GmbH", "FR": "SAS", "NL": "B.V.", "IE": "Ltd",
    "SE": "AB", "ES": "S.L.", "IN": "Pvt Ltd", "AU": "Pty Ltd",
}  # fmt: skip


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------


class _Term(NamedTuple):
    """A subscription before ids are assigned."""

    customer_id: int
    plan_id: int
    seats: int
    start_date: date
    end_date: date | None


def generate(seed: int = 42) -> Dataset:
    """Generate the whole company in memory. Pure and deterministic for a given seed."""
    rng = random.Random(seed)
    customers = _customers(rng)
    subscriptions = _subscriptions(rng, customers)
    invoices, payments = _billing(rng, subscriptions)
    tickets = _support_tickets(rng, customers, subscriptions)
    return Dataset(
        plans=PLANS,
        customers=tuple(customers),
        subscriptions=tuple(subscriptions),
        invoices=tuple(invoices),
        payments=tuple(payments),
        support_tickets=tuple(tickets),
    )


def _price(plan_id: int, start: date) -> Decimal:
    """The monthly price actually charged for a subscription starting on `start`."""
    if plan_id == _TEAM and start >= TEAM_PRICE_CHANGE:
        return TEAM_NEW_PRICE
    return _PLAN_BY_ID[plan_id].monthly_price


def _add_months(day: date, months: int) -> date:
    """The same day `months` later, clamped to the end of a shorter month."""
    index = day.year * 12 + day.month - 1 + months
    year, month = divmod(index, 12)
    month += 1
    return date(year, month, min(day.day, _days_in_month(year, month)))


def _days_in_month(year: int, month: int) -> int:
    following = date(year + month // 12, month % 12 + 1, 1)
    return (following - timedelta(days=1)).day


def _pick(rng: random.Random, weights: Sequence[tuple[_T, float]]) -> _T:
    values = [value for value, _ in weights]
    return rng.choices(values, [weight for _, weight in weights])[0]


# -- customers -------------------------------------------------------------------------


def _customers(rng: random.Random) -> list[Customer]:
    used_names: set[str] = set()
    customers = []
    for customer_id, signup in enumerate(sorted(_signup_dates(rng)), start=1):
        country = _pick(rng, _COUNTRY_WEIGHTS_2025 if signup.year == 2025 else _COUNTRY_WEIGHTS)
        segment = _pick(rng, _segment_weights(country, signup))
        channel = _pick(rng, _CHANNEL_WEIGHTS[segment])
        name = _company_name(rng, country, used_names)
        customers.append(Customer(customer_id, name, country, segment, channel, signup))
    return customers


def _segment_weights(country: str, signup: date) -> _Weights:
    if signup.year == 2025:
        return _SEGMENT_WEIGHTS_2025[country == "DE"]
    return _SEGMENT_WEIGHTS


def _signup_dates(rng: random.Random) -> list[date]:
    """About 1,500 sign-ups, growing from ~48 to ~80 a month over the two years."""
    dates = []
    for index in range(24):
        first = _add_months(PERIOD_START, index)
        expected = 48 + 1.4 * index
        count = round(expected * rng.uniform(0.85, 1.15))
        days = _days_in_month(first.year, first.month)
        dates.extend(first + timedelta(days=rng.randrange(days)) for _ in range(count))
    return dates


def _company_name(rng: random.Random, country: str, used: set[str]) -> str:
    while True:
        name = f"{rng.choice(_NAME_FIRST)} {rng.choice(_NAME_SECOND)} {_NAME_SUFFIX[country]}"
        if name not in used:
            used.add(name)
            return name


# -- subscriptions ---------------------------------------------------------------------


def _subscriptions(rng: random.Random, customers: Sequence[Customer]) -> list[Subscription]:
    terms = [term for customer in customers for term in _lifecycle(rng, customer)]
    terms.sort(key=lambda t: (t.start_date, t.customer_id))
    return [
        Subscription(
            id=number,
            customer_id=t.customer_id,
            plan_id=t.plan_id,
            seats=t.seats,
            mrr=_price(t.plan_id, t.start_date),
            start_date=t.start_date,
            end_date=t.end_date,
        )
        for number, t in enumerate(terms, start=1)
    ]


def _lifecycle(rng: random.Random, customer: Customer) -> list[_Term]:
    """Back-to-back subscriptions from sign-up until churn or the end of the data.

    At each monthly renewal the customer may churn, change plan or seats, or (on Team, from
    the price change on) renew at the new price; each change ends one term on the renewal
    day and starts the next on the same day.
    """
    plan_id = _pick(rng, _FIRST_PLAN_WEIGHTS[customer.segment])
    seats = rng.randint(*_SEAT_RANGE[plan_id])
    start = customer.signup_date
    terms = []
    for months in range(1, 25):
        renewal = _add_months(customer.signup_date, months)
        if renewal > PERIOD_END:
            break
        if rng.random() < _churn_probability(customer, plan_id, renewal):
            terms.append(_Term(customer.id, plan_id, seats, start, renewal))
            return terms
        new_plan, new_seats = _plan_change(rng, plan_id, seats)
        changed = (new_plan, new_seats) != (plan_id, seats)
        repriced = _price(plan_id, renewal) != _price(plan_id, start)
        if changed or repriced:
            terms.append(_Term(customer.id, plan_id, seats, start, renewal))
            plan_id, seats, start = new_plan, new_seats, renewal
    terms.append(_Term(customer.id, plan_id, seats, start, None))
    return terms


def _churn_probability(customer: Customer, plan_id: int, renewal: date) -> float:
    probability = _BASE_CHURN[customer.segment]
    if plan_id == _TEAM and TEAM_PRICE_CHANGE <= renewal <= _PRICE_SHOCK_END:
        probability += _PRICE_SHOCK_CHURN
    return probability * _CHANNEL_CHURN_FACTOR[customer.acquisition_channel]


def _plan_change(rng: random.Random, plan_id: int, seats: int) -> tuple[int, int]:
    roll = rng.random()
    if roll < _UPGRADE and plan_id < len(PLANS):
        return plan_id + 1, _clamp_seats(plan_id + 1, seats)
    if _UPGRADE <= roll < _DOWNGRADE and plan_id > 1:
        return plan_id - 1, _clamp_seats(plan_id - 1, seats)
    if _DOWNGRADE <= roll < _SEAT_CHANGE:
        step = rng.randint(1, max(1, seats // 4)) * rng.choice((-1, 1))
        return plan_id, _clamp_seats(plan_id, seats + step)
    return plan_id, seats


def _clamp_seats(plan_id: int, seats: int) -> int:
    low, high = _SEAT_RANGE[plan_id]
    return min(max(seats, low), high)


# -- invoices and payments -------------------------------------------------------------


class _Bill(NamedTuple):
    issued_on: date
    subscription: Subscription
    status: str
    paid_on: date | None


def _billing(
    rng: random.Random, subscriptions: Sequence[Subscription]
) -> tuple[list[Invoice], list[Payment]]:
    """One invoice per subscription month; paid invoices get one payment in full."""
    bills = [
        _bill(rng, sub, issued_on) for sub in subscriptions for issued_on in _billing_dates(sub)
    ]
    bills.sort(key=lambda b: (b.issued_on, b.subscription.id))
    invoices = []
    paid: list[tuple[date, int, Decimal]] = []
    for number, bill in enumerate(bills, start=1):
        sub = bill.subscription
        invoices.append(
            Invoice(
                id=number,
                customer_id=sub.customer_id,
                subscription_id=sub.id,
                issued_on=bill.issued_on,
                due_on=bill.issued_on + timedelta(days=_payment_terms_days(sub.plan_id)),
                amount=sub.mrr,
                status=bill.status,
            )
        )
        if bill.paid_on is not None:
            paid.append((bill.paid_on, number, sub.mrr))
    paid.sort()
    payments = [
        Payment(id=number, invoice_id=invoice_id, paid_on=paid_on, amount=amount)
        for number, (paid_on, invoice_id, amount) in enumerate(paid, start=1)
    ]
    return invoices, payments


def _billing_dates(sub: Subscription) -> Iterator[date]:
    months = 0
    while True:
        issued_on = _add_months(sub.start_date, months)
        if issued_on > PERIOD_END or (sub.end_date is not None and issued_on >= sub.end_date):
            return
        yield issued_on
        months += 1


def _self_serve(plan_id: int) -> bool:
    return _PLAN_BY_ID[plan_id].tier == "self_serve"


def _payment_terms_days(plan_id: int) -> int:
    return 14 if _self_serve(plan_id) else 30


def _bill(rng: random.Random, sub: Subscription, issued_on: date) -> _Bill:
    """Self-serve plans pay by card within days; sales-led plans by bank transfer later.
    A few invoices are voided or left unpaid, and those not paid by the end of the data
    stay open."""
    roll = rng.random()
    if roll < 0.02:
        return _Bill(issued_on, sub, "void", None)
    if roll < 0.05:
        return _Bill(issued_on, sub, "open", None)
    delay = rng.randint(0, 2) if _self_serve(sub.plan_id) else rng.randint(3, 35)
    paid_on = issued_on + timedelta(days=delay)
    if paid_on > PERIOD_END:
        return _Bill(issued_on, sub, "open", None)
    return _Bill(issued_on, sub, "paid", paid_on)


# -- support tickets -------------------------------------------------------------------


class _TicketDraft(NamedTuple):
    opened_at: datetime
    customer_id: int
    closed_at: datetime | None
    priority: str
    category: str


def _support_tickets(
    rng: random.Random, customers: Sequence[Customer], subscriptions: Sequence[Subscription]
) -> list[SupportTicket]:
    windows = _subscribed_windows(subscriptions)
    drafts = [
        draft
        for customer in customers
        for draft in _customer_tickets(rng, customer, *windows[customer.id])
    ]
    drafts.sort(key=lambda d: (d.opened_at, d.customer_id))
    return [
        SupportTicket(number, d.customer_id, d.opened_at, d.closed_at, d.priority, d.category)
        for number, d in enumerate(drafts, start=1)
    ]


def _subscribed_windows(subscriptions: Sequence[Subscription]) -> dict[int, tuple[date, date]]:
    """customer_id -> (first start, exclusive end), with open subscriptions ending with the
    data."""
    windows: dict[int, tuple[date, date]] = {}
    for sub in subscriptions:
        end = sub.end_date or PERIOD_END + timedelta(days=1)
        first, last = windows.get(sub.customer_id, (sub.start_date, end))
        windows[sub.customer_id] = (min(first, sub.start_date), max(last, end))
    return windows


def _customer_tickets(
    rng: random.Random, customer: Customer, start: date, end: date
) -> Iterator[_TicketDraft]:
    """A Poisson stream of tickets while the customer is subscribed."""
    per_day = _TICKETS_PER_MONTH[customer.segment] * 12 / 365
    opened_at = _utc_midnight(start)
    stop = _utc_midnight(end)
    while True:
        opened_at += timedelta(seconds=round(rng.expovariate(per_day) * 86_400))
        if opened_at >= stop:
            return
        priority = _pick(rng, _PRIORITY_WEIGHTS)
        category = _pick(rng, _CATEGORY_WEIGHTS)
        closed_at = _closed_at(rng, opened_at, priority, category)
        yield _TicketDraft(opened_at, customer.id, closed_at, priority, category)


def _closed_at(
    rng: random.Random, opened_at: datetime, priority: str, category: str
) -> datetime | None:
    hours = rng.lognormvariate(math.log(_MEDIAN_RESOLUTION_HOURS[priority]), _RESOLUTION_SPREAD)
    if _BACKLOG_START <= opened_at < _BACKLOG_END:
        hours *= _BACKLOG_FACTOR
    abandoned = rng.random() < _NEVER_CLOSED.get(category, _NEVER_CLOSED_DEFAULT)
    closed_at = opened_at + timedelta(seconds=max(60, round(hours * 3600)))
    if abandoned or closed_at >= _PERIOD_END_TS:
        return None
    return closed_at


def _utc_midnight(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


# --------------------------------------------------------------------------------------
# Loading into Postgres
# --------------------------------------------------------------------------------------

_DDL: tuple[str, ...] = (
    """CREATE TABLE {schema}.plans (
        id            smallint PRIMARY KEY,
        name          text NOT NULL UNIQUE,
        tier          text NOT NULL CHECK (tier IN ('self_serve', 'sales_led')),
        monthly_price numeric(10,2) NOT NULL CHECK (monthly_price > 0)
    )""",
    """CREATE TABLE {schema}.customers (
        id                  integer PRIMARY KEY,
        name                text NOT NULL,
        country             text NOT NULL CHECK (country ~ '^[A-Z]{{2}}$'),
        segment             text NOT NULL CHECK (segment IN ('smb', 'mid_market', 'enterprise')),
        acquisition_channel text NOT NULL
            CHECK (acquisition_channel IN ('organic', 'paid_search', 'partner', 'outbound')),
        signup_date         date NOT NULL
    )""",
    """CREATE TABLE {schema}.subscriptions (
        id          integer PRIMARY KEY,
        customer_id integer NOT NULL REFERENCES {schema}.customers (id),
        plan_id     smallint NOT NULL REFERENCES {schema}.plans (id),
        seats       integer NOT NULL CHECK (seats > 0),
        mrr         numeric(10,2) NOT NULL CHECK (mrr >= 0),
        start_date  date NOT NULL,
        end_date    date CHECK (end_date > start_date)
    )""",
    """CREATE TABLE {schema}.invoices (
        id              integer PRIMARY KEY,
        customer_id     integer NOT NULL REFERENCES {schema}.customers (id),
        subscription_id integer NOT NULL REFERENCES {schema}.subscriptions (id),
        issued_on       date NOT NULL,
        due_on          date NOT NULL CHECK (due_on >= issued_on),
        amount          numeric(10,2) NOT NULL CHECK (amount >= 0),
        status          text NOT NULL CHECK (status IN ('paid', 'open', 'void'))
    )""",
    """CREATE TABLE {schema}.payments (
        id         integer PRIMARY KEY,
        invoice_id integer NOT NULL REFERENCES {schema}.invoices (id),
        paid_on    date NOT NULL,
        amount     numeric(10,2) NOT NULL CHECK (amount > 0)
    )""",
    """CREATE TABLE {schema}.support_tickets (
        id          integer PRIMARY KEY,
        customer_id integer NOT NULL REFERENCES {schema}.customers (id),
        opened_at   timestamptz NOT NULL,
        closed_at   timestamptz CHECK (closed_at > opened_at),
        priority    text NOT NULL CHECK (priority IN ('low', 'normal', 'high', 'urgent')),
        category    text NOT NULL
            CHECK (category IN ('billing', 'bug', 'how_to', 'feature_request'))
    )""",
)

_INDEXES: tuple[tuple[str, str], ...] = (
    ("subscriptions", "customer_id"),
    ("subscriptions", "plan_id"),
    ("subscriptions", "start_date, end_date"),
    ("invoices", "customer_id"),
    ("invoices", "subscription_id"),
    ("invoices", "issued_on"),
    ("payments", "invoice_id"),
    ("payments", "paid_on"),
    ("support_tickets", "customer_id"),
    ("support_tickets", "opened_at"),
    ("support_tickets", "closed_at"),
)

# table -> (table comment, {column: comment}); shown to the AI by list_tables/describe_table.
_COMMENTS: dict[str, tuple[str, dict[str, str]]] = {
    "plans": (
        "The four Brightdesk plans and their list prices. The price a customer actually pays "
        "is subscriptions.mrr.",
        {
            "id": "Plan id.",
            "name": "Plan name: Starter, Team, Business or Enterprise.",
            "tier": "self_serve (bought online, paid by card) or sales_led (sold by the sales "
            "team, paid by bank transfer).",
            "monthly_price": "Original list price per account per month in EUR (flat, not per "
            "seat). Team subscriptions starting on or after 2025-06-01 cost 119.00 instead of "
            "99.00; see subscriptions.mrr.",
        },
    ),
    "customers": (
        "One row per customer company.",
        {
            "id": "Customer id.",
            "name": "Company name (fictional).",
            "country": "ISO 3166-1 alpha-2 country code: US, GB, DE, FR, NL, IE, SE, ES, IN or AU.",
            "segment": "Company size segment: smb, mid_market or enterprise.",
            "acquisition_channel": "How the customer found us: organic, paid_search, partner "
            "or outbound.",
            "signup_date": "Day the customer signed up; their first subscription starts that day.",
        },
    ),
    "subscriptions": (
        "Subscription periods. A customer has exactly one active subscription at a time: a "
        "plan, seat or price change ends one subscription on day D and starts the next on "
        "day D. A subscription is active on day X when start_date <= X and (end_date IS NULL "
        "OR end_date > X). A customer has churned when their latest subscription has an "
        "end_date.",
        {
            "id": "Subscription id.",
            "customer_id": "The customer (customers.id).",
            "plan_id": "The plan (plans.id).",
            "seats": "Number of agent seats in use.",
            "mrr": "Monthly recurring revenue in EUR actually charged for this subscription "
            "(flat per account, not per seat).",
            "start_date": "First day the subscription is active.",
            "end_date": "Day the subscription stops (exclusive: not active on this day). NULL "
            "while it is still running.",
        },
    ),
    "invoices": (
        "One invoice per subscription per month, issued on the monthly renewal day.",
        {
            "id": "Invoice id.",
            "customer_id": "The customer (customers.id).",
            "subscription_id": "The subscription billed (subscriptions.id).",
            "issued_on": "Day the invoice was issued.",
            "due_on": "Payment due date: 14 days after issue for self-serve plans, 30 for "
            "sales-led plans.",
            "amount": "Amount billed in EUR; equals the subscription's mrr.",
            "status": "paid (paid in full), open (not paid yet) or void (cancelled, never paid).",
        },
    ),
    "payments": (
        "Payments received. A paid invoice has payments totalling its amount; open and void "
        "invoices have none.",
        {
            "id": "Payment id.",
            "invoice_id": "The invoice paid (invoices.id).",
            "paid_on": "Day the money arrived.",
            "amount": "Amount paid in EUR.",
        },
    ),
    "support_tickets": (
        "Customer support tickets. Timestamps are in UTC.",
        {
            "id": "Ticket id.",
            "customer_id": "The customer who opened it (customers.id).",
            "opened_at": "When the ticket was opened.",
            "closed_at": "When the ticket was resolved; NULL while it is still open.",
            "priority": "low, normal, high or urgent.",
            "category": "billing, bug, how_to or feature_request.",
        },
    ),
}


def load(conn: psycopg.Connection, dataset: Dataset) -> None:
    """Replace schema `saas` with the dataset: drop and create it, create the tables with
    their comments and indexes, and bulk-insert every row with COPY.

    Runs in the caller's transaction; the caller commits.
    """
    schema = sql.Identifier(SCHEMA)
    conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(schema))
    conn.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
    conn.execute(
        sql.SQL("COMMENT ON SCHEMA {} IS {}").format(
            schema, sql.Literal("Brightdesk, a fictional B2B helpdesk SaaS company, 2024-2025.")
        )
    )
    for statement in _DDL:
        conn.execute(sql.SQL(statement).format(schema=schema))
    for table, columns in _INDEXES:
        conn.execute(
            sql.SQL("CREATE INDEX ON {}.{} ({})").format(
                schema, sql.Identifier(table), sql.SQL(columns)
            )
        )
    _comment_tables(conn)
    for table, rows in dataset.tables():
        _copy(conn, table, rows)


def _comment_tables(conn: psycopg.Connection) -> None:
    for table, (table_comment, column_comments) in _COMMENTS.items():
        relation = sql.Identifier(SCHEMA, table)
        conn.execute(
            sql.SQL("COMMENT ON TABLE {} IS {}").format(relation, sql.Literal(table_comment))
        )
        for column, comment in column_comments.items():
            conn.execute(
                sql.SQL("COMMENT ON COLUMN {} IS {}").format(
                    sql.Identifier(SCHEMA, table, column), sql.Literal(comment)
                )
            )


def _copy(conn: psycopg.Connection, table: str, rows: Sequence[NamedTuple]) -> None:
    columns = sql.SQL(", ").join(map(sql.Identifier, _ROW_TYPES[table]._fields))
    statement = sql.SQL("COPY {} ({}) FROM STDIN").format(sql.Identifier(SCHEMA, table), columns)
    with conn.cursor() as cursor, cursor.copy(statement) as copy:
        for row in rows:
            copy.write_row(row)


_TEMP_FILE_LIMIT = "256MB"


def create_readonly_role(conn: psycopg.Connection, role: str, password: str) -> None:
    """Create or refresh a login role that can read the tables in `saas` and nothing else.

    Idempotent: an existing role gets the new password and loses its role memberships and
    any other privileges on this database, schema `saas` and its tables. Temporary tables
    and CREATE on schema public are revoked from PUBLIC on this (dedicated) database, so
    the role cannot create anything, and its temporary files (large sorts) are capped.
    Runs in the caller's transaction; the caller commits.
    """
    name = sql.Identifier(role)
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone()
    verb = sql.SQL("ALTER ROLE" if exists else "CREATE ROLE")
    conn.execute(
        sql.SQL(
            "{} {} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS "
            "PASSWORD {}"
        ).format(verb, name, sql.Literal(password))
    )
    conn.execute(
        sql.SQL("ALTER ROLE {} SET temp_file_limit = {}").format(
            name, sql.Literal(_TEMP_FILE_LIMIT)
        )
    )
    memberships = conn.execute(
        "SELECT g.rolname, b.rolname FROM pg_auth_members m "
        "JOIN pg_roles g ON g.oid = m.roleid JOIN pg_roles b ON b.oid = m.grantor "
        "JOIN pg_roles r ON r.oid = m.member WHERE r.rolname = %s",
        (role,),
    ).fetchall()
    for granted, grantor in memberships:
        conn.execute(
            sql.SQL("REVOKE {} FROM {} GRANTED BY {}").format(
                sql.Identifier(granted), name, sql.Identifier(grantor)
            )
        )
    database = sql.Identifier(conn.execute("SELECT current_database()").fetchone()[0])
    schema = sql.Identifier(SCHEMA)
    conn.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM {}").format(database, name))
    conn.execute(sql.SQL("REVOKE TEMPORARY ON DATABASE {} FROM PUBLIC").format(database))
    conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(database, name))
    for grantee in (name, sql.SQL("PUBLIC")):
        conn.execute(sql.SQL("REVOKE CREATE ON SCHEMA public FROM {}").format(grantee))
    conn.execute(sql.SQL("REVOKE ALL ON SCHEMA {} FROM {}").format(schema, name))
    conn.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(schema, name))
    conn.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA {} FROM {}").format(schema, name))
    conn.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA {} TO {}").format(schema, name))
