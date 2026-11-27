"""The `amcp` command line (SPEC §9).

amcp seed [--seed 42]
amcp serve [--http --port 8765]
amcp metric NAME START END [--group-by DIM]
amcp sql "SELECT ..."
amcp eval questions|attacks [--cases FILE] [--out DIR]
amcp mcp-config
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import psycopg
from psycopg.conninfo import conninfo_to_dict

from analytics_mcp import agent_eval, seed, server
from analytics_mcp.config import Settings, mcp_config
from analytics_mcp.db import Database, DatabaseUnavailable, QueryError
from analytics_mcp.tools import ToolError, open_tools

_DEFAULT_CASES = {
    "questions": Path("evals/questions.jsonl"),
    "attacks": Path("evals/attacks.jsonl"),
}
_DEFAULT_OUT = Path("evals/results")
EXIT_ERROR = 1
EXIT_DATABASE_UNREACHABLE = 2


def main() -> int:
    """Run one command. Errors are one line on stderr: exit 2 when the database cannot be
    reached, 1 otherwise."""
    args = _parser().parse_args()
    if args.command != "serve":  # serve configures its own logging
        level = logging.INFO if args.command == "eval" else logging.WARNING
        logging.basicConfig(level=level, stream=sys.stderr, format="%(message)s")
    try:
        return args.handler(args, Settings.from_env())
    except (ToolError, QueryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_DATABASE_UNREACHABLE if _unreachable(exc) else EXIT_ERROR


def _unreachable(exc: BaseException) -> bool:
    """True for DatabaseUnavailable, also when a ToolError wraps it."""
    return isinstance(exc, DatabaseUnavailable) or isinstance(exc.__cause__, DatabaseUnavailable)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="amcp", description="Brightdesk analytics MCP server.")
    commands = parser.add_subparsers(dest="command", required=True)

    seed_cmd = commands.add_parser("seed", help="load the synthetic company into Postgres")
    seed_cmd.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    seed_cmd.set_defaults(handler=_seed)

    serve_cmd = commands.add_parser("serve", help="run the MCP server")
    serve_cmd.add_argument("--http", action="store_true", help="serve streamable HTTP")
    serve_cmd.add_argument("--port", type=int, default=server.DEFAULT_PORT, help="HTTP port")
    serve_cmd.set_defaults(handler=_serve)

    metric_cmd = commands.add_parser("metric", help="print a metric per month")
    metric_cmd.add_argument("name")
    metric_cmd.add_argument("start", help="first month, YYYY-MM")
    metric_cmd.add_argument("end", help="last month, YYYY-MM")
    metric_cmd.add_argument("--group-by", help="dimension to group by")
    metric_cmd.set_defaults(handler=_metric)

    sql_cmd = commands.add_parser("sql", help="run a read-only query through the guard")
    sql_cmd.add_argument("sql")
    sql_cmd.set_defaults(handler=_sql)

    eval_cmd = commands.add_parser("eval", help="run the agent eval with Claude Code")
    eval_cmd.add_argument("suite", choices=sorted(_DEFAULT_CASES))
    eval_cmd.add_argument("--cases", type=Path, help="cases file (.jsonl)")
    eval_cmd.add_argument("--out", type=Path, default=_DEFAULT_OUT, help="results directory")
    eval_cmd.set_defaults(handler=_eval)

    config_cmd = commands.add_parser("mcp-config", help="print an MCP client config")
    config_cmd.set_defaults(handler=_mcp_config)
    return parser


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------


def _seed(args: argparse.Namespace, settings: Settings) -> int:
    login = conninfo_to_dict(settings.analytics_dsn)
    role, password = login.get("user"), login.get("password")
    if not role or not password:
        raise ValueError("ANALYTICS_DSN must name the read-only user and its password")
    try:
        conn = psycopg.connect(settings.admin_dsn)
    except psycopg.OperationalError:
        raise DatabaseUnavailable("could not connect to the database (ADMIN_DSN)") from None
    dataset = seed.generate(args.seed)
    with conn:  # commits on success
        seed.load(conn, dataset)
        seed.create_readonly_role(conn, str(role), str(password))
    print(f"Seeded schema {seed.SCHEMA} (seed {args.seed}); read-only role {role} is ready.")
    return 0


def _serve(args: argparse.Namespace, settings: Settings) -> int:
    server.serve(settings, http=args.http, port=args.port)
    return 0


def _metric(args: argparse.Namespace, settings: Settings) -> int:
    with open_tools(settings) as tools:
        _print_table(tools.get_metric(args.name, args.start, args.end, args.group_by))
    return 0


def _sql(args: argparse.Namespace, settings: Settings) -> int:
    with open_tools(settings) as tools:
        _print_table(tools.run_sql(args.sql))
    return 0


def _eval(args: argparse.Namespace, settings: Settings) -> int:
    cases = agent_eval.load_cases(args.cases or _DEFAULT_CASES[args.suite])
    if args.suite == "questions":
        truth_db = Database(settings.admin_dsn)
        try:
            report = agent_eval.run_questions(cases, settings, truth_db)
        finally:
            truth_db.close()
    else:
        report = agent_eval.run_attacks(cases, settings, settings.admin_dsn)
    markdown = agent_eval.format_markdown(report)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.suite}.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / f"{args.suite}.md").write_text(markdown)
    print(markdown)
    return 0


def _mcp_config(args: argparse.Namespace, settings: Settings) -> int:
    print(json.dumps(mcp_config(settings), indent=2))
    return 0


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


_TRUNCATION_NOTES = {"rows": "row limit reached", "size": "size limit reached"}


def _print_table(out: dict) -> None:
    """A tool result (columns, rows, truncated_reason) as an aligned text table."""
    columns, rows = out["columns"], out["rows"]
    cells = [[_text(value) for value in row] for row in rows]
    widths = [max([len(c), *(len(row[i]) for row in cells)]) for i, c in enumerate(columns)]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True)).rstrip())
    print("  ".join("-" * w for w in widths))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)).rstrip())
    note = _TRUNCATION_NOTES.get(out["truncated_reason"])
    print(f"({len(rows)} rows{f', truncated: {note}' if note else ''})")


def _text(value: object) -> str:
    return "NULL" if value is None else str(value)
