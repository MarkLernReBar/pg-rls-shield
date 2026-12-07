"""Command-line interface for pg-rls-shield offline static and policy checks."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pg_rls_shield.migration_guard import (
    MigrationConnectionFacts,
    MigrationGuardPolicy,
    evaluate_migration_guard,
    format_refusal,
)
from pg_rls_shield.multi_db_ast import (
    MultiDbConfig,
    MultiDbSafetyError,
    gate_atomic_using,
    gate_bare_connection,
    render_gate_report,
    write_atomic_using_baseline,
)
from pg_rls_shield.read_tripwire import (
    POLICY_REFUSE,
    ReadTripwire,
    TripwireConfig,
    UnboundTenantReadError,
    is_schema_ddl,
)
from pg_rls_shield.task_bind_census import (
    CensusConfig,
    run_task_bind_census,
)


def _load_json_dict(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _cmd_atomic_using(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    config = MultiDbConfig(
        search_paths=tuple(args.search_path) if args.search_path else (".",),
    )
    if args.write_baseline:
        observed = write_atomic_using_baseline(root, Path(args.write_baseline), config=config)
        total = sum(entry["count"] for entry in observed.values())
        print(
            f"wrote atomic-using baseline to {args.write_baseline} "
            f"({total} site(s) across {len(observed)} file(s))"
        )
        return 0

    baseline_path = Path(args.baseline) if args.baseline else None
    try:
        result = gate_atomic_using(root, baseline_path=baseline_path, config=config)
    except MultiDbSafetyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print(render_gate_report([result]))
    return 0 if result.ok else 1


def _cmd_bare_connection(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    config = MultiDbConfig(
        search_paths=tuple(args.search_path) if args.search_path else (".",),
        pinned_app_labels=frozenset(args.pinned_app or ()),
    )
    allowlist: dict[str, str] = {}
    if args.allowlist:
        raw = _load_json_dict(Path(args.allowlist))
        allowlist = {str(k): str(v) for k, v in raw.items()}

    result = gate_bare_connection(
        root,
        allowlist=allowlist,
        fail_on_vacuous=bool(args.fail_on_vacuous),
        config=config,
    )
    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print(render_gate_report([result]))
    return 0 if result.ok else 1


def _cmd_task_census(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    cfg_kwargs: dict[str, Any] = {}
    if args.config:
        raw = _load_json_dict(Path(args.config))
        for key in (
            "alias_bind_calls",
            "guc_bind_calls",
            "direct_call_scoping_binds",
            "guc_holding_root_bases",
            "segmented_root_bases",
            "migrated_task_names",
            "segmented_migrated_task_names",
            "skip_dir_names",
        ):
            if key in raw:
                cfg_kwargs[key] = frozenset(raw[key])
        if "task_decorator_suffixes" in raw:
            cfg_kwargs["task_decorator_suffixes"] = tuple(raw["task_decorator_suffixes"])
        if "guc_name" in raw:
            cfg_kwargs["guc_name"] = str(raw["guc_name"])

    config = CensusConfig(**cfg_kwargs)
    records = run_task_bind_census(root, config=config)
    unbound_alias = [r for r in records if not r.can_bind_alias]
    missing_guc = [r for r in records if r.binds_alias_but_not_guc]

    if args.json:
        payload = {
            "total_tasks": len(records),
            "unbound_alias_count": len(unbound_alias),
            "alias_bound_missing_guc_count": len(missing_guc),
            "tasks": [
                {
                    "name": r.name,
                    "location": r.location,
                    "can_bind_alias": r.can_bind_alias,
                    "can_bind_guc": r.can_bind_guc,
                    "binds_alias_but_not_guc": r.binds_alias_but_not_guc,
                    "segmented": r.segmented,
                }
                for r in records
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"task-census: {len(records)} task(s), "
            f"{len(unbound_alias)} unbound alias, "
            f"{len(missing_guc)} alias-bound missing RLS GUC"
        )
        for r in records:
            status = (
                "OK"
                if r.can_bind_guc
                else ("MISSING_GUC" if r.can_bind_alias else "UNBOUND")
            )
            print(f"  [{status}] {r.name} ({r.location})")

    if args.fail_on_unbound and (unbound_alias or missing_guc):
        return 1
    return 0


def _cmd_check_sql(args: argparse.Namespace) -> int:
    tables = [t.strip() for t in args.tables.split(",") if t.strip()]
    tripwire = ReadTripwire(
        TripwireConfig(
            rls_tables={t: "fail_closed" for t in tables},
            guc_name=args.guc,
            policy=args.policy,
        )
    )

    class _FakeConn:
        alias = args.alias
        in_atomic_block = bool(args.in_transaction or args.bound)
        settings_dict = {"USER": "app_user"}

    conn = _FakeConn()
    if args.bound:
        tripwire.bind_tracker.bind(conn, "tenant-demo")

    executed = False

    def _exec(sql: Any, params: Any, many: bool, context: Any) -> str:
        nonlocal executed
        executed = True
        return "executed"

    refused_msg: str | None = None
    try:
        tripwire(_exec, args.sql, None, False, {"connection": conn})
    except UnboundTenantReadError as exc:
        refused_msg = str(exc)

    payload = {
        "policy": tripwire.current_policy(),
        "is_schema_ddl": is_schema_ddl(args.sql),
        "touched_tables": tripwire.touched_tables(args.sql),
        "executed": executed,
        "reports": tripwire.reports,
        "refused": refused_msg is not None,
        "refusal_message": refused_msg,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        if refused_msg is not None:
            print(f"[REFUSED] {refused_msg}")
        elif tripwire.reports:
            print(f"[LOGGED] {tripwire.reports[0]}")
        else:
            print("[ALLOW] statement passed without findings")

    if refused_msg is not None:
        return 1
    if args.policy == POLICY_REFUSE and tripwire.reports:
        return 1
    return 0


def _cmd_check_migration(args: argparse.Namespace) -> int:
    facts_dict = _load_json_dict(Path(args.facts))
    facts = MigrationConnectionFacts.from_dict(facts_dict)
    policy = MigrationGuardPolicy(
        migrator_role=args.migrator_role,
        app_role=args.app_role or "",
        expected_current_user=args.expected_current_user or "",
        min_statement_timeout_ms=args.min_statement_timeout_ms,
        max_statement_timeout_ms=args.max_statement_timeout_ms,
        max_lock_timeout_ms=args.max_lock_timeout_ms,
    )
    reasons = evaluate_migration_guard(facts, policy)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": not reasons,
                    "alias": facts.alias,
                    "session_user": facts.session_user,
                    "current_user": facts.current_user,
                    "reasons": list(reasons),
                },
                indent=2,
            )
        )
    else:
        if reasons:
            print(format_refusal(facts, reasons))
        else:
            print(
                f"[PASS] migration guard approved alias {facts.alias!r} "
                f"(session_user={facts.session_user!r}, current_user={facts.current_user!r})"
            )
    return 0 if not reasons else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pg-rls-shield",
        description=(
            "Pre-cutover safety gates for multi-tenant PostgreSQL RLS and Django multi-DB routing."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_atomic = sub.add_parser(
        "atomic-using",
        help="Detect transaction.atomic calls and @transaction.atomic decorators missing using=.",
    )
    p_atomic.add_argument("root", help="Repository root directory to scan.")
    p_atomic.add_argument(
        "--search-path", action="append", help="Relative directory to scan (repeatable)."
    )
    p_atomic.add_argument("--baseline", help="JSON baseline ratchet file.")
    p_atomic.add_argument("--write-baseline", help="Write current counts to a baseline JSON file.")
    p_atomic.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_atomic.set_defaults(func=_cmd_atomic_using)

    p_conn = sub.add_parser(
        "bare-connection",
        help="Detect bare django.db.connection imports and audit allowlist reasons/vacuity.",
    )
    p_conn.add_argument("root", help="Repository root directory to scan.")
    p_conn.add_argument(
        "--search-path", action="append", help="Relative directory to scan (repeatable)."
    )
    p_conn.add_argument("--allowlist", help="JSON file mapping relative path to written reason.")
    p_conn.add_argument("--pinned-app", action="append", help="App label pinned to default DB.")
    p_conn.add_argument(
        "--fail-on-vacuous",
        action="store_true",
        help="Fail if any allowlist entry suppressed nothing.",
    )
    p_conn.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_conn.set_defaults(func=_cmd_bare_connection)

    p_census = sub.add_parser(
        "task-census",
        help="Run AST Celery task census separating physical DB alias binds from RLS GUC binds.",
    )
    p_census.add_argument("root", help="Python source root to scan.")
    p_census.add_argument("--config", help="Optional JSON file overriding CensusConfig fields.")
    p_census.add_argument(
        "--fail-on-unbound",
        action="store_true",
        help="Exit 1 if any task is unbound or missing RLS GUC.",
    )
    p_census.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_census.set_defaults(func=_cmd_task_census)

    p_sql = sub.add_parser(
        "check-sql",
        help="Evaluate a SQL statement against the read tripwire and PostgreSQL DDL classifier.",
    )
    p_sql.add_argument("--tables", required=True, help="Comma-separated declared RLS table names.")
    p_sql.add_argument("--sql", required=True, help="SQL statement to check.")
    p_sql.add_argument("--policy", default="refuse", choices=["allow", "log", "report", "refuse"])
    p_sql.add_argument("--guc", default="app.tenant_id", help="Tenant GUC name.")
    p_sql.add_argument("--alias", default="default", help="Database alias.")
    p_sql.add_argument(
        "--in-transaction", action="store_true", help="Simulate an open transaction."
    )
    p_sql.add_argument("--bound", action="store_true", help="Simulate a live tenant GUC bind.")
    p_sql.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_sql.set_defaults(func=_cmd_check_sql)

    p_mig = sub.add_parser(
        "check-migration",
        help="Evaluate JSON migration connection facts against DDL provenance policy.",
    )
    p_mig.add_argument("--facts", required=True, help="Path to JSON MigrationConnectionFacts.")
    p_mig.add_argument(
        "--migrator-role", required=True, help="Expected session_user migrator role."
    )
    p_mig.add_argument(
        "--app-role", default="", help="Runtime application role forbidden from DDL."
    )
    p_mig.add_argument(
        "--expected-current-user", default="", help="Expected current_user after SET ROLE."
    )
    p_mig.add_argument("--min-statement-timeout-ms", type=float, default=1_000.0)
    p_mig.add_argument("--max-statement-timeout-ms", type=float, default=1_800_000.0)
    p_mig.add_argument("--max-lock-timeout-ms", type=float, default=None)
    p_mig.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_mig.set_defaults(func=_cmd_check_migration)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
