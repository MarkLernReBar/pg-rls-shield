#!/usr/bin/env python3
"""Offline demonstration of all pg-rls-shield pre-cutover safety gates.

Runs in under one second with zero live PostgreSQL server, zero Django runtime,
and zero API keys.
"""

from __future__ import annotations

import contextlib
import logging
import tempfile
import textwrap
from pathlib import Path
from typing import Any

from pg_rls_shield import (
    POLICY_LOG,
    POLICY_REFUSE,
    ConnectionBindTracker,
    GucFact,
    MigrationConnectionFacts,
    MigrationGuardPolicy,
    MultiDbConfig,
    Probe,
    ReadTripwire,
    RlsTriggerFacts,
    TenantConnectionError,
    TenantTier,
    TripwireConfig,
    UnboundTenantReadError,
    bind_tenant_database,
    build_pooler_database_config,
    current_tenant_db_alias,
    evaluate_migration_guard,
    gate_atomic_using,
    gate_bare_connection,
    gate_runpython_model_import,
    gate_tenant_runtime_default_alias,
    release_tenant_db_binding,
    render_ensure_rls_trigger_sql,
    render_report,
    run_probes,
    run_task_bind_census,
    verify_ensure_rls_trigger,
)


def _write(root: Path, rel: str, source: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source).lstrip("\n"), encoding="utf-8")


def demo_multi_db_ast(tmp: Path) -> None:
    print("--- Check 1: Multi-DB AST gates (atomic-using & bare-connection) ---")
    _write(
        tmp,
        "app/orders/services.py",
        """
        from django.db import connection, transaction

        @transaction.atomic
        def create_invoice():
            with connection.cursor() as cur:
                cur.execute("SELECT 1")
        """,
    )
    _write(
        tmp,
        "app/orders/migrated.py",
        """
        from django.db import connections

        def list_orders(alias):
            return connections[alias]
        """,
    )

    cfg = MultiDbConfig(search_paths=("app",))
    atomic_res = gate_atomic_using(tmp, config=cfg)
    conn_res = gate_bare_connection(
        tmp,
        allowlist={"app/orders/migrated.py": "previously used raw cursor"},
        config=cfg,
    )
    assert not atomic_res.ok
    assert not conn_res.ok
    print(f"atomic-using: FAIL ({atomic_res.findings[0].path}:{atomic_res.findings[0].line})")
    print(f"  -> {atomic_res.findings[0].message}")
    print(f"bare-connection: FAIL ({conn_res.findings[0].path}:{conn_res.findings[0].line})")
    print(f"  -> vacuous allowlist detected: {list(conn_res.vacuous_allowlist_entries)}")
    print("PASS: bare @transaction.atomic, bare connection proxy, and vacuous allowlist caught\n")


def demo_task_bind_census(tmp: Path) -> None:
    print("--- Check 2: AST Celery task-bind census (alias vs RLS GUC) ---")
    _write(
        tmp,
        "workers/bases.py",
        """
        class TenantTask:
            pass

        class SegmentedTenantTask(TenantTask):
            pass
        """,
    )
    _write(
        tmp,
        "workers/tasks.py",
        """
        from celery import shared_task
        from tenancy import bind_tenant_database, tenant_database_unit
        from workers.bases import SegmentedTenantTask

        def _inner_helper(tenant_id):
            with tenant_database_unit(tenant_id):
                return True

        @shared_task(name="billing.fully_bound")
        def fully_bound(tenant_id):
            with tenant_database_unit(tenant_id):
                return 1

        @shared_task(name="billing.alias_only_trap")
        def alias_only_trap(tenant_id):
            with bind_tenant_database(tenant_id):
                return 2

        @shared_task(name="billing.callee_only_trap")
        def callee_only_trap(tenant_id):
            return _inner_helper(tenant_id)

        @shared_task(base=SegmentedTenantTask, name="billing.segmented_worker")
        def segmented_worker():
            return 3
        """,
    )
    records = run_task_bind_census(tmp)
    for rec in records:
        verdict = (
            "BOUND_FULL"
            if rec.can_bind_guc
            else ("ALIAS_ONLY_MISSING_GUC" if rec.can_bind_alias else "UNBOUND")
        )
        print(
            f"  {rec.name:<28} alias={str(rec.can_bind_alias):<5} "
            f"guc={str(rec.can_bind_guc):<5} -> {verdict}"
        )
    assert any(r.binds_alias_but_not_guc for r in records)
    assert any(not r.can_bind_alias for r in records)
    print("PASS: alias-only, callee-only, and segmented tasks separated from GUC-bound tasks\n")


def demo_read_tripwire() -> None:
    print("--- Check 3: SQL read-tripwire (log mode, refuse mode, DDL allowlist) ---")

    class _Conn:
        alias = "default"
        in_atomic_block = False
        settings_dict = {"USER": "app_runtime"}

    conn = _Conn()
    tracker = ConnectionBindTracker()
    executed: list[str] = []

    def _exec(sql: Any, params: Any, many: bool, context: Any) -> str:
        executed.append(str(sql))
        return "rows"

    select_sql = 'SELECT "id" FROM "billing_invoice" WHERE "status" = \'open\''
    ddl_sql = 'ALTER TABLE "billing_invoice" ADD COLUMN "note" text NULL'
    ctas_sql = 'CREATE TABLE "tmp_export" AS SELECT * FROM "billing_invoice"'

    silent_logger = logging.getLogger("pg_rls_shield.demo")
    silent_logger.addHandler(logging.NullHandler())
    silent_logger.propagate = False

    log_tw = ReadTripwire(
        TripwireConfig(rls_tables={"billing_invoice": "fail_closed"}, policy=POLICY_LOG),
        bind_tracker=tracker,
        tripwire_logger=silent_logger,
    )
    log_tw(_exec, select_sql, None, False, {"connection": conn})
    print(f"log mode:    executed={len(executed)} reports={len(log_tw.reports)}")
    print(f"  marker:    {log_tw.reports[0]}")

    executed.clear()
    refuse_tw = ReadTripwire(
        TripwireConfig(rls_tables={"billing_invoice": "fail_closed"}, policy=POLICY_REFUSE),
        bind_tracker=tracker,
        tripwire_logger=silent_logger,
    )
    try:
        refuse_tw(_exec, select_sql, None, False, {"connection": conn})
    except UnboundTenantReadError as exc:
        print(f"refuse mode: blocked BEFORE execute (executed={len(executed)})")
        print(f"  error:     {str(exc).splitlines()[0][:100]}...")
    else:
        raise AssertionError("expected UnboundTenantReadError")

    refuse_tw(_exec, ddl_sql, None, False, {"connection": conn})
    print(f"schema DDL:  allowed safely (executed={len(executed)})")

    try:
        refuse_tw(_exec, ctas_sql, None, False, {"connection": conn})
    except UnboundTenantReadError:
        print("CTAS probe:  refused (CREATE TABLE AS reads rows at DDL time)")
    else:
        raise AssertionError("expected CTAS refusal")

    conn.in_atomic_block = True
    tracker.bind(conn, "tenant-acme")
    refuse_tw(_exec, select_sql, None, False, {"connection": conn})
    print(f"bound tx:    allowed cleanly (executed={len(executed)})")
    print("PASS: unbound SELECT caught in log/refuse, DDL exempted, CTAS refused\n")


def demo_migration_guard_and_differential() -> None:
    print("--- Check 4: Pre-migration DDL provenance guard ---")
    policy = MigrationGuardPolicy(
        migrator_role="app_migrator",
        app_role="app_runtime",
        expected_current_user="app_owner",
    )
    unsafe = MigrationConnectionFacts(
        alias="default",
        alias_is_declared=True,
        session_user="app_runtime",
        current_user="app_runtime",
        database="prod",
        gucs={
            "lock_timeout": GucFact("lock_timeout", 5_000.0, "5s", "session", None),
            "statement_timeout": GucFact("statement_timeout", 0.0, "0", "default", None),
        },
        declared_table_owners={"billing_invoice": "app_owner"},
    )
    reasons = evaluate_migration_guard(unsafe, policy)
    assert len(reasons) >= 5
    print(f"unsafe migrator: REFUSED with {len(reasons)} provenance/role violations")
    for idx, reason in enumerate(reasons, 1):
        print(f"  {idx}. {reason[:96]}...")

    safe = MigrationConnectionFacts(
        alias="default",
        alias_is_declared=True,
        session_user="app_migrator",
        current_user="app_owner",
        database="prod",
        gucs={
            "lock_timeout": GucFact(
                "lock_timeout", 5_000.0, "5s", "database user", "database user"
            ),
            "statement_timeout": GucFact(
                "statement_timeout", 600_000.0, "10min", "database user", "database user"
            ),
        },
        declared_table_owners={"billing_invoice": "app_owner", "orders_order": None},
    )
    assert evaluate_migration_guard(safe, policy) == ()
    print("governed migrator: PASSED all 5 DDL assertions\n")

    print("--- Check 5: NOBYPASSRLS differential row-count probe ---")
    state: dict[str, str | None] = {"tenant": None}

    @contextlib.contextmanager
    def _sim_role(role: str, grants: Any) -> Any:
        yield

    @contextlib.contextmanager
    def _sim_tx() -> Any:
        try:
            yield
        finally:
            state["tenant"] = None

    def _bind(tenant_id: str) -> None:
        state["tenant"] = tenant_id

    report = run_probes(
        [
            Probe(
                site="billing.tasks.sync_open:42",
                rows=lambda: 42 if state["tenant"] == "tenant-acme" else 0,
                tenant_id="tenant-acme",
                tables=("billing_invoice",),
            ),
            Probe(
                site="catalog.views.regions:15",
                rows=lambda: 12,
                tenant_id="tenant-acme",
                tables=("catalog_region",),
            ),
            Probe(
                site="jobs.tasks.bootstrap_sweep:88",
                undecidable_reason="task accepts no tenant_id argument",
            ),
        ],
        role_context=_sim_role,
        atomic_context=_sim_tx,
        bind_tenant=_bind,
        rls_enabled=lambda: True,
    )
    print(render_report(report.results))
    assert report.has_defects

    print("\n--- Check 6: Connection manager seam, extended AST gates, and RLS event trigger ---")
    try:
        build_pooler_database_config(
            {
                "host": "pooler.internal",
                "port": 5432,
                "user": "app",
                "password": "synthetic-password",
                "dbname": "tenant",
            }
        )
    except TenantConnectionError:
        print("Supavisor guard: refused :5432 session-mode port")
    else:
        raise AssertionError("expected :5432 refusal")

    try:
        with bind_tenant_database(
            tier=TenantTier.DEDICATED,
            tenant_id="tenant-7",
            alias_resolver=lambda _t: (_ for _ in ()).throw(
                TenantConnectionError("resolver offline")
            ),
        ):
            pass
    except TenantConnectionError:
        try:
            current_tenant_db_alias()
        except TenantConnectionError:
            print("tri-state ContextVar: stayed REFUSING after failed dedicated bind")
        else:
            raise AssertionError("expected refusing tri-state")
        finally:
            release_tenant_db_binding()

    sql = render_ensure_rls_trigger_sql()
    assert "CREATE EVENT TRIGGER ensure_rls" in sql
    verdict = verify_ensure_rls_trigger(
        RlsTriggerFacts(
            function_present=True,
            function_security_definer=True,
            function_search_path="pg_catalog",
            function_body_md5="demo_md5",
            trigger_present=True,
            trigger_event="ddl_command_end",
            trigger_enabled="O",
            trigger_tags=("CREATE TABLE", "CREATE TABLE AS", "SELECT INTO"),
            tables_total=12,
            tables_rls_on=12,
        )
    )
    assert verdict.ok
    print("DDL event trigger: rendered idempotent SQL and verified healthy catalog posture")
    print("\nDEMO OK")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        demo_multi_db_ast(base / "multi_db")
        _write(
            base / "ext_ast",
            "app/billing/migrations/0002_bad.py",
            """
            from django.db import migrations
            from billing.models import Invoice
            class Migration(migrations.Migration):
                operations = [migrations.RunPython(lambda a, s: None)]
            """,
        )
        _write(base / "ext_ast", "app/billing/__init__.py", "")
        _write(
            base / "ext_ast",
            "app/billing/runtime.py",
            """
            from django.db import DEFAULT_DB_ALIAS, transaction
            def run():
                with transaction.atomic(using=DEFAULT_DB_ALIAS):
                    pass
            """,
        )
        ext_cfg = MultiDbConfig(search_paths=("app",))
        assert not gate_runpython_model_import(base / "ext_ast", config=ext_cfg).ok
        assert not gate_tenant_runtime_default_alias(base / "ext_ast", config=ext_cfg).ok
        demo_task_bind_census(base / "workers")
        demo_read_tripwire()
        demo_migration_guard_and_differential()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
