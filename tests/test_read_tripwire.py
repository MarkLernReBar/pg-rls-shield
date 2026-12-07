"""Offline unit tests for pg_rls_shield.read_tripwire."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from pg_rls_shield.read_tripwire import (
    ADJUDICATED_SUPPRESSION_MARKER,
    ALIAS_DIVERGENCE_MARKER,
    MIGRATOR_EXEMPTION_MARKER,
    POLICY_ALLOW,
    POLICY_LOG,
    POLICY_REFUSE,
    UNBOUND_READ_MARKER,
    ConnectionBindTracker,
    ReadTripwire,
    TripwireConfig,
    UnboundTenantReadError,
    harness_flush_window,
    is_schema_ddl,
    parse_tripwire_policy,
)


class FakeConnection:
    def __init__(
        self,
        *,
        alias: str = "default",
        in_atomic_block: bool = False,
        user: str = "app_user",
    ) -> None:
        self.alias = alias
        self.in_atomic_block = in_atomic_block
        self.settings_dict = {"USER": user}
        self.execute_wrappers: list[Any] = []


def _run_sql(
    tripwire: ReadTripwire,
    sql: str,
    *,
    conn: FakeConnection | None = None,
) -> list[str]:
    connection = conn or FakeConnection()
    executed: list[str] = []

    def _exec(stmt: Any, params: Any, many: bool, context: Any) -> str:
        executed.append(str(stmt))
        return "ok"

    tripwire(_exec, sql, None, False, {"connection": connection})
    return executed


# ---------------------------------------------------------------------------
# Policy parsing and installation
# ---------------------------------------------------------------------------


def test_policy_defaults_to_allow_and_typos_fail_toward_over_reporting() -> None:
    assert parse_tripwire_policy(None) == POLICY_ALLOW
    assert parse_tripwire_policy("") == POLICY_ALLOW
    assert parse_tripwire_policy("allow") == POLICY_ALLOW
    assert parse_tripwire_policy("log") == POLICY_LOG
    assert parse_tripwire_policy("report") == POLICY_LOG
    assert parse_tripwire_policy("  REFUSE \n") == POLICY_REFUSE
    assert parse_tripwire_policy("refus") == POLICY_LOG
    assert parse_tripwire_policy("unknown-mode") == POLICY_LOG


def test_install_skips_allow_is_idempotent_and_exempts_migrators() -> None:
    conn = FakeConnection(alias="default")
    allow_tw = ReadTripwire(TripwireConfig(rls_tables=["orders"], policy=POLICY_ALLOW))
    assert allow_tw.install_on_connection(conn) is False
    assert conn.execute_wrappers == []

    refuse_tw = ReadTripwire(
        TripwireConfig(
            rls_tables=["orders"],
            policy=POLICY_REFUSE,
            is_migrator_alias=lambda alias: alias == "migrator_shard",
        )
    )
    assert refuse_tw.install_on_connection(conn) is True
    assert refuse_tw.install_on_connection(conn) is True
    assert len(conn.execute_wrappers) == 1

    migrator_conn = FakeConnection(alias="migrator_shard")
    migrator_conn.execute_wrappers.append(refuse_tw)
    assert refuse_tw.install_on_connection(migrator_conn) is False
    assert migrator_conn.execute_wrappers == []
    assert "tenant_unbound_read" not in MIGRATOR_EXEMPTION_MARKER


# ---------------------------------------------------------------------------
# Log vs refuse modes, binding, throttling, and statement formatting
# ---------------------------------------------------------------------------


def test_unbound_select_logged_in_log_mode_and_executes() -> None:
    tw = ReadTripwire(
        TripwireConfig(rls_tables={"billing_invoice": "fail_closed"}, policy=POLICY_LOG)
    )
    sql = 'SELECT "id", "total"\nFROM "billing_invoice"\nWHERE "status" = \'open\''
    executed = _run_sql(tw, sql, conn=FakeConnection(in_atomic_block=False))

    assert executed == [sql]
    assert len(tw.reports) == 1
    line = tw.reports[0]
    assert UNBOUND_READ_MARKER in line
    assert "alias=default" in line
    assert "table=billing_invoice" in line
    assert "txn=autocommit" in line
    assert "stmt=SELECT ... WHERE" in line
    assert "\n" not in line


def test_unquoted_raw_sql_table_reference_is_caught() -> None:
    tw = ReadTripwire(TripwireConfig(rls_tables=["billing_invoice"], policy=POLICY_REFUSE))
    with pytest.raises(UnboundTenantReadError) as exc:
        _run_sql(tw, "SELECT id FROM billing_invoice WHERE status = 'open'")
    assert "table=billing_invoice" in str(exc.value)


def test_open_transaction_without_bind_reports_txn_open() -> None:
    tw = ReadTripwire(TripwireConfig(rls_tables=["billing_invoice"], policy=POLICY_LOG))
    conn = FakeConnection(in_atomic_block=True)
    _run_sql(tw, 'SELECT 1 FROM "billing_invoice" LIMIT 0', conn=conn)
    assert len(tw.reports) == 1
    assert "txn=open" in tw.reports[0]
    assert 'stmt=SELECT 1 FROM "billing_invoice" LIMIT 0' in tw.reports[0]


def test_refuse_logs_first_raises_before_execute_and_ignores_log_throttle() -> None:
    tw = ReadTripwire(TripwireConfig(rls_tables=["billing_invoice"], policy=POLICY_REFUSE))
    executed: list[str] = []

    def _exec(stmt: Any, params: Any, many: bool, context: Any) -> None:
        executed.append(str(stmt))

    def _call_site() -> None:
        tw(
            _exec,
            'SELECT * FROM "billing_invoice" WHERE id = 1',
            None,
            False,
            {"connection": FakeConnection()},
        )

    for _ in range(3):
        with pytest.raises(UnboundTenantReadError):
            _call_site()

    assert executed == []
    # Throttled to 1 log line for the same (alias, table, site, framework) while refusing all 3.
    assert len(tw.reports) == 1


def test_bound_connection_in_atomic_passes_silently_and_new_connection_clears_bind() -> None:
    tracker = ConnectionBindTracker()
    tw = ReadTripwire(
        TripwireConfig(rls_tables=["billing_invoice"], policy=POLICY_REFUSE),
        bind_tracker=tracker,
    )
    conn = FakeConnection(in_atomic_block=True)
    tracker.bind(conn, "tenant-42")
    executed = _run_sql(tw, 'SELECT * FROM "billing_invoice"', conn=conn)
    assert len(executed) == 1
    assert tw.reports == []

    # Autocommit cannot carry a transaction-local GUC bind.
    conn.in_atomic_block = False
    with pytest.raises(UnboundTenantReadError):
        _run_sql(tw, 'SELECT * FROM "billing_invoice"', conn=conn)

    # New physical connection clears stale bind record even if in_atomic_block flips back.
    conn.in_atomic_block = True
    tw.note_new_connection(conn)
    with pytest.raises(UnboundTenantReadError):
        _run_sql(tw, 'SELECT * FROM "billing_invoice"', conn=conn)


def test_unbound_non_rls_table_takes_cheap_exit() -> None:
    tw = ReadTripwire(TripwireConfig(rls_tables=["billing_invoice"], policy=POLICY_REFUSE))
    executed = _run_sql(tw, 'SELECT * FROM "public_countries"')
    assert len(executed) == 1
    assert tw.reports == []


# ---------------------------------------------------------------------------
# Adjudicated suppressions and alias divergence
# ---------------------------------------------------------------------------


def test_adjudicated_suppression_preserves_prose_and_resumes_when_removed() -> None:
    suppressions: dict[tuple[str, str], str] = {
        ("default", "billing_invoice"): "where global values are set for reconciliation"
    }
    tw = ReadTripwire(
        TripwireConfig(
            rls_tables=["billing_invoice"],
            policy=POLICY_REFUSE,
            adjudicated_suppressions=lambda: suppressions,
        )
    )

    def _emit() -> list[str]:
        return _run_sql(tw, 'SELECT * FROM "billing_invoice"')

    assert len(_emit()) == 1
    assert tw.reports == []
    assert len(tw.suppressions) == 1
    assert ADJUDICATED_SUPPRESSION_MARKER in tw.suppressions[0]
    assert "where global values are set for reconciliation" in tw.suppressions[0]
    assert "tenant_unbound_read" not in tw.suppressions[0]

    # Removing the adjudication immediately resumes reporting & refusal at the same site.
    suppressions.clear()
    with pytest.raises(UnboundTenantReadError):
        _emit()
    assert len(tw.reports) == 1


def test_validate_adjudicated_suppressions_rejects_blank_reason_and_undeclared_table() -> None:
    tw = ReadTripwire(
        TripwireConfig(
            rls_tables=["billing_invoice"],
            adjudicated_suppressions={
                ("default", "billing_invoice"): "   ",
                ("default", "stale_removed_table"): "legacy note",
            },
        )
    )
    problems = tw.validate_adjudicated_suppressions()
    assert len(problems) == 2
    assert any("no written reason" in p for p in problems)
    assert any("not in rls_tables" in p for p in problems)


def test_alias_divergence_emits_disjoint_marker_and_refuses_every_repeat() -> None:
    tw = ReadTripwire(
        TripwireConfig(
            rls_tables=["billing_invoice"],
            policy=POLICY_REFUSE,
            divergence_probe=lambda alias: (
                ("shard_eu", "tenant-99") if alias == "default" else None
            ),
        )
    )
    conn = FakeConnection(alias="default", user="tenant_app")
    for _ in range(2):
        with pytest.raises(UnboundTenantReadError) as exc:
            _run_sql(tw, 'SELECT * FROM "billing_invoice"', conn=conn)
        assert "bound_alias=shard_eu" in str(exc.value)

    assert tw.reports == []
    assert len(tw.divergences) == 1
    line = tw.divergences[0]
    assert ALIAS_DIVERGENCE_MARKER in line
    assert "exec_alias=default" in line
    assert "role=tenant_app" in line
    assert "bound_alias=shard_eu" in line
    assert "tenant=tenant-99" in line


# ---------------------------------------------------------------------------
# Refuse-only exemptions: self-binding CTE, prebind sentinel, harness flush
# ---------------------------------------------------------------------------


def test_self_binding_cte_exempt_from_refuse_only_when_parameterized() -> None:
    tw = ReadTripwire(TripwireConfig(rls_tables=["billing_invoice"], policy=POLICY_REFUSE))

    param_cte = (
        "WITH ctx AS MATERIALIZED (SELECT set_config('app.tenant_id', %s, true)) "
        'SELECT * FROM "billing_invoice"'
    )
    assert len(_run_sql(tw, param_cte)) == 1
    assert len(tw.reports) == 1  # Still observable in log sink

    pg_param_cte = (
        "WITH ctx AS MATERIALIZED (SELECT set_config('app.tenant_id', $1, true)) "
        'SELECT * FROM "billing_invoice"'
    )
    assert len(_run_sql(tw, pg_param_cte)) == 1

    # Literal value (including clearing with '') must still refuse!
    literal_cte = (
        "WITH ctx AS (SELECT set_config('app.tenant_id', '', true)) "
        'SELECT * FROM "billing_invoice"'
    )
    with pytest.raises(UnboundTenantReadError):
        _run_sql(tw, literal_cte)


def test_prebind_sentinel_allows_one_plain_select_on_bootstrap_tables_only() -> None:
    token = object()
    tw = ReadTripwire(
        TripwireConfig(
            rls_tables=["tenant_domain", "billing_invoice"],
            prebind_bootstrap_tables=frozenset({"tenant_domain"}),
            prebind_sentinel_lookup=lambda conn: token,
            policy=POLICY_REFUSE,
        )
    )
    conn = FakeConnection(in_atomic_block=True)
    # First plain SELECT on bootstrap table passes.
    bootstrap_sql = 'SELECT tenant_id FROM "tenant_domain" WHERE host = %s'
    assert len(_run_sql(tw, bootstrap_sql, conn=conn)) == 1
    assert tw.reports == []
    # Second SELECT under the same token refuses (token already spent).
    with pytest.raises(UnboundTenantReadError):
        _run_sql(tw, 'SELECT tenant_id FROM "tenant_domain" WHERE host = %s', conn=conn)

    # Locking SELECT FOR UPDATE refuses AND spends a fresh token.
    token = object()
    with pytest.raises(UnboundTenantReadError):
        _run_sql(tw, 'SELECT tenant_id FROM "tenant_domain" FOR UPDATE', conn=conn)
    with pytest.raises(UnboundTenantReadError):
        _run_sql(tw, 'SELECT tenant_id FROM "tenant_domain"', conn=conn)

    # Join to non-bootstrap table refuses.
    token = object()
    with pytest.raises(UnboundTenantReadError):
        _run_sql(
            tw,
            'SELECT d.tenant_id FROM "tenant_domain" d JOIN "billing_invoice" b ON b.id = d.id',
            conn=conn,
        )


def test_harness_flush_window_exempts_only_leading_truncate_inside_pytest(monkeypatch) -> None:
    tw = ReadTripwire(TripwireConfig(rls_tables=["billing_invoice"], policy=POLICY_REFUSE))

    # Outside window, TRUNCATE refuses.
    with pytest.raises(UnboundTenantReadError):
        _run_sql(tw, 'TRUNCATE "billing_invoice" CASCADE')

    # Inside window, TRUNCATE passes (still emits report), while SELECT still refuses.
    with harness_flush_window():
        assert len(_run_sql(tw, 'TRUNCATE "billing_invoice" CASCADE')) == 1
        with pytest.raises(UnboundTenantReadError):
            _run_sql(tw, 'SELECT * FROM "billing_invoice"')

    # Exception inside window still clears thread-local flag.
    with pytest.raises(ValueError), harness_flush_window():
        raise ValueError("teardown failed")
    with pytest.raises(UnboundTenantReadError):
        _run_sql(tw, 'TRUNCATE "billing_invoice" CASCADE')

    # Refuses to open outside pytest process.
    monkeypatch.delitem(sys.modules, "pytest")
    with pytest.raises(RuntimeError, match="pytest"):
        with harness_flush_window():
            pass


# ---------------------------------------------------------------------------
# PostgreSQL scan.l DDL classifier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        'ALTER TABLE "t" ADD COLUMN "c" integer NULL',
        'ALTER TABLE "t" ALTER COLUMN "c" TYPE bigint USING "c"::bigint',
        (
            'CREATE POLICY "p" ON "t" '
            "USING (tenant_id::text = current_setting('app.tenant_id', true))"
        ),
        'CREATE UNIQUE INDEX CONCURRENTLY "idx" ON "t" ("tenant_id")',
        (
            'CREATE TABLE "t" ("id" bigint PRIMARY KEY GENERATED BY DEFAULT AS IDENTITY, '
            '"x" int GENERATED ALWAYS AS (1 + 1) STORED)'
        ),
        (
            'CREATE OR REPLACE FUNCTION fn() RETURNS bigint '
            'AS $$ SELECT count(*) FROM "t"; $$ LANGUAGE sql'
        ),
        'SET CONSTRAINTS "public"."fk_1" IMMEDIATE; ALTER TABLE "t" DROP CONSTRAINT "fk_1"',
        'SET CONSTRAINTS ALL DEFERRED; ALTER TABLE "t" DROP CONSTRAINT "fk_1"',
        'COMMENT ON TABLE "t" IS \'tenant rows; see docs\'',
        'GRANT SELECT ON "t" TO app_user',
        'REVOKE ALL ON "t" FROM PUBLIC',
        r"""ALTER TABLE "t" ALTER COLUMN "c" SET DEFAULT E'a\';b'""",
        (
            "-- note; with semicolon\n"
            '/* outer /* nested; */ still outer */ ALTER TABLE "t" ADD COLUMN "c" int'
        ),
        'ALTER TABLE "t" ADD COLUMN "c" int -- x\fUPDATE "t" SET "c" = 0',
        'ALTER TABLE "t" ALTER COLUMN "c" SET DEFAULT \'a;\' -- gap\n\'b; c\'',
    ],
)
def test_allowlisted_schema_ddl_is_exempt_in_log_and_refuse(sql: str) -> None:
    assert is_schema_ddl(sql) is True
    tw = ReadTripwire(TripwireConfig(rls_tables=["t"], policy=POLICY_REFUSE))
    assert len(_run_sql(tw, sql)) == 1
    assert tw.reports == []


@pytest.mark.parametrize(
    "sql",
    [
        'SELECT * FROM "t"',
        'INSERT INTO "t" ("id") VALUES (1)',
        'UPDATE "t" SET "c" = 0 WHERE "c" IS NULL; SET CONSTRAINTS ALL IMMEDIATE',
        'ALTER TABLE "t" ADD COLUMN "c" int; UPDATE "t" SET "c" = 0',
        'CREATE TABLE "probe" AS SELECT * FROM "t"',
        'CREATE TEMP TABLE "probe" AS SELECT * FROM "t"',
        'CREATE UNLOGGED TABLE "probe" AS SELECT * FROM "t"',
        'CREATE TABLE "probe" WITH (fillfactor = 70) AS SELECT * FROM "t"',
        'CREATE MATERIALIZED VIEW "probe" AS SELECT * FROM "t"',
        'TRUNCATE "t"',
        'DO $$ BEGIN EXECUTE \'ALTER TABLE "t" ADD COLUMN x int\'; END $$',
        'COPY "t" TO STDOUT',
        'WITH rows AS (SELECT * FROM "t") SELECT * FROM rows',
        'SET search_path TO "t"',
        'SET LOCAL statement_timeout = 0; ALTER TABLE "t" ADD COLUMN x int',
        r"""COMMENT ON TABLE "t" IS 'a\'; UPDATE "t" SET "c" = 0 -- '""",
        'COMMENT ON TABLE "t" IS $1$x; UPDATE "t" SET "c" = 0; $1$',
        (
            'ALTER TABLE "t" ADD CONSTRAINT "c" CHECK ("x" <> E\'a\'\n'
            '\'b\\\'\'); UPDATE "t" SET "y" = 1; --\')'
        ),
        'ALTER TABLE "t" ADD COLUMN "c" int; -- x\rUPDATE "t" SET "name" = \'x\'',
        'ALTER TABLE "t" ALTER COLUMN "c" SET DEFAULT \'unterminated',
        'ALTER TABLE "t" ADD COLUMN "c" int /* never closed',
        '/* outer /* inner */ ALTER TABLE "t" ADD COLUMN "c" int',
        'COMMENT ON TABLE "t" IS $é$x$é$',
        'COMMENT ON TABLE "t" IS xE\'\\\'; UPDATE "t" SET "c" = 0; --\'',
        'ALTER TABLE "t" RENAME TO x$$; UPDATE "t" SET "c" = 0; $$',
        '\xa0ALTER TABLE "t" ADD COLUMN "c" int',
        '\x1cALTER TABLE "t" ADD COLUMN "c" int',
    ],
)
def test_non_ddl_and_lexer_traps_fail_closed_and_refuse(sql: str) -> None:
    assert is_schema_ddl(sql) is False
    tw = ReadTripwire(TripwireConfig(rls_tables=["t"], policy=POLICY_REFUSE))
    with pytest.raises(UnboundTenantReadError):
        _run_sql(tw, sql)


def test_application_roots_uses_path_separator_boundary(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    tw = ReadTripwire(
        TripwireConfig(
            rls_tables=["t"],
            policy=POLICY_LOG,
            application_roots=(str(app_dir),),
        )
    )
    _run_sql(tw, 'SELECT * FROM "t"')
    assert len(tw.reports) == 1
    assert "site=<site-unresolved>" in tw.reports[0]
