"""Offline unit tests for pg_rls_shield.rls_differential."""

from __future__ import annotations

import contextlib
import json
from typing import Any

import pytest

from pg_rls_shield.rls_differential import (
    VERDICT_SCOPED,
    VERDICT_TENANT_INSENSITIVE,
    VERDICT_TENANT_SENSITIVE_UNBOUND,
    VERDICT_UNDECIDABLE,
    Probe,
    ProbeResult,
    as_json,
    classify,
    non_owner_role,
    quote_pg_ident,
    render_report,
    run_probes,
)

# ---------------------------------------------------------------------------
# Pure classifier and report rendering
# ---------------------------------------------------------------------------


def test_classify_identifies_silent_zero_and_prevents_vacuous_pass() -> None:
    assert classify(bound_rows=2362, unbound_rows=0) == (VERDICT_TENANT_SENSITIVE_UNBOUND, "")
    assert classify(bound_rows=17, unbound_rows=17) == (VERDICT_TENANT_INSENSITIVE, "")
    assert classify(bound_rows=17, unbound_rows=4) == (VERDICT_SCOPED, "")

    verdict, reason = classify(bound_rows=0, unbound_rows=0)
    assert verdict == VERDICT_UNDECIDABLE
    assert "bound" in reason.lower()

    v_none, r_none = classify(bound_rows=None, unbound_rows=None)
    assert v_none == VERDICT_UNDECIDABLE
    assert r_none.strip()


def test_report_renders_denominator_counts_and_json() -> None:
    results = [
        ProbeResult("billing.tasks.sync:42", 120, 0, VERDICT_TENANT_SENSITIVE_UNBOUND),
        ProbeResult("catalog.views.list:19", 8, 8, VERDICT_TENANT_INSENSITIVE),
        ProbeResult("worker.bootstrap:77", None, None, VERDICT_UNDECIDABLE, "no tenant arg"),
    ]
    text = render_report(results)
    assert "billing.tasks.sync:42" in text
    assert VERDICT_TENANT_SENSITIVE_UNBOUND in text
    assert "sites exercised: 3" in text
    assert "no tenant arg" in text

    payload = json.loads(as_json(results))
    assert payload["sites_exercised"] == 3
    assert payload["counts"][VERDICT_TENANT_SENSITIVE_UNBOUND] == 1
    assert payload["counts"][VERDICT_UNDECIDABLE] == 1


# ---------------------------------------------------------------------------
# Offline differential probe runner
# ---------------------------------------------------------------------------


def test_run_probes_executes_unbound_first_then_bound_in_inner_tx() -> None:
    events: list[str] = []
    state: dict[str, Any] = {"role": "postgres", "in_tx": False, "tenant": None}

    @contextlib.contextmanager
    def _role_ctx(role: str, grants: Any) -> Any:
        events.append(f"enter_role:{role}")
        state["role"] = role
        try:
            yield
        finally:
            state["role"] = "postgres"
            events.append(f"exit_role:{role}")

    @contextlib.contextmanager
    def _atomic_ctx() -> Any:
        events.append("begin_tx")
        state["in_tx"] = True
        try:
            yield
        finally:
            state["in_tx"] = False
            state["tenant"] = None
            events.append("end_tx")

    def _bind(tenant_id: str) -> None:
        assert state["in_tx"] is True, "bind must occur inside atomic transaction"
        state["tenant"] = tenant_id
        events.append(f"bind:{tenant_id}")

    def _rls_table_query() -> int:
        # Simulates fail-closed RLS under NOBYPASSRLS role.
        assert state["role"] != "postgres"
        return 42 if state["tenant"] == "tenant-acme" else 0

    def _global_table_query() -> int:
        return 5

    report = run_probes(
        [
            Probe(
                site="orders.services.list_open:18",
                rows=_rls_table_query,
                tenant_id="tenant-acme",
                tables=("orders_order",),
            ),
            Probe(
                site="config.services.regions:9",
                rows=_global_table_query,
                tenant_id="tenant-acme",
                tables=("config_region",),
            ),
            Probe(
                site="jobs.tasks.reconcile:51",
                rows=None,
                tenant_id=None,
                undecidable_reason="task takes no tenant_id argument",
            ),
        ],
        role_context=_role_ctx,
        atomic_context=_atomic_ctx,
        bind_tenant=_bind,
        rls_enabled=lambda: True,
    )

    assert report.sites_exercised == 3
    assert report.has_defects is True
    assert [r.site for r in report.silent_zero_findings] == ["orders.services.list_open:18"]
    assert report.counts() == {
        VERDICT_TENANT_SENSITIVE_UNBOUND: 1,
        VERDICT_TENANT_INSENSITIVE: 1,
        VERDICT_SCOPED: 0,
        VERDICT_UNDECIDABLE: 1,
    }
    # Verify outer role_context encloses inner atomic_context.
    assert events[:5] == [
        "enter_role:rls_differential_probe_0",
        "begin_tx",
        "bind:tenant-acme",
        "end_tx",
        "exit_role:rls_differential_probe_0",
    ]


def test_run_probes_refuses_when_rls_is_disabled() -> None:
    with pytest.raises(RuntimeError, match="RLS is disabled"):
        run_probes(
            [Probe(site="a", rows=lambda: 1, tenant_id="t1")],
            role_context=lambda r, g: contextlib.nullcontext(),
            atomic_context=contextlib.nullcontext,
            bind_tenant=lambda t: None,
            rls_enabled=lambda: False,
        )


# ---------------------------------------------------------------------------
# non_owner_role SQL protocol verification (offline fake PostgreSQL cursor)
# ---------------------------------------------------------------------------


class _RecordingPgConn:
    def __init__(
        self,
        *,
        vendor: str = "postgresql",
        policy_present: bool = True,
        observed_role_row: tuple[str, bool, bool] | None = None,
    ) -> None:
        self.vendor = vendor
        self.policy_present = policy_present
        self.observed_role_row = observed_role_row
        self.executed: list[tuple[str, Any]] = []

    @contextlib.contextmanager
    def cursor(self) -> Any:
        conn = self

        class _Cur:
            def __init__(self) -> None:
                self._last_sql = ""

            def execute(self, sql: str, params: Any = None) -> None:
                self._last_sql = sql
                conn.executed.append((sql, params))

            def fetchone(self) -> Any:
                if "pg_policies" in self._last_sql:
                    return (1,) if conn.policy_present else None
                if "pg_roles WHERE rolname = current_user" in self._last_sql:
                    return conn.observed_role_row
                return None

        yield _Cur()


def test_non_owner_role_enforces_nobypassrls_and_always_resets_and_drops() -> None:
    conn = _RecordingPgConn(observed_role_row=("probe_rls", False, False))
    with pytest.raises(ValueError, match="body boom"):
        with non_owner_role(
            role="probe_rls",
            grants=[("SELECT, UPDATE", "billing_invoice")],
            require_policies=[("billing_invoice", "billing_invoice_tenant_isolation")],
            connection=conn,
        ):
            raise ValueError("body boom")

    sqls = [sql for sql, _ in conn.executed]
    assert any("pg_policies" in s for s in sqls)
    assert any("NOBYPASSRLS" in s and "NOSUPERUSER" in s for s in sqls)
    assert any('GRANT SELECT, UPDATE ON "billing_invoice" TO "probe_rls"' in s for s in sqls)
    assert any('SET ROLE "probe_rls"' in s for s in sqls)
    assert sqls[-2] == "RESET ROLE"
    assert "DROP ROLE" in sqls[-1]


def test_non_owner_role_refuses_bypassrls_missing_policy_and_non_postgres() -> None:
    # BYPASSRLS observed in pg_roles must raise AssertionError.
    bypass_conn = _RecordingPgConn(observed_role_row=("probe_rls", False, True))
    with pytest.raises(AssertionError, match="not a non-owner"):
        with non_owner_role(role="probe_rls", grants=[], connection=bypass_conn):
            pass
    assert bypass_conn.executed[-2][0] == "RESET ROLE"

    # Missing RLS policy fails loudly.
    no_policy_conn = _RecordingPgConn(policy_present=False)
    with pytest.raises(AssertionError, match="no policy"):
        with non_owner_role(
            role="probe_rls",
            grants=[],
            require_policies=[("billing_invoice", "missing_pol")],
            connection=no_policy_conn,
        ):
            pass

    # Non-PostgreSQL vendor fails loudly rather than skipping silently.
    sqlite_conn = _RecordingPgConn(vendor="sqlite")
    with pytest.raises(RuntimeError, match="requires PostgreSQL"):
        with non_owner_role(role="probe_rls", grants=[], connection=sqlite_conn):
            pass


def test_quote_pg_ident_escapes_double_quotes_and_rejects_empty() -> None:
    assert quote_pg_ident("orders") == '"orders"'
    assert quote_pg_ident('odd"name') == '"odd""name"'
    with pytest.raises(ValueError):
        quote_pg_ident("")
