"""Tests for PostgreSQL DDL EVENT TRIGGER SQL template and posture verifier."""

from __future__ import annotations

from typing import Any

import pytest

from pg_rls_shield.rls_trigger import (
    RlsTriggerFacts,
    compute_sql_md5,
    read_rls_trigger_facts,
    render_ensure_rls_trigger_sql,
    verify_ensure_rls_trigger,
)


class TestRlsEventTriggerTemplateAndVerifier:
    def test_renders_idempotent_security_definer_event_trigger_sql(self) -> None:
        sql = render_ensure_rls_trigger_sql(schemas=("public", "tenant_data"))
        assert "CREATE OR REPLACE FUNCTION public.rls_auto_enable()" in sql
        assert "SECURITY DEFINER" in sql
        assert "SET search_path TO 'pg_catalog'" in sql
        assert "cmd.schema_name IN ('public', 'tenant_data')" in sql
        assert "IF NOT EXISTS (SELECT 1 FROM pg_event_trigger WHERE evtname = 'ensure_rls')" in sql
        assert "ON ddl_command_end" in sql
        assert "DROP EVENT TRIGGER" not in sql
        assert len(compute_sql_md5(sql)) == 32

        with pytest.raises(ValueError, match="PostgreSQL identifier"):
            render_ensure_rls_trigger_sql(schemas=("public; DROP TABLE x",))

    def test_verify_passes_healthy_trigger_and_detects_missing_or_drifted_posture(self) -> None:
        healthy = RlsTriggerFacts(
            function_present=True,
            function_security_definer=True,
            function_search_path="pg_catalog",
            function_body_md5="abc123",
            trigger_present=True,
            trigger_event="ddl_command_end",
            trigger_enabled="O",
            trigger_tags=("CREATE TABLE", "CREATE TABLE AS", "SELECT INTO"),
            tables_total=50,
            tables_rls_on=50,
            rls_off_tables=(),
            policy_less_tables=("django_migrations",),
        )
        ok_verdict = verify_ensure_rls_trigger(
            healthy,
            expected_body_md5="abc123",
            exempt_policy_less_tables=("django_migrations",),
            fail_on_policy_less=True,
            fail_on_rls_off=True,
        )
        assert ok_verdict.ok
        assert ok_verdict.violations == ()

        broken = RlsTriggerFacts.from_dict(
            {
                "function_present": True,
                "function_security_definer": False,
                "function_search_path": "public",
                "function_body_md5": "different_md5",
                "trigger_present": True,
                "trigger_event": "ddl_command_end",
                "trigger_enabled": "D",
                "trigger_tags": ["CREATE TABLE"],
                "tables_total": 10,
                "tables_rls_on": 9,
                "rls_off_tables": ["unprotected_table"],
                "policy_less_tables": ["deny_all_table"],
            }
        )
        verdict = verify_ensure_rls_trigger(
            broken,
            expected_body_md5="abc123",
            fail_on_policy_less=True,
            fail_on_rls_off=True,
        )
        assert not verdict.ok
        joined = "\n".join(verdict.violations)
        assert "SECURITY DEFINER" in joined
        assert "pg_catalog" in joined
        assert "body_md5 drift" in joined
        assert "not enabled" in joined
        assert "CREATE TABLE AS" in joined
        assert "unprotected_table" in joined
        assert "deny_all_table" in joined

    def test_read_rls_trigger_facts_reads_catalog_rows(self) -> None:
        responses = [
            (True, ["search_path=pg_catalog"], "deadbeef"),
            ("ddl_command_end", "O", ["CREATE TABLE", "CREATE TABLE AS", "SELECT INTO"]),
            [
                ("billing_invoice", True, True),
                ("django_migrations", True, False),
                ("legacy_open", False, False),
            ],
        ]

        class _Cursor:
            def __init__(self) -> None:
                self._idx = -1

            def __enter__(self) -> _Cursor:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def execute(self, sql: str, params: Any = None) -> None:
                self._idx += 1

            def fetchone(self) -> Any:
                return responses[self._idx]

            def fetchall(self) -> Any:
                return responses[self._idx]

        class _Conn:
            def cursor(self) -> _Cursor:
                return _Cursor()

        facts = read_rls_trigger_facts(_Conn())
        assert facts.function_present is True
        assert facts.function_security_definer is True
        assert facts.function_search_path == "pg_catalog"
        assert facts.function_body_md5 == "deadbeef"
        assert facts.trigger_present is True
        assert facts.tables_total == 3
        assert facts.tables_rls_on == 2
        assert facts.rls_off_tables == ("legacy_open",)
        assert facts.policy_less_tables == ("django_migrations",)
