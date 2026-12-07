"""Offline unit tests for pg_rls_shield.migration_guard."""

from __future__ import annotations

import contextlib
from typing import Any

import pytest

from pg_rls_shield.migration_guard import (
    APP_ROLE_ENV,
    EXPECTED_CURRENT_USER_ENV,
    GUARD_DISABLED_ENV,
    GUARD_DISABLED_VALUE,
    MAX_LOCK_TIMEOUT_ENV,
    MIGRATOR_ROLE_ENV,
    GucFact,
    MigrationConnectionFacts,
    MigrationGuardError,
    MigrationGuardPolicy,
    check_migration_connection,
    evaluate_migration_guard,
    format_refusal,
    guard_is_enforced,
    parse_duration_ms,
    read_connection_facts,
)

MIGRATOR = "app_migrator"
APP_ROLE = "app_runtime"
OWNER_ROLE = "app_schema_owner"


def _guc(
    name: str,
    milliseconds: float | None = 5_000.0,
    *,
    raw_value: str = "5000",
    effective_source: str = "database user",
    role_setting_source: str | None = "database user",
) -> GucFact:
    return GucFact(
        name=name,
        milliseconds=milliseconds,
        raw_value=raw_value,
        effective_source=effective_source,
        role_setting_source=role_setting_source,
    )


def _facts(**overrides: Any) -> MigrationConnectionFacts:
    gucs = overrides.pop(
        "gucs",
        {
            "lock_timeout": _guc("lock_timeout"),
            "statement_timeout": _guc("statement_timeout", 600_000.0, raw_value="600000"),
        },
    )
    defaults: dict[str, Any] = dict(
        alias="default",
        alias_is_declared=True,
        session_user=MIGRATOR,
        current_user=MIGRATOR,
        database="app_prod",
        gucs=gucs,
    )
    defaults.update(overrides)
    defaults.setdefault(
        "declared_table_owners",
        {"billing_invoice": defaults["current_user"], "orders_order": None},
    )
    return MigrationConnectionFacts(**defaults)


def _policy(**overrides: Any) -> MigrationGuardPolicy:
    defaults: dict[str, Any] = dict(
        migrator_role=MIGRATOR,
        app_role=APP_ROLE,
        expected_current_user="",
        min_statement_timeout_ms=1_000.0,
        max_statement_timeout_ms=1_800_000.0,
        max_lock_timeout_ms=None,
    )
    defaults.update(overrides)
    return MigrationGuardPolicy(**defaults)


# ---------------------------------------------------------------------------
# Pure evaluator
# ---------------------------------------------------------------------------


def test_correctly_configured_connection_passes() -> None:
    assert evaluate_migration_guard(_facts(), _policy()) == ()


def test_refuses_undeclared_alias_and_missing_migrator_role() -> None:
    r1 = evaluate_migration_guard(_facts(alias_is_declared=False), _policy())
    assert any("not a declared database" in reason for reason in r1)

    r2 = evaluate_migration_guard(_facts(), _policy(migrator_role=""))
    assert any(MIGRATOR_ROLE_ENV in reason for reason in r2)


def test_refuses_runtime_app_credential_and_wrong_session_user() -> None:
    r_app = evaluate_migration_guard(
        _facts(session_user=APP_ROLE, current_user=APP_ROLE), _policy()
    )
    assert any(APP_ROLE_ENV in reason for reason in r_app)
    assert any("must not hold DDL" in reason for reason in r_app)

    # SET ROLE to migrator while authenticated as postgres must still fail!
    r_spoof = evaluate_migration_guard(
        _facts(session_user="postgres", current_user=MIGRATOR), _policy()
    )
    assert any("session_user is 'postgres'" in reason for reason in r_spoof)


def test_asserts_session_user_and_current_user_pair_with_set_role() -> None:
    policy = _policy(expected_current_user=OWNER_ROLE)
    assert evaluate_migration_guard(
        _facts(session_user=MIGRATOR, current_user=OWNER_ROLE), policy
    ) == ()

    reasons = evaluate_migration_guard(
        _facts(session_user=MIGRATOR, current_user=MIGRATOR), policy
    )
    assert any("(session_user, current_user) pair" in reason for reason in reasons)


@pytest.mark.parametrize(
    "source",
    [
        "client",
        "session",
        "default",
        "configuration file",
        "override",
        "environment variable",
        "command line",
        "global",
    ],
)
def test_refuses_non_allowlisted_timeout_provenance(source: str) -> None:
    gucs = {
        "lock_timeout": _guc("lock_timeout", effective_source=source, role_setting_source=None),
        "statement_timeout": _guc("statement_timeout", 600_000.0, raw_value="600000"),
    }
    reasons = evaluate_migration_guard(_facts(gucs=gucs), _policy())
    assert any("not sourced from the migrator role or the database" in r for r in reasons)


@pytest.mark.parametrize("source", ["user", "database", "database user"])
def test_accepts_every_allowlisted_provenance(source: str) -> None:
    gucs = {
        "lock_timeout": _guc("lock_timeout", effective_source=source, role_setting_source=None),
        "statement_timeout": _guc(
            "statement_timeout",
            600_000.0,
            raw_value="600000",
            effective_source=source,
            role_setting_source=None,
        ),
    }
    assert evaluate_migration_guard(_facts(gucs=gucs), _policy()) == ()


def test_pg_db_role_setting_is_normative_over_pg_settings_source() -> None:
    gucs = {
        "lock_timeout": _guc(
            "lock_timeout", effective_source="session", role_setting_source="user"
        ),
        "statement_timeout": _guc("statement_timeout", 600_000.0, raw_value="600000"),
    }
    assert evaluate_migration_guard(_facts(gucs=gucs), _policy()) == ()


def test_timeout_bounds_unparseable_and_missing_gucs_refuse(monkeypatch) -> None:
    gucs_zero = {
        "lock_timeout": _guc("lock_timeout", 0.0, raw_value="0"),
        "statement_timeout": _guc("statement_timeout", 600_000.0, raw_value="600000"),
    }
    reasons_zero = evaluate_migration_guard(_facts(gucs=gucs_zero), _policy())
    assert any("'lock_timeout' is 0ms" in r for r in reasons_zero)

    for bad_st in (0.0, 500.0, 3_600_000.0):
        gucs_st = {
            "lock_timeout": _guc("lock_timeout"),
            "statement_timeout": _guc("statement_timeout", bad_st),
        }
        reasons_st = evaluate_migration_guard(_facts(gucs=gucs_st), _policy())
        assert any("'statement_timeout'" in r for r in reasons_st)

    gucs_bad = {
        "lock_timeout": _guc("lock_timeout", None, raw_value="soon"),
        "statement_timeout": _guc("statement_timeout", 600_000.0, raw_value="600000"),
    }
    reasons_bad = evaluate_migration_guard(_facts(gucs=gucs_bad), _policy())
    assert any("not a parseable duration" in r for r in reasons_bad)

    reasons_empty = evaluate_migration_guard(_facts(gucs={}), _policy())
    assert any("could not be read from pg_settings" in r for r in reasons_empty)

    # Optional lock_timeout ceiling applies only when declared.
    gucs_high_lock = {
        "lock_timeout": _guc("lock_timeout", 86_400_000.0, raw_value="1d"),
        "statement_timeout": _guc("statement_timeout", 600_000.0, raw_value="600000"),
    }
    assert evaluate_migration_guard(_facts(gucs=gucs_high_lock), _policy()) == ()
    monkeypatch.setenv(MIGRATOR_ROLE_ENV, MIGRATOR)
    monkeypatch.setenv(MAX_LOCK_TIMEOUT_ENV, "15000")
    reasons = evaluate_migration_guard(
        _facts(gucs=gucs_high_lock), MigrationGuardPolicy.from_environ()
    )
    assert any("'lock_timeout' is 86400000ms" in r for r in reasons)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0", 0.0),
        ("5000", 5_000.0),
        ("500us", 0.5),
        ("5s", 5_000.0),
        ("2min", 120_000.0),
        ("1h", 3_600_000.0),
        ("1d", 86_400_000.0),
        ("'10s'", 10_000.0),
        ("", None),
        ("invalid", None),
    ],
)
def test_parse_duration_ms(raw: str, expected: float | None) -> None:
    assert parse_duration_ms(raw) == expected


# ---------------------------------------------------------------------------
# Assertion 5: declared RLS table ownership
# ---------------------------------------------------------------------------


def test_table_ownership_checks_and_empty_map_anti_vacuity() -> None:
    foreign = _facts(
        declared_table_owners={"billing_invoice": MIGRATOR, "tenant_secret": "postgres"}
    )
    (reason,) = evaluate_migration_guard(foreign, _policy())
    assert "tenant_secret" in reason
    assert "billing_invoice" not in reason
    assert "SET ROLE" in reason
    assert EXPECTED_CURRENT_USER_ENV in reason

    # Not-yet-created tables (None) pass.
    uncreated = _facts(declared_table_owners={"billing_invoice": None, "orders_order": None})
    assert evaluate_migration_guard(uncreated, _policy()) == ()

    # Default empty declared_table_owners refuses rather than passing vacuously.
    empty = MigrationConnectionFacts(
        alias="default",
        alias_is_declared=True,
        session_user=MIGRATOR,
        current_user=MIGRATOR,
        database="app_prod",
        gucs=_facts().gucs,
    )
    empty_reasons = evaluate_migration_guard(empty, _policy())
    assert any("declared RLS table map is empty" in r for r in empty_reasons)


# ---------------------------------------------------------------------------
# Opt-out semantics, vendor no-op, and simulated DB-API cursor read
# ---------------------------------------------------------------------------


def test_opt_out_is_read_at_call_time_and_non_pg_no_ops(monkeypatch) -> None:
    monkeypatch.delenv(GUARD_DISABLED_ENV, raising=False)
    assert guard_is_enforced() is True
    for non_disable in ("0", "", "true", "yes"):
        monkeypatch.setenv(GUARD_DISABLED_ENV, non_disable)
        assert guard_is_enforced() is True
    monkeypatch.setenv(GUARD_DISABLED_ENV, GUARD_DISABLED_VALUE)
    assert guard_is_enforced() is False

    class _NonPgConn:
        vendor = "sqlite"
        alias = "default"

        def cursor(self) -> Any:
            raise AssertionError("cursor must not open on non-PostgreSQL vendor")

    monkeypatch.delenv(GUARD_DISABLED_ENV, raising=False)
    check_migration_connection(_NonPgConn(), declared_tables=["billing_invoice"])


def test_read_connection_facts_and_check_migration_connection_via_fake_pg_cursor() -> None:
    class _FakePgCursor:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)
            self._current: Any = None

        def execute(self, sql: str, params: Any = None) -> None:
            self._current = self._responses.pop(0)

        def fetchone(self) -> Any:
            return self._current

        def fetchall(self) -> Any:
            return self._current

    class _FakePgConn:
        vendor = "postgresql"
        alias = "default"

        def __init__(self, responses: list[Any]) -> None:
            self._responses = responses

        @contextlib.contextmanager
        def cursor(self) -> Any:
            yield _FakePgCursor(self._responses)

    # Specificity 1 (database) overridden by specificity 3 (database user).
    passing_conn = _FakePgConn(
        [
            (MIGRATOR, OWNER_ROLE, "app_prod"),
            [
                (1, ["lock_timeout=30s", "statement_timeout=15min"]),
                (3, ["lock_timeout=5s", "statement_timeout=10min"]),
            ],
            [
                ("lock_timeout", "5000", "session"),
                ("statement_timeout", "600000", "database user"),
            ],
            [("billing_invoice", OWNER_ROLE)],
        ]
    )
    facts = read_connection_facts(
        passing_conn, declared_tables=["billing_invoice", "orders_order"]
    )
    assert facts.gucs["lock_timeout"].milliseconds == 5_000.0
    assert facts.gucs["lock_timeout"].role_setting_source == "database user"
    assert facts.declared_table_owners == {
        "billing_invoice": OWNER_ROLE,
        "orders_order": None,
    }
    assert (
        evaluate_migration_guard(facts, _policy(expected_current_user=OWNER_ROLE)) == ()
    )

    # Failing connection raises MigrationGuardError with formatted bullets.
    failing_conn = _FakePgConn(
        [
            (APP_ROLE, APP_ROLE, "app_prod"),
            [],
            [
                ("lock_timeout", "0", "default"),
                ("statement_timeout", "0", "default"),
            ],
            [("billing_invoice", OWNER_ROLE)],
        ]
    )
    with pytest.raises(MigrationGuardError) as exc:
        check_migration_connection(
            failing_conn,
            declared_tables=["billing_invoice"],
            policy=_policy(expected_current_user=OWNER_ROLE),
            environ={},
        )
    text = str(exc.value)
    assert "pre-migration guard REFUSED DDL" in text
    assert APP_ROLE_ENV in text
    assert format_refusal(facts, ("example reason",)).startswith("pre-migration guard REFUSED")
