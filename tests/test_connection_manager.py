"""Tests for tri-state tenant DB binding, credential split, pooler guard, and timeouts."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import pytest

from pg_rls_shield.connection_manager import (
    APP_CREDENTIAL_CLASS,
    DEFAULT_DB_ALIAS,
    MIGRATOR_CREDENTIAL_CLASS,
    MIGRATOR_SECRET_ARN_FIELD,
    SESSION_MODE_PORT,
    TRANSACTION_POOLER_PORT,
    BoundTenantDatabase,
    TenantAliasRegistry,
    TenantConnectionError,
    TenantMigratorCredentialUnavailable,
    TenantTier,
    bind_tenant_database,
    build_pooler_database_config,
    coerce_pooler_port,
    current_tenant_db_alias,
    current_tenant_db_binding,
    derive_tenant_alias,
    is_query_canceled_error,
    pg_statement_timeout,
    release_tenant_db_binding,
)


@pytest.fixture(autouse=True)
def _clean_binding() -> Any:
    release_tenant_db_binding()
    yield
    release_tenant_db_binding()


class TestTriStateTenantBinding:
    def test_unbound_and_shared_return_default_while_dedicated_resolves_or_refuses(self) -> None:
        assert current_tenant_db_binding() is None
        assert current_tenant_db_alias() == DEFAULT_DB_ALIAS

        with bind_tenant_database(tier=TenantTier.SHARED) as alias:
            assert alias == DEFAULT_DB_ALIAS
            assert current_tenant_db_binding() == BoundTenantDatabase(
                tier=TenantTier.SHARED, alias=None
            )
            # Nested matching SHARED bind succeeds.
            with bind_tenant_database(tier=TenantTier.SHARED) as inner:
                assert inner == DEFAULT_DB_ALIAS

        assert current_tenant_db_binding() is None

        with bind_tenant_database(tier=TenantTier.DEDICATED, alias="tenant_abc123") as alias:
            assert alias == "tenant_abc123"
            assert current_tenant_db_alias() == "tenant_abc123"
            # Routing disabled always yields default.
            assert current_tenant_db_alias(routing_enabled=False) == DEFAULT_DB_ALIAS
            # Nested mismatch refuses.
            with pytest.raises(TenantConnectionError, match="disagrees"):
                with bind_tenant_database(tier=TenantTier.DEDICATED, alias="tenant_other"):
                    pass
            with pytest.raises(TenantConnectionError, match="disagrees"):
                with bind_tenant_database(tier=TenantTier.SHARED):
                    pass

        assert current_tenant_db_binding() is None

    def test_failed_dedicated_enter_survives_refusing_until_explicit_release(self) -> None:
        def _boom(_tenant_id: str) -> str:
            raise TenantConnectionError("control plane unreachable")

        with pytest.raises(TenantConnectionError, match="control plane unreachable"):
            with bind_tenant_database(
                tier=TenantTier.DEDICATED,
                tenant_id="tenant-42",
                alias_resolver=_boom,
            ):
                pass

        # Still refusing inside the caller's recovery scope: NEVER silently returns "default"!
        assert current_tenant_db_binding() == BoundTenantDatabase(
            tier=TenantTier.DEDICATED, alias=None
        )
        with pytest.raises(TenantConnectionError, match="refusing to fall back"):
            current_tenant_db_alias()

        # Releasing at the request/task boundary restores clean unbound state.
        release_tenant_db_binding()
        assert current_tenant_db_alias() == DEFAULT_DB_ALIAS


class TestCredentialSplitAndSupavisorGuard:
    def test_pooler_port_defaults_to_6543_and_refuses_5432(self) -> None:
        assert coerce_pooler_port(None) == TRANSACTION_POOLER_PORT
        assert coerce_pooler_port("") == TRANSACTION_POOLER_PORT
        assert coerce_pooler_port("6543") == 6543

        with pytest.raises(TenantConnectionError, match="5432"):
            coerce_pooler_port(SESSION_MODE_PORT)
        with pytest.raises(TenantConnectionError, match="5432"):
            coerce_pooler_port("5432")

        cfg = build_pooler_database_config(
            {
                "host": "pooler.example.internal",
                "username": "app_user",
                "password": "synthetic-test-password",
                "dbname": "tenant_db",
            }
        )
        assert cfg["PORT"] == 6543
        assert cfg["CONN_MAX_AGE"] == 0
        assert cfg["DISABLE_SERVER_SIDE_CURSORS"] is True
        assert cfg["OPTIONS"] == {"prepare_threshold": None}

    def test_app_and_migrator_namespaces_are_disjoint_and_refuse_smuggling(self) -> None:
        app_alias = derive_tenant_alias("acme-corp", credential_class=APP_CREDENTIAL_CLASS)
        mig_alias = derive_tenant_alias("acme-corp", credential_class=MIGRATOR_CREDENTIAL_CLASS)
        assert app_alias != mig_alias
        assert app_alias.startswith("tenant_")
        assert mig_alias.startswith("tenant_migrator_")
        # Punctuation-similar tenants never collide.
        assert derive_tenant_alias("acme-corp") != derive_tenant_alias("acme--corp")

        fetches: list[str] = []

        def _resolve(arn: str) -> dict[str, Any]:
            fetches.append(arn)
            return {
                "host": "pooler.example.internal",
                "port": 6543,
                "user": "migrator" if "migrator" in arn else "app_runtime",
                "password": "synthetic-password",
                "dbname": "acme",
            }

        registry = TenantAliasRegistry()
        runtime_ref = {"database_secret_arn": "arn:secret:acme-app"}

        # Runtime path rejects references smuggling a migrator ARN.
        with pytest.raises(TenantConnectionError, match="app credentials only"):
            registry.register_app_alias(
                tenant_key="acme-corp",
                connection_ref={**runtime_ref, MIGRATOR_SECRET_ARN_FIELD: "arn:secret:acme-mig"},
                secret_resolver=_resolve,
            )

        registered_app = registry.register_app_alias(
            tenant_key="acme-corp",
            connection_ref=runtime_ref,
            secret_resolver=_resolve,
        )
        # Second call hits fingerprint fast path without refetching secret.
        assert (
            registry.register_app_alias(
                tenant_key="acme-corp",
                connection_ref=runtime_ref,
                secret_resolver=_resolve,
            )
            == registered_app
        )
        assert fetches == ["arn:secret:acme-app"]

        # Missing migrator credential raises dedicated subclass (never falls back to app).
        with pytest.raises(TenantMigratorCredentialUnavailable):
            registry.register_migrator_alias(
                tenant_key="acme-corp",
                runtime_ref=runtime_ref,
                migrator_payload={},
                secret_resolver=_resolve,
            )

        # Valid migrator registration lands in its own disjoint alias namespace.
        registered_mig = registry.register_migrator_alias(
            tenant_key="acme-corp",
            runtime_ref=runtime_ref,
            migrator_payload={MIGRATOR_SECRET_ARN_FIELD: "arn:secret:acme-migrator"},
            secret_resolver=_resolve,
        )
        assert registered_mig != registered_app
        assert registry.databases[registered_app]["USER"] == "app_runtime"
        assert registry.databases[registered_mig]["USER"] == "migrator"
        # Original runtime_ref was never mutated.
        assert runtime_ref["database_secret_arn"] == "arn:secret:acme-app"


class _QueryCanceled(RuntimeError):
    pgcode = "57014"


class TestSavepointStatementTimeout:
    def test_restores_on_normal_exit_and_skips_restore_sql_on_57014_abort(self) -> None:
        executed: list[tuple[str, Any]] = []
        rolled_back: list[bool] = []

        class _Cursor:
            def __enter__(self) -> _Cursor:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def execute(self, sql: str, params: Any = None) -> None:
                executed.append((sql, params))

            def fetchone(self) -> tuple[str]:
                return ("30s",)

        class _Conn:
            vendor = "postgresql"

            def cursor(self) -> _Cursor:
                return _Cursor()

        @contextmanager
        def _atomic() -> Any:
            try:
                yield
            except BaseException:
                rolled_back.append(True)
                raise

        conn = _Conn()
        with pg_statement_timeout(200, connection=conn, atomic_factory=_atomic):
            pass

        # Clamped to 500ms floor and restored cleanly on normal exit.
        assert executed == [
            ("SELECT current_setting('statement_timeout')", None),
            ("SELECT set_config('statement_timeout', %s, true)", ["500"]),
            ("SELECT set_config('statement_timeout', %s, true)", ["30s"]),
        ]

        # On PostgreSQL 57014 cancellation, NO restore SQL runs (avoids masking 25P02).
        executed.clear()
        rolled_back.clear()
        with pytest.raises(_QueryCanceled) as exc_info:
            with pg_statement_timeout(4000, connection=conn, atomic_factory=_atomic):
                raise _QueryCanceled("canceling statement due to statement timeout")

        assert is_query_canceled_error(exc_info.value)
        assert rolled_back == [True]
        assert executed == [
            ("SELECT current_setting('statement_timeout')", None),
            ("SELECT set_config('statement_timeout', %s, true)", ["4000"]),
        ]

    def test_is_query_canceled_error_walks_cause_chain(self) -> None:
        inner = _QueryCanceled("timeout")
        outer = RuntimeError("wrapped")
        outer.__cause__ = inner
        assert is_query_canceled_error(outer)
        assert not is_query_canceled_error(ValueError("unrelated"))
