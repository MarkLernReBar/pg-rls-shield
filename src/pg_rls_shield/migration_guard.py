"""Fail-closed pre-migration DDL provenance guard for PostgreSQL.

Enforces five invariants before schema or data migrations run on PostgreSQL:

1. **Governed connection**: the database alias is declared, ``migrator_role`` is
   configured, and ``session_user`` is never the runtime application role.
2. **Role/database-sourced ``lock_timeout``**: non-zero, within any configured
   ceiling, and verified against an ALLOWLIST (``{'user', 'database',
   'database user'}``) via ``pg_db_role_setting`` keyed on ``session_user``'s OID.
3. **Role/database-sourced ``statement_timeout``**: within configured bounds
   under the same provenance allowlist.
4. **``(session_user, current_user)`` identity pair**: checks ``session_user``
   (never ``current_user`` alone) against ``migrator_role``, and checks
   ``current_user`` against ``expected_current_user`` when ``SET ROLE`` to a
   common owner role is required.
5. **Declared RLS table ownership**: ``current_user`` owns every existing table
   in the declared RLS table list so unforced RLS data migrations do not
   silently read zero rows. An empty declared table list refuses rather than
   passing vacuously.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

GUARD_DISABLED_ENV = "MIGRATION_GUARD_DISABLED"
GUARD_DISABLED_VALUE = "1"

MIGRATOR_ROLE_ENV = "MIGRATION_MIGRATOR_ROLE"
APP_ROLE_ENV = "MIGRATION_APP_ROLE"
EXPECTED_CURRENT_USER_ENV = "MIGRATION_EXPECTED_CURRENT_USER"
MIN_STATEMENT_TIMEOUT_ENV = "MIGRATION_MIN_STATEMENT_TIMEOUT_MS"
MAX_STATEMENT_TIMEOUT_ENV = "MIGRATION_MAX_STATEMENT_TIMEOUT_MS"
MAX_LOCK_TIMEOUT_ENV = "MIGRATION_MAX_LOCK_TIMEOUT_MS"

DEFAULT_MIN_STATEMENT_TIMEOUT_MS = 1_000.0
DEFAULT_MAX_STATEMENT_TIMEOUT_MS = 1_800_000.0

#: Provenance allowlist, never a denylist. A denylist would silently admit
#: ``override``, ``environment variable``, or ``command line``.
ROLE_SOURCED_PROVENANCE: frozenset[str] = frozenset({"user", "database", "database user"})

_RANK_TO_SOURCE = {3: "database user", 2: "user", 1: "database"}

GUARDED_SETTINGS: tuple[str, ...] = ("lock_timeout", "statement_timeout")

_DURATION_UNITS_MS: dict[str, float] = {
    "us": 0.001,
    "ms": 1.0,
    "s": 1_000.0,
    "min": 60_000.0,
    "h": 3_600_000.0,
    "d": 86_400_000.0,
}

DISPATCH_UID = "pg_rls_shield.migration_guard.pre_migration_guard"

_ENFORCED_ALIASES: set[tuple[int, str]] = set()


class MigrationGuardError(RuntimeError):
    """Raised when a migration connection fails the fail-closed DDL provenance guard."""


@dataclass(frozen=True)
class GucFact:
    """Observed duration GUC value and provenance for a PostgreSQL session."""

    name: str
    milliseconds: float | None
    raw_value: str
    effective_source: str
    role_setting_source: str | None

    @property
    def provenance(self) -> str:
        """``pg_db_role_setting`` is normative; ``pg_settings.source`` is fallback."""

        return self.role_setting_source or self.effective_source


@dataclass(frozen=True)
class MigrationConnectionFacts:
    """Read-only snapshot of migration connection identity, timeouts, and table ownership."""

    alias: str
    alias_is_declared: bool
    session_user: str
    current_user: str
    database: str
    gucs: Mapping[str, GucFact]
    #: Map of declared RLS table -> owner role, or ``None`` if not yet created.
    #: Defaults to empty, which fails closed so callers cannot skip ownership checks.
    declared_table_owners: Mapping[str, str | None] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MigrationConnectionFacts:
        raw_gucs = payload.get("gucs") or {}
        gucs: dict[str, GucFact] = {}
        for name, item in raw_gucs.items():
            raw_val = str(item.get("raw_value", ""))
            ms = item.get("milliseconds")
            parsed_ms = float(ms) if ms is not None else parse_duration_ms(raw_val)
            gucs[str(name)] = GucFact(
                name=str(name),
                milliseconds=parsed_ms,
                raw_value=raw_val,
                effective_source=str(item.get("effective_source", "")),
                role_setting_source=(
                    str(item["role_setting_source"])
                    if item.get("role_setting_source") is not None
                    else None
                ),
            )
        owners_raw = payload.get("declared_table_owners") or {}
        owners: dict[str, str | None] = {
            str(table): (str(owner) if owner is not None else None)
            for table, owner in owners_raw.items()
        }
        return cls(
            alias=str(payload.get("alias", "default")),
            alias_is_declared=bool(payload.get("alias_is_declared", True)),
            session_user=str(payload.get("session_user", "")),
            current_user=str(payload.get("current_user", "")),
            database=str(payload.get("database", "")),
            gucs=gucs,
            declared_table_owners=owners,
        )


@dataclass(frozen=True)
class MigrationGuardPolicy:
    """Declared expectations evaluated against :class:`MigrationConnectionFacts`."""

    migrator_role: str
    app_role: str = ""
    expected_current_user: str = ""
    min_statement_timeout_ms: float = DEFAULT_MIN_STATEMENT_TIMEOUT_MS
    max_statement_timeout_ms: float = DEFAULT_MAX_STATEMENT_TIMEOUT_MS
    max_lock_timeout_ms: float | None = None

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> MigrationGuardPolicy:
        env = os.environ if environ is None else environ
        min_st = _float_env(env, MIN_STATEMENT_TIMEOUT_ENV, DEFAULT_MIN_STATEMENT_TIMEOUT_MS)
        max_st = _float_env(env, MAX_STATEMENT_TIMEOUT_ENV, DEFAULT_MAX_STATEMENT_TIMEOUT_MS)
        return cls(
            migrator_role=env.get(MIGRATOR_ROLE_ENV, "").strip(),
            app_role=env.get(APP_ROLE_ENV, "").strip(),
            expected_current_user=env.get(EXPECTED_CURRENT_USER_ENV, "").strip(),
            min_statement_timeout_ms=(
                DEFAULT_MIN_STATEMENT_TIMEOUT_MS if min_st is None else min_st
            ),
            max_statement_timeout_ms=(
                DEFAULT_MAX_STATEMENT_TIMEOUT_MS if max_st is None else max_st
            ),
            max_lock_timeout_ms=_float_env(env, MAX_LOCK_TIMEOUT_ENV, None),
        )


def _float_env(env: Mapping[str, str], name: str, default: float | None) -> float | None:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise MigrationGuardError(
            f"pre-migration guard: {name}={raw!r} is not a number."
        ) from exc


def guard_is_enforced(environ: Mapping[str, str] | None = None) -> bool:
    """Read ``MIGRATION_GUARD_DISABLED`` at call time. Never cached at import time."""

    env = os.environ if environ is None else environ
    return env.get(GUARD_DISABLED_ENV, "").strip() != GUARD_DISABLED_VALUE


def parse_duration_ms(raw: str) -> float | None:
    """Parse a PostgreSQL duration GUC (``0``, ``5000``, ``5s``, ``2min``) to milliseconds."""

    value = raw.strip().strip("'\"").lower()
    if not value:
        return None
    for unit, factor in sorted(_DURATION_UNITS_MS.items(), key=lambda kv: -len(kv[0])):
        if value.endswith(unit):
            try:
                return float(value[: -len(unit)].strip()) * factor
            except ValueError:
                return None
    try:
        return float(value)
    except ValueError:
        return None


_ROLE_SETTING_SQL = """
SELECT
    CASE
        WHEN s.setrole <> 0 AND s.setdatabase <> 0 THEN 3
        WHEN s.setrole <> 0 THEN 2
        ELSE 1
    END AS specificity,
    s.setconfig
FROM pg_db_role_setting s
WHERE (
        s.setrole = (SELECT r.oid FROM pg_roles r WHERE r.rolname = session_user)
        OR (
            s.setrole = 0
            AND s.setdatabase = (
                SELECT d.oid FROM pg_database d WHERE d.datname = current_database()
            )
        )
    )
  AND (
        s.setdatabase = 0
        OR s.setdatabase = (
            SELECT d.oid FROM pg_database d WHERE d.datname = current_database()
        )
    )
ORDER BY specificity ASC
"""

_DECLARED_TABLE_OWNER_SQL = """
SELECT c.relname, pg_get_userbyid(c.relowner)
FROM pg_class c
WHERE c.relkind IN ('r', 'p')
  AND c.relname = ANY(%s)
  AND pg_table_is_visible(c.oid)
"""


def _read_role_settings(cursor: Any) -> dict[str, tuple[str, str]]:
    cursor.execute(_ROLE_SETTING_SQL)
    resolved: dict[str, tuple[str, str]] = {}
    for specificity, setconfig in cursor.fetchall():
        for entry in setconfig or []:
            name, _, value = str(entry).partition("=")
            name = name.strip().lower()
            if name in GUARDED_SETTINGS:
                resolved[name] = (value, _RANK_TO_SOURCE[int(specificity)])
    return resolved


def _read_declared_table_owners(
    cursor: Any, declared_tables: Iterable[str]
) -> dict[str, str | None]:
    declared = sorted({str(t) for t in declared_tables if str(t).strip()})
    if not declared:
        return {}
    cursor.execute(_DECLARED_TABLE_OWNER_SQL, [declared])
    present = {str(name): str(owner) for name, owner in cursor.fetchall()}
    return {table: present.get(table) for table in declared}


def read_connection_facts(
    connection: Any,
    *,
    declared_tables: Iterable[str],
    alias: str | None = None,
    alias_is_declared: bool = True,
) -> MigrationConnectionFacts:
    """Snapshot identity, guarded GUCs, and RLS table owners with read-only SELECTs."""

    resolved_alias = str(alias if alias is not None else getattr(connection, "alias", "default"))
    with connection.cursor() as cursor:
        cursor.execute("SELECT session_user, current_user, current_database()")
        session_user, current_user, database = (str(value) for value in cursor.fetchone())

        role_settings = _read_role_settings(cursor)

        cursor.execute(
            "SELECT name, setting, source FROM pg_settings WHERE name = ANY(%s)",
            [list(GUARDED_SETTINGS)],
        )
        effective = {
            str(name): (str(value), str(source)) for name, value, source in cursor.fetchall()
        }

        declared_table_owners = _read_declared_table_owners(cursor, declared_tables)

    gucs: dict[str, GucFact] = {}
    for name in GUARDED_SETTINGS:
        if name not in effective:
            continue
        effective_value, effective_source = effective[name]
        role_value, role_source = role_settings.get(name, (None, None))
        raw_value = role_value if role_value is not None else effective_value
        gucs[name] = GucFact(
            name=name,
            milliseconds=parse_duration_ms(raw_value),
            raw_value=raw_value,
            effective_source=effective_source,
            role_setting_source=role_source,
        )

    return MigrationConnectionFacts(
        alias=resolved_alias,
        alias_is_declared=alias_is_declared,
        session_user=session_user,
        current_user=current_user,
        database=database,
        gucs=gucs,
        declared_table_owners=declared_table_owners,
    )


def _evaluate_guc(
    facts: MigrationConnectionFacts,
    name: str,
    *,
    minimum_ms: float,
    maximum_ms: float | None,
) -> list[str]:
    fact = facts.gucs.get(name)
    if fact is None:
        return [f"'{name}' could not be read from pg_settings on this connection."]

    reasons: list[str] = []
    if fact.provenance not in ROLE_SOURCED_PROVENANCE:
        reasons.append(
            f"'{name}' is not sourced from the migrator role or the database: "
            f"pg_db_role_setting carries no '{name}' for session_user "
            f"{facts.session_user!r}, and pg_settings reports source="
            f"{fact.effective_source!r} (allowed: {sorted(ROLE_SOURCED_PROVENANCE)}). "
            f"Fix with ALTER ROLE <migrator> IN DATABASE <db> SET {name} = ...;"
        )
    if fact.milliseconds is None:
        reasons.append(f"'{name}' is {fact.raw_value!r}, which is not a parseable duration.")
        return reasons
    if fact.milliseconds < minimum_ms:
        reasons.append(
            f"'{name}' is {fact.milliseconds:.0f}ms (source={fact.provenance!r}); expected at "
            f"least {minimum_ms:.0f}ms. Zero means unbounded, allowing DDL to block writers."
        )
    if maximum_ms is not None and fact.milliseconds > maximum_ms:
        reasons.append(
            f"'{name}' is {fact.milliseconds:.0f}ms (source={fact.provenance!r}); expected at "
            f"most {maximum_ms:.0f}ms."
        )
    return reasons


def _evaluate_declared_table_ownership(
    facts: MigrationConnectionFacts,
    policy: MigrationGuardPolicy,
) -> list[str]:
    if not facts.declared_table_owners:
        return [
            "the declared RLS table map is empty, so the table-ownership assertion would "
            "pass vacuously. Refusing rather than migrating without ownership proof."
        ]
    foreign = sorted(
        (table, owner)
        for table, owner in facts.declared_table_owners.items()
        if owner is not None and owner != facts.current_user
    )
    if not foreign:
        return []
    listed = ", ".join(f"{table} (owner {owner!r})" for table, owner in foreign)
    if policy.expected_current_user:
        expected = (
            f"{EXPECTED_CURRENT_USER_ENV} is declared as {policy.expected_current_user!r}."
        )
    else:
        expected = (
            f"{EXPECTED_CURRENT_USER_ENV} is not declared, so the guard cannot tell "
            "whether SET ROLE was intended."
        )
    return [
        f"current_user {facts.current_user!r} is not the owner of {len(foreign)} declared "
        f"RLS table(s): {listed}. Only the table owner is exempt from unforced RLS, so an "
        f"unbound data migration on this connection would see zero rows. SET ROLE to the "
        f"owning role before migrating or transfer ownership. {expected}"
    ]


def evaluate_migration_guard(
    facts: MigrationConnectionFacts,
    policy: MigrationGuardPolicy,
) -> tuple[str, ...]:
    """Pure evaluator returning every refusal reason. An empty tuple means pass."""

    reasons: list[str] = []

    if not facts.alias_is_declared:
        reasons.append(
            f"alias {facts.alias!r} is not a declared database; refusing DDL on an "
            "undeclared connection."
        )
    if not policy.migrator_role:
        reasons.append(
            f"{MIGRATOR_ROLE_ENV} is not set, so the guard cannot distinguish the migrator "
            f"credential from the runtime app credential. Declare the migrator role, or set "
            f"{GUARD_DISABLED_ENV}={GUARD_DISABLED_VALUE} for an ephemeral database."
        )
    if policy.app_role and facts.session_user == policy.app_role:
        reasons.append(
            f"session_user is {facts.session_user!r}, the declared runtime application role "
            f"({APP_ROLE_ENV}). The app credential must not hold DDL."
        )
    if policy.migrator_role and facts.session_user != policy.migrator_role:
        reasons.append(
            f"session_user is {facts.session_user!r} but the declared migrator is "
            f"{policy.migrator_role!r} (current_user={facts.current_user!r})."
        )
    if policy.expected_current_user and facts.current_user != policy.expected_current_user:
        reasons.append(
            f"expected the (session_user, current_user) pair "
            f"({policy.migrator_role!r}, {policy.expected_current_user!r}) but got "
            f"({facts.session_user!r}, {facts.current_user!r}); SET ROLE to the owning role "
            "has not been applied."
        )

    reasons.extend(_evaluate_declared_table_ownership(facts, policy))
    reasons.extend(
        _evaluate_guc(
            facts,
            "lock_timeout",
            minimum_ms=1.0,
            maximum_ms=policy.max_lock_timeout_ms,
        )
    )
    reasons.extend(
        _evaluate_guc(
            facts,
            "statement_timeout",
            minimum_ms=policy.min_statement_timeout_ms,
            maximum_ms=policy.max_statement_timeout_ms,
        )
    )
    return tuple(reasons)


def format_refusal(facts: MigrationConnectionFacts, reasons: tuple[str, ...]) -> str:
    bullets = "\n".join(f"  - {reason}" for reason in reasons)
    return (
        f"pre-migration guard REFUSED DDL on alias {facts.alias!r} "
        f"(database={facts.database!r}, session_user={facts.session_user!r}, "
        f"current_user={facts.current_user!r}):\n{bullets}\n"
        f"This guard is fail-closed. Set {GUARD_DISABLED_ENV}={GUARD_DISABLED_VALUE} only "
        "for ephemeral or throwaway databases."
    )


def check_migration_connection(
    connection: Any,
    *,
    declared_tables: Iterable[str],
    policy: MigrationGuardPolicy | None = None,
    alias_is_declared: bool = True,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Assert ``connection`` satisfies all five DDL provenance rules, or raise.

    No-ops on non-PostgreSQL vendors and when ``MIGRATION_GUARD_DISABLED=1``.
    """

    vendor = getattr(connection, "vendor", "postgresql")
    if vendor != "postgresql":
        return
    if not guard_is_enforced(environ):
        logger.warning(
            "pre-migration guard DISABLED via %s=%s for alias %r; DDL will run unchecked.",
            GUARD_DISABLED_ENV,
            GUARD_DISABLED_VALUE,
            getattr(connection, "alias", "default"),
        )
        return

    resolved_policy = (
        policy if policy is not None else MigrationGuardPolicy.from_environ(environ)
    )
    facts = read_connection_facts(
        connection,
        declared_tables=declared_tables,
        alias_is_declared=alias_is_declared,
    )
    reasons = evaluate_migration_guard(facts, resolved_policy)
    if reasons:
        raise MigrationGuardError(format_refusal(facts, reasons))
    logger.info(
        "pre-migration guard PASSED for alias %r (database=%r, session_user=%r).",
        facts.alias,
        facts.database,
        facts.session_user,
    )


def reset_enforcement_memo() -> None:
    """Clear the per-process pass memo (tests only)."""

    _ENFORCED_ALIASES.clear()


def install_django_pre_migrate_guard(
    *,
    declared_tables: Iterable[str] | Callable[[], Iterable[str]],
    dispatch_uid: str = DISPATCH_UID,
) -> None:
    """Bind the fail-closed guard to Django's ``pre_migrate`` signal (requires ``[django]``)."""

    from django.conf import settings
    from django.db import connections
    from django.db.models.signals import pre_migrate

    def _receiver(sender: Any = None, using: str = "default", **kwargs: Any) -> None:
        key = (os.getpid(), using)
        if key in _ENFORCED_ALIASES:
            return
        tables = declared_tables() if callable(declared_tables) else declared_tables
        check_migration_connection(
            connections[using],
            declared_tables=tables,
            alias_is_declared=using in settings.DATABASES,
        )
        _ENFORCED_ALIASES.add(key)

    pre_migrate.connect(_receiver, dispatch_uid=dispatch_uid)
