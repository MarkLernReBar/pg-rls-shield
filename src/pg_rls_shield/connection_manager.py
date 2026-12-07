"""Multi-tenant database connection manager seam, credential split, and savepoint timeout guard.

Provides four mechanical isolation guarantees with zero mandatory framework
dependencies (Python 3.11+ stdlib only):

1. **Tri-state bound database ContextVar** (:class:`BoundTenantDatabase`):
   separates "no tenant context", "shared tier", "dedicated tier with resolved
   alias", and "dedicated tier with unresolved alias". The unresolved dedicated
   state refuses via :class:`TenantConnectionError` instead of falling back to
   the shared database, and survives a failed ``__enter__`` until
   :func:`release_tenant_db_binding` clears it at the request/task boundary.
2. **Strict app vs migrator credential namespace separation**:
   runtime aliases (``tenant_<digest>``) and migrator aliases
   (``tenant_migrator_<digest>``) live in disjoint namespaces derived from
   SHA-256 digests, reject cross-class credential smuggling, and never fall
   back from a missing migrator credential to the application credential.
3. **Supavisor transaction-pooler enforcement**:
   :func:`build_pooler_database_config` defaults to port ``6543``, refuses the
   ``5432`` session-mode port, disables persistent connections
   (``CONN_MAX_AGE=0``), disables server-side cursors, and disables server-side
   prepared statements (``prepare_threshold=None``).
4. **Savepoint-safe PostgreSQL statement timeout**:
   :func:`pg_statement_timeout` applies ``set_config('statement_timeout', ..., true)``
   inside a savepoint and restores the previous timeout strictly on normal exit
   after ``yield`` (never in ``finally:``) so a ``57014`` cancellation never
   triggers a masking ``25P02`` aborted-transaction error.
"""

from __future__ import annotations

import enum
import hashlib
import json
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_DB_ALIAS = "default"
TENANT_DB_ENGINE = "django.db.backends.postgresql"

TRANSACTION_POOLER_PORT = 6543
SESSION_MODE_PORT = 5432

ALIAS_PREFIX = "tenant"
MIGRATOR_ALIAS_PREFIX = f"{ALIAS_PREFIX}_migrator"
ALIAS_HASH_LENGTH = 20

APP_CREDENTIAL_CLASS = "app"
MIGRATOR_CREDENTIAL_CLASS = "migrator"
MIGRATOR_SECRET_ARN_FIELD = "database_migrator_secret_arn"

MIN_SAVEPOINT_STATEMENT_TIMEOUT_MS = 500

_HOST_KEYS = ("host", "hostname", "pooler_host")
_USER_KEYS = ("username", "user")
_PASSWORD_KEYS = ("password", "pass")
_DBNAME_KEYS = ("dbname", "database", "db_name")


class TenantTier(enum.Enum):
    """Placement tier of a tenant database."""

    SHARED = "shared"
    DEDICATED = "dedicated"


class TenantConnectionError(RuntimeError):
    """Fail-closed refusal raised whenever a tenant database cannot be bound safely."""


class TenantMigratorCredentialUnavailable(TenantConnectionError):
    """Raised when a tenant has no migrator credential provisioned (no app fallback)."""


@dataclass(frozen=True, slots=True)
class BoundTenantDatabase:
    """Tri-state bound-database token carried in the single ContextVar.

    - ``None`` (in ContextVar): no tenant context (shared default is valid).
    - ``BoundTenantDatabase(TenantTier.SHARED, None)``: shared-tier tenant.
    - ``BoundTenantDatabase(TenantTier.DEDICATED, alias)``: resolved dedicated DB.
    - ``BoundTenantDatabase(TenantTier.DEDICATED, None)``: unresolved dedicated DB
      (REFUSING state; never degrades to shared).
    """

    tier: TenantTier
    alias: str | None = None


_TENANT_DB_ALIAS: ContextVar[BoundTenantDatabase | None] = ContextVar(
    "pg_rls_shield_tenant_db_alias",
    default=None,
)


def current_tenant_db_binding() -> BoundTenantDatabase | None:
    """Return the raw tri-state :class:`BoundTenantDatabase` token (diagnostic)."""

    return _TENANT_DB_ALIAS.get()


def current_tenant_db_alias(
    *,
    routing_enabled: bool = True,
    default_alias: str = DEFAULT_DB_ALIAS,
) -> str:
    """Resolve the sanctioned database alias from the tri-state ContextVar.

    Refuses with :class:`TenantConnectionError` when a dedicated tenant is bound
    without a resolved alias so callers never silently write dedicated rows to
    the shared database.
    """

    if not routing_enabled:
        return default_alias
    bound = _TENANT_DB_ALIAS.get()
    if bound is None or bound.tier is TenantTier.SHARED:
        return default_alias
    if bound.alias:
        return bound.alias
    raise TenantConnectionError(
        "a dedicated-tier tenant is bound but its database alias never resolved; "
        "refusing to fall back to the shared database (fail closed)"
    )


def release_tenant_db_binding() -> None:
    """Clear the tri-state ContextVar unconditionally at a request or task boundary.

    Must be called once a caller finishes handling a failed
    :func:`bind_tenant_database` refusal so a pooled worker thread does not
    carry the refusing state into the next unrelated task.
    """

    _TENANT_DB_ALIAS.set(None)


def _resolve_bind_alias(
    tier: TenantTier,
    alias: str | None,
    tenant_id: str | None,
    alias_resolver: Callable[[str], str] | None,
    default_alias: str,
) -> str:
    if tier is TenantTier.SHARED:
        return default_alias
    supplied = str(alias or "").strip()
    if supplied:
        return supplied
    cleaned_tenant = str(tenant_id or "").strip()
    if not cleaned_tenant or alias_resolver is None:
        raise TenantConnectionError(
            "an alias or (tenant_id, alias_resolver) is required to bind a dedicated "
            "tenant database; fail closed"
        )
    resolved = str(alias_resolver(cleaned_tenant) or "").strip()
    if not resolved:
        raise TenantConnectionError(
            "alias_resolver returned no alias for dedicated tenant; fail closed"
        )
    return resolved


@contextmanager
def bind_tenant_database(
    *,
    tier: TenantTier,
    alias: str | None = None,
    tenant_id: str | None = None,
    alias_resolver: Callable[[str], str] | None = None,
    routing_enabled: bool = True,
    default_alias: str = DEFAULT_DB_ALIAS,
) -> Iterator[str]:
    """Bind the tri-state tenant database ContextVar without opening a transaction.

    - **Unnested**: sets ``BoundTenantDatabase(tier, None)`` BEFORE resolution so
      a failing resolve leaves the ContextVar in its REFUSING state inside the
      caller's ``except TenantConnectionError`` block until
      :func:`release_tenant_db_binding` runs.
    - **Nested**: resolves first without disturbing the outer token and asserts
      exact tier + effective-alias equality. Refuses any re-pointing or
      cross-tier nesting.
    """

    outer = _TENANT_DB_ALIAS.get()
    if outer is not None:
        resolved = _resolve_bind_alias(tier, alias, tenant_id, alias_resolver, default_alias)
        effective_outer_alias = (
            default_alias if outer.tier is TenantTier.SHARED else outer.alias
        )
        if outer.tier is not tier or effective_outer_alias != resolved:
            raise TenantConnectionError(
                "nested tenant-database bind disagrees with the enclosing bind; "
                "refusing to re-point a bound context (fail closed)"
            )
        yield current_tenant_db_alias(
            routing_enabled=routing_enabled,
            default_alias=default_alias,
        )
        return

    _TENANT_DB_ALIAS.set(BoundTenantDatabase(tier=tier, alias=None))
    entered = False
    try:
        resolved = _resolve_bind_alias(tier, alias, tenant_id, alias_resolver, default_alias)
        if resolved != default_alias:
            _TENANT_DB_ALIAS.set(BoundTenantDatabase(tier=tier, alias=resolved))
        entered = True
        yield current_tenant_db_alias(
            routing_enabled=routing_enabled,
            default_alias=default_alias,
        )
    finally:
        if entered:
            _TENANT_DB_ALIAS.set(None)


def normalize_tenant_key(tenant_key: object) -> str:
    """Normalize a tenant key (subdomain or opaque slug) or fail closed if empty."""

    if not isinstance(tenant_key, str):
        raise TenantConnectionError("tenant key must be a non-empty string; fail closed")
    cleaned = tenant_key.strip().lower()
    if not cleaned:
        raise TenantConnectionError("tenant key must not be blank; fail closed")
    return cleaned


def derive_tenant_alias(
    tenant_key: object,
    *,
    credential_class: str = APP_CREDENTIAL_CLASS,
) -> str:
    """Derive a collision-resistant alias in the credential class's own namespace.

    ``app`` produces ``tenant_<20-hex-sha256>``; ``migrator`` produces
    ``tenant_migrator_<20-hex-sha256>``. Keeping the two namespaces disjoint
    guarantees a migrator registration can never overwrite an active app alias.
    """

    normalized = normalize_tenant_key(tenant_key)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:ALIAS_HASH_LENGTH]
    if credential_class == APP_CREDENTIAL_CLASS:
        return f"{ALIAS_PREFIX}_{digest}"
    if credential_class == MIGRATOR_CREDENTIAL_CLASS:
        return f"{MIGRATOR_ALIAS_PREFIX}_{digest}"
    raise TenantConnectionError(
        f"unknown tenant credential class {credential_class!r}; fail closed"
    )


def _require_secret_field(
    payload: Mapping[str, Any],
    keys: tuple[str, ...],
    label: str,
) -> str:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip() != "":
            return value.strip()
    raise TenantConnectionError(
        f"tenant DB secret is missing a usable '{label}'; fail closed"
    )


def coerce_pooler_port(raw: Any) -> int:
    """Validate the transaction-pooler port, defaulting to 6543 and refusing 5432."""

    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return TRANSACTION_POOLER_PORT
    if isinstance(raw, bool):
        raise TenantConnectionError("tenant DB secret has a non-integer port; fail closed")
    try:
        port = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise TenantConnectionError(
            "tenant DB secret has a non-integer port; fail closed"
        ) from exc
    if port == SESSION_MODE_PORT:
        raise TenantConnectionError(
            "tenant DB secret points at the :5432 session-mode port; only the "
            "Supavisor transaction pooler (:6543) is permitted (fail closed)"
        )
    if port <= 0 or port > 65535:
        raise TenantConnectionError(
            f"tenant DB secret port {port} is outside 1..65535; fail closed"
        )
    return port


def build_pooler_database_config(secret_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Build a complete transaction-pooled PostgreSQL Django DB configuration dict."""

    host = _require_secret_field(secret_payload, _HOST_KEYS, "host")
    user = _require_secret_field(secret_payload, _USER_KEYS, "username")
    password = _require_secret_field(secret_payload, _PASSWORD_KEYS, "password")
    dbname = _require_secret_field(secret_payload, _DBNAME_KEYS, "dbname")
    port = coerce_pooler_port(secret_payload.get("port"))
    return {
        "ENGINE": TENANT_DB_ENGINE,
        "HOST": host,
        "PORT": port,
        "USER": user,
        "PASSWORD": password,
        "NAME": dbname,
        "CONN_MAX_AGE": 0,
        "DISABLE_SERVER_SIDE_CURSORS": True,
        "OPTIONS": {"prepare_threshold": None},
        "ATOMIC_REQUESTS": False,
        "AUTOCOMMIT": True,
        "CONN_HEALTH_CHECKS": False,
        "TIME_ZONE": None,
        "TEST": {},
    }


def _reference_fingerprint(tenant_key: str, connection_ref: Mapping[str, Any]) -> str:
    material = json.dumps(
        {
            "tenant_key": tenant_key,
            "database_secret_arn": connection_ref.get("database_secret_arn"),
            "customer_managed_key_arn": connection_ref.get("customer_managed_key_arn"),
            "customer_managed_key_revoked": bool(
                connection_ref.get("customer_managed_key_revoked")
            ),
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _assert_reference_routable(tenant_key: str, connection_ref: Mapping[str, Any]) -> None:
    if connection_ref.get("customer_managed_key_revoked"):
        raise TenantConnectionError(
            f"tenant {tenant_key!r} has a revoked customer-managed key; fail closed"
        )
    if not connection_ref.get("database_secret_arn"):
        raise TenantConnectionError(
            f"tenant {tenant_key!r} has no database_secret_arn; fail closed"
        )


@dataclass(frozen=True, slots=True)
class AliasRegistration:
    """Process-level record binding one alias to one tenant key and fingerprint."""

    tenant_key: str
    credential_class: str
    fingerprint: str


class SecretResolver(Protocol):
    """Port resolving an opaque secret ARN/ID into a DB credential mapping."""

    def __call__(self, secret_arn: str) -> Mapping[str, Any]: ...


class TenantAliasRegistry:
    """Thread-safe registry separating ``app`` and ``migrator`` tenant DB aliases.

    Stores built configurations in ``databases`` (e.g. a plain dict or Django's
    ``connections.databases``), refuses cross-tenant hash collisions, refuses
    cross-class credential smuggling, and reuses unchanged aliases without
    refetching secrets.
    """

    def __init__(self, databases: dict[str, dict[str, Any]] | None = None) -> None:
        self.databases: dict[str, dict[str, Any]] = {} if databases is None else databases
        self._registrations: dict[str, AliasRegistration] = {}
        self._lock = threading.Lock()

    def registered_aliases(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._registrations)

    def get_registration(self, alias: str) -> AliasRegistration | None:
        with self._lock:
            return self._registrations.get(alias)

    def _register(
        self,
        *,
        tenant_key: str,
        connection_ref: Mapping[str, Any],
        credential_class: str,
        secret_resolver: SecretResolver,
    ) -> str:
        alias = derive_tenant_alias(tenant_key, credential_class=credential_class)
        fingerprint = _reference_fingerprint(tenant_key, connection_ref)
        secret_arn = str(connection_ref["database_secret_arn"])

        with self._lock:
            existing = self._registrations.get(alias)
            if existing is not None and existing.tenant_key != tenant_key:
                raise TenantConnectionError(
                    f"DB alias {alias!r} is already bound to a different tenant; "
                    "refusing to share a physical connection (fail closed)"
                )
            if (
                existing is not None
                and existing.fingerprint == fingerprint
                and alias in self.databases
            ):
                return alias

        # Resolve secret outside the lock so network I/O never stalls other tenants.
        try:
            secret_payload = secret_resolver(secret_arn)
        except TenantConnectionError:
            raise
        except Exception as exc:
            raise TenantConnectionError(
                f"could not resolve DB secret for tenant {tenant_key!r}: {type(exc).__name__}"
            ) from None

        config = build_pooler_database_config(secret_payload)

        with self._lock:
            existing = self._registrations.get(alias)
            if existing is not None and existing.tenant_key != tenant_key:
                raise TenantConnectionError(
                    f"DB alias {alias!r} is already bound to a different tenant; "
                    "refusing to share a physical connection (fail closed)"
                )
            self.databases[alias] = config
            self._registrations[alias] = AliasRegistration(
                tenant_key=tenant_key,
                credential_class=credential_class,
                fingerprint=fingerprint,
            )
        return alias

    def register_app_alias(
        self,
        *,
        tenant_key: object,
        connection_ref: Mapping[str, Any],
        secret_resolver: SecretResolver,
    ) -> str:
        """Register a runtime ``app`` alias; refuses references carrying a migrator ARN."""

        normalized = normalize_tenant_key(tenant_key)
        if MIGRATOR_SECRET_ARN_FIELD in connection_ref:
            raise TenantConnectionError(
                f"runtime reference for {normalized!r} carries {MIGRATOR_SECRET_ARN_FIELD!r}; "
                "runtime aliases accept app credentials only (fail closed)"
            )
        _assert_reference_routable(normalized, connection_ref)
        return self._register(
            tenant_key=normalized,
            connection_ref=connection_ref,
            credential_class=APP_CREDENTIAL_CLASS,
            secret_resolver=secret_resolver,
        )

    def register_migrator_alias(
        self,
        *,
        tenant_key: object,
        runtime_ref: Mapping[str, Any],
        migrator_payload: Mapping[str, Any] | None,
        secret_resolver: SecretResolver,
    ) -> str:
        """Register a disjoint ``migrator`` alias by replacing ``database_secret_arn``.

        Refuses to fall back to the application credential when no migrator
        secret ARN is provisioned (:class:`TenantMigratorCredentialUnavailable`).
        """

        normalized = normalize_tenant_key(tenant_key)
        if migrator_payload is None:
            raise TenantConnectionError(
                f"no migrator reference for tenant {normalized!r}; fail closed"
            )
        migrator_arn = migrator_payload.get(MIGRATOR_SECRET_ARN_FIELD)
        if not isinstance(migrator_arn, str) or not migrator_arn.strip():
            raise TenantMigratorCredentialUnavailable(
                f"tenant {normalized!r} has no migrator credential provisioned; "
                "refusing to fall back to the runtime app credential (fail closed)"
            )
        cleaned_arn = migrator_arn.strip()

        # Compose by construction (never mutate runtime_ref) and assert replacement.
        composed_ref = {**runtime_ref, "database_secret_arn": cleaned_arn}
        if MIGRATOR_SECRET_ARN_FIELD in composed_ref:
            raise TenantConnectionError(
                f"migrator reference for {normalized!r} still carries "
                f"{MIGRATOR_SECRET_ARN_FIELD!r}; migrator ARN must replace "
                "database_secret_arn rather than sit alongside it (fail closed)"
            )
        if composed_ref.get("database_secret_arn") != cleaned_arn:
            raise TenantConnectionError(
                f"migrator reference for {normalized!r} did not substitute migrator ARN"
            )
        _assert_reference_routable(normalized, composed_ref)
        return self._register(
            tenant_key=normalized,
            connection_ref=composed_ref,
            credential_class=MIGRATOR_CREDENTIAL_CLASS,
            secret_resolver=secret_resolver,
        )


def is_query_canceled_error(exc: BaseException) -> bool:
    """Return True when ``exc`` (or its ``__cause__`` chain) carries PostgreSQL SQLSTATE 57014."""

    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for attr in ("sqlstate", "pgcode"):
            if getattr(current, attr, None) == "57014":
                return True
        current = current.__cause__
    return False


@contextmanager
def pg_statement_timeout(
    timeout_ms: int,
    *,
    connection: Any,
    atomic_factory: Callable[[], AbstractContextManager[Any]],
    min_timeout_ms: int = MIN_SAVEPOINT_STATEMENT_TIMEOUT_MS,
) -> Iterator[None]:
    """Enforce a PostgreSQL ``statement_timeout`` inside a savepoint with normal-exit restore.

    Restores the previous ``statement_timeout`` strictly after ``yield`` on
    normal exit — never inside a ``finally:`` block. After a PostgreSQL
    ``57014`` query cancellation, the subtransaction is aborted; issuing a
    restore ``SELECT set_config(...)`` in ``finally:`` would fail with ``25P02``
    and mask the original ``57014`` cancellation, whereas letting the savepoint
    context manager roll back automatically reverts the ``is_local=true`` GUC.
    """

    if getattr(connection, "vendor", "postgresql") != "postgresql":
        yield
        return

    bounded_ms = max(int(min_timeout_ms), int(timeout_ms))
    with atomic_factory():
        with connection.cursor() as cur:
            cur.execute("SELECT current_setting('statement_timeout')")
            row = cur.fetchone()
            prev_timeout = str(row[0]) if row else "0"
            cur.execute(
                "SELECT set_config('statement_timeout', %s, true)",
                [str(bounded_ms)],
            )
        yield
        with connection.cursor() as cur:
            cur.execute(
                "SELECT set_config('statement_timeout', %s, true)",
                [prev_timeout],
            )
