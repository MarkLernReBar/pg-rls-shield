"""NOBYPASSRLS non-owner role harness and differential row-count probe runner.

PostgreSQL exempts superusers, ``BYPASSRLS`` roles, and table owners (without
``FORCE ROW LEVEL SECURITY``) from RLS policies. Tests executed under the default
superuser or table-owner role therefore pass vacuously regardless of whether
``app.tenant_id`` was bound.

This module provides two complementary primitives:

1. :func:`non_owner_role`: creates an ephemeral ``NOLOGIN NOSUPERUSER NOBYPASSRLS``
   role with caller-specified table grants, runs ``SET ROLE``, asserts in
   ``pg_roles`` that ``(current_user, rolsuper, rolbypassrls) == (role, False, False)``,
   and unconditionally runs ``RESET ROLE`` + ``DROP ROLE`` in ``finally``.
2. :func:`classify` and :func:`run_probes`: executes each read probe twice under
   the non-owner role (unbound first in autocommit, bound second inside an inner
   transaction) to prove whether the returned row count depends on the tenant bind::

       unbound_rows == 0  AND  bound_rows > 0  ->  tenant_sensitive_unbound

   When ``bound_rows == 0``, the probe is classified ``undecidable`` rather than
   silently passing or fabricating a defect.
"""

from __future__ import annotations

import contextlib
import json
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

VERDICT_TENANT_SENSITIVE_UNBOUND = "tenant_sensitive_unbound"
VERDICT_TENANT_INSENSITIVE = "tenant_insensitive"
VERDICT_SCOPED = "scoped"
VERDICT_UNDECIDABLE = "undecidable"

VERDICTS: tuple[str, ...] = (
    VERDICT_TENANT_SENSITIVE_UNBOUND,
    VERDICT_TENANT_INSENSITIVE,
    VERDICT_SCOPED,
    VERDICT_UNDECIDABLE,
)

DEFAULT_DB_ALIAS = "default"

#: One table grant pair: ``(privileges, table)``, e.g. ``("SELECT, UPDATE", "orders")``.
Grant = tuple[str, str]
#: One policy preflight pair: ``(table, policy_name)``.
PolicyRequirement = tuple[str, str]

_CREATE_ROLE_SQL = (
    "CREATE ROLE {role} NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE "
    "NOINHERIT NOREPLICATION NOBYPASSRLS"
)

_DROP_PROBE_ROLE_SQL = """
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = %s) THEN
        EXECUTE 'REVOKE ALL ON ALL TABLES IN SCHEMA '
            || quote_ident(%s) || ' FROM ' || quote_ident(%s);
        EXECUTE 'REVOKE ALL ON SCHEMA ' || quote_ident(%s) || ' FROM ' || quote_ident(%s);
        EXECUTE 'DROP ROLE ' || quote_ident(%s);
    END IF;
END $$;
"""


def quote_pg_ident(identifier: str) -> str:
    """Safely double-quote a PostgreSQL identifier."""

    if not identifier or "\x00" in identifier:
        raise ValueError(f"invalid PostgreSQL identifier: {identifier!r}")
    return '"' + identifier.replace('"', '""') + '"'


def _drop_probe_role(cursor: Any, role: str, schema: str) -> None:
    cursor.execute(_DROP_PROBE_ROLE_SQL, [role, schema, role, schema, role, role])


@contextlib.contextmanager
def non_owner_role(
    *,
    role: str,
    grants: Sequence[Grant],
    connection: Any = None,
    require_policies: Sequence[PolicyRequirement] | None = None,
    schema: str = "public",
    using: str = DEFAULT_DB_ALIAS,
) -> Iterator[None]:
    """Assume a freshly created ``NOBYPASSRLS`` non-owner role, then drop it.

    Works with any DB-API / psycopg / Django connection passed via ``connection``.
    If ``connection`` is omitted, resolves ``django.db.connections[using]``.
    Refuses non-PostgreSQL connections loudly rather than skipping silently.
    """

    if connection is None:
        from django.db import connections

        connection = connections[using]

    vendor = getattr(connection, "vendor", "postgresql")
    if vendor != "postgresql":
        raise RuntimeError(
            f"non_owner_role requires PostgreSQL (got vendor={vendor!r}); refusing to skip "
            "silently because RLS assertions would be vacuous."
        )

    ops = getattr(connection, "ops", None)
    quote = ops.quote_name if ops is not None and hasattr(ops, "quote_name") else quote_pg_ident
    quoted_role = quote(role)
    quoted_schema = quote(schema)

    try:
        with connection.cursor() as cursor:
            for table, policy_name in require_policies or ():
                cursor.execute(
                    "SELECT 1 FROM pg_policies WHERE tablename = %s AND policyname = %s",
                    [table, policy_name],
                )
                if cursor.fetchone() is None:
                    raise AssertionError(
                        f"no policy {policy_name!r} on {table!r}: RLS policies are absent, "
                        "so every assertion under this manager would pass vacuously."
                    )
            _drop_probe_role(cursor, role, schema)
            cursor.execute(_CREATE_ROLE_SQL.format(role=quoted_role))
            cursor.execute(f"GRANT USAGE ON SCHEMA {quoted_schema} TO {quoted_role}")
            for privileges, table in grants:
                cursor.execute(
                    f"GRANT {privileges} ON {quote(table)} TO {quoted_role}"
                )
            cursor.execute(f"SET ROLE {quoted_role}")
            cursor.execute(
                "SELECT current_user, rolsuper, rolbypassrls "
                "FROM pg_roles WHERE rolname = current_user"
            )
            observed = cursor.fetchone()
            if observed != (role, False, False):
                raise AssertionError(
                    f"probe role is not a non-owner: expected {(role, False, False)!r}, "
                    f"observed {observed!r}. Under SUPERUSER or BYPASSRLS the RLS policies "
                    "do not apply."
                )
        yield
    finally:
        with connection.cursor() as cursor:
            cursor.execute("RESET ROLE")
            _drop_probe_role(cursor, role, schema)


def classify(*, bound_rows: int | None, unbound_rows: int | None) -> tuple[str, str]:
    """Classify one probe's bound and unbound row counts. Pure; zero I/O."""

    if bound_rows is None or unbound_rows is None:
        return VERDICT_UNDECIDABLE, "no arm was measured for this probe"
    if bound_rows == 0:
        return (
            VERDICT_UNDECIDABLE,
            "the bound arm returned 0 rows, so this probe cannot prove that the bind "
            "restored visibility; the tenant may own no rows here",
        )
    if unbound_rows == 0:
        return VERDICT_TENANT_SENSITIVE_UNBOUND, ""
    if bound_rows == unbound_rows:
        return VERDICT_TENANT_INSENSITIVE, ""
    return VERDICT_SCOPED, ""


@dataclass(frozen=True)
class Probe:
    """One read site under differential test."""

    site: str
    rows: Callable[[], int] | None = None
    tenant_id: str | None = None
    tables: tuple[str, ...] = ()
    undecidable_reason: str = ""


@dataclass(frozen=True)
class ProbeResult:
    """Measured bound and unbound row counts and resulting verdict."""

    site: str
    bound_rows: int | None
    unbound_rows: int | None
    verdict: str
    reason: str = ""


@dataclass
class Report:
    """Differential probe report carrying the exercised denominator."""

    results: list[ProbeResult] = field(default_factory=list)

    @property
    def sites_exercised(self) -> int:
        return len(self.results)

    def counts(self) -> dict[str, int]:
        tally = Counter(result.verdict for result in self.results)
        return {verdict: tally.get(verdict, 0) for verdict in VERDICTS}

    @property
    def silent_zero_findings(self) -> list[ProbeResult]:
        return [r for r in self.results if r.verdict == VERDICT_TENANT_SENSITIVE_UNBOUND]

    @property
    def has_defects(self) -> bool:
        return bool(self.silent_zero_findings)


def render_report(results: Sequence[ProbeResult]) -> str:
    """Render a human-readable differential report with exercised denominators."""

    lines = [f"{'site':<48} {'bound':>7} {'unbound':>8}  verdict"]
    for result in results:
        bound = "-" if result.bound_rows is None else str(result.bound_rows)
        unbound = "-" if result.unbound_rows is None else str(result.unbound_rows)
        lines.append(f"{result.site:<48} {bound:>7} {unbound:>8}  {result.verdict}")
    report = Report(list(results))
    lines.append("")
    lines.append(f"sites exercised: {report.sites_exercised}")
    counts = report.counts()
    lines.append("counts: " + " ".join(f"{verdict}={counts[verdict]}" for verdict in VERDICTS))
    undecidable = [r for r in results if r.verdict == VERDICT_UNDECIDABLE]
    if undecidable:
        lines.append("undecidable:")
        for result in undecidable:
            lines.append(f"  {result.site}: {result.reason}")
    return "\n".join(lines)


def as_json(results: Sequence[ProbeResult]) -> str:
    """Render the machine-readable JSON differential report."""

    report = Report(list(results))
    return json.dumps(
        {
            "sites_exercised": report.sites_exercised,
            "counts": report.counts(),
            "results": [asdict(result) for result in results],
        },
        indent=2,
        sort_keys=True,
    )


def run_probes(
    probes: Sequence[Probe],
    *,
    role_context: Callable[[str, Sequence[Grant]], contextlib.AbstractContextManager[Any]],
    atomic_context: Callable[[], contextlib.AbstractContextManager[Any]],
    bind_tenant: Callable[[str], None],
    rls_enabled: Callable[[], bool] | None = None,
    role_prefix: str = "rls_differential_probe",
) -> Report:
    """Run every probe unbound first, then bound inside an inner transaction.

    Refuses with ``RuntimeError`` when ``rls_enabled`` returns False so the
    runner can never report a vacuous-clean result while RLS is turned off.
    """

    if rls_enabled is not None and not rls_enabled():
        raise RuntimeError(
            "refusing to run RLS differential probes: RLS is disabled, so every probe "
            "would report tenant_insensitive while proving nothing."
        )

    results: list[ProbeResult] = []
    for index, probe in enumerate(probes):
        if probe.tenant_id is None or probe.rows is None:
            results.append(
                ProbeResult(
                    site=probe.site,
                    bound_rows=None,
                    unbound_rows=None,
                    verdict=VERDICT_UNDECIDABLE,
                    reason=(
                        probe.undecidable_reason
                        or "the probe names no tenant_id or rows callable, so neither arm "
                        "can be measured without guessing"
                    ),
                )
            )
            continue

        role = f"{role_prefix}_{index}"
        grants: list[Grant] = [("SELECT", table) for table in probe.tables]
        with role_context(role, grants):
            unbound_rows = int(probe.rows())
            with atomic_context():
                bind_tenant(probe.tenant_id)
                bound_rows = int(probe.rows())

        verdict, reason = classify(bound_rows=bound_rows, unbound_rows=unbound_rows)
        results.append(
            ProbeResult(
                site=probe.site,
                bound_rows=bound_rows,
                unbound_rows=unbound_rows,
                verdict=verdict,
                reason=reason,
            )
        )
    return Report(results)


def run_postgres_probes(
    probes: Sequence[Probe],
    *,
    connection: Any,
    atomic_context: Callable[[], contextlib.AbstractContextManager[Any]],
    bind_tenant: Callable[[str], None],
    rls_enabled: Callable[[], bool] | None = None,
    schema: str = "public",
) -> Report:
    """Run differential probes against a live PostgreSQL connection under ``non_owner_role``."""

    def _role_ctx(role: str, grants: Sequence[Grant]) -> contextlib.AbstractContextManager[Any]:
        return non_owner_role(
            role=role,
            grants=grants,
            connection=connection,
            schema=schema,
        )

    return run_probes(
        probes,
        role_context=_role_ctx,
        atomic_context=atomic_context,
        bind_tenant=bind_tenant,
        rls_enabled=rls_enabled,
    )
