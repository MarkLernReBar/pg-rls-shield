"""PostgreSQL DDL EVENT TRIGGER template and verifier for automatic RLS enablement.

Without a creation-time event trigger, any newly created table starts with
``ROW LEVEL SECURITY`` disabled and is readable across tenants by the
application role until a manual migration adds a policy. Installing an
``ON ddl_command_end`` event trigger on ``CREATE TABLE``, ``CREATE TABLE AS``,
and ``SELECT INTO`` flips that default to fail-closed: every new table in the
enforced schema(s) is born with RLS enabled and zero policies (deny-all for
non-bypassing roles) until an explicit policy or exemption is added.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

REQUIRED_DDL_TAGS: frozenset[str] = frozenset(
    {"CREATE TABLE", "CREATE TABLE AS", "SELECT INTO"}
)
DEFAULT_ENFORCED_SCHEMAS: tuple[str, ...] = ("public",)
DEFAULT_TRIGGER_NAME = "ensure_rls"
DEFAULT_FUNCTION_NAME = "rls_auto_enable"
DEFAULT_FUNCTION_SCHEMA = "public"

_PG_IDENT_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


def _validate_pg_ident(value: str, *, label: str) -> str:
    if not isinstance(value, str) or not _PG_IDENT_RE.fullmatch(value):
        raise ValueError(
            f"{label} must be a lowercase PostgreSQL identifier matching [a-z_][a-z0-9_]*"
        )
    return value


def render_ensure_rls_trigger_sql(
    *,
    schemas: Sequence[str] = DEFAULT_ENFORCED_SCHEMAS,
    function_schema: str = DEFAULT_FUNCTION_SCHEMA,
    function_name: str = DEFAULT_FUNCTION_NAME,
    trigger_name: str = DEFAULT_TRIGGER_NAME,
) -> str:
    """Render idempotent SQL installing the ``ddl_command_end`` RLS auto-enable trigger.

    Uses ``CREATE OR REPLACE FUNCTION`` with ``SECURITY DEFINER`` and
    ``SET search_path TO 'pg_catalog'``, and guards ``CREATE EVENT TRIGGER``
    with ``IF NOT EXISTS`` instead of ``DROP``/``CREATE`` so concurrent table
    creation never slips through an unprotected window.
    """

    if not schemas:
        raise ValueError("schemas must contain at least one schema name")
    cleaned_schemas = tuple(_validate_pg_ident(s, label="schema") for s in schemas)
    fn_schema = _validate_pg_ident(function_schema, label="function_schema")
    fn_name = _validate_pg_ident(function_name, label="function_name")
    trig_name = _validate_pg_ident(trigger_name, label="trigger_name")
    schema_list = ", ".join(f"'{s}'" for s in cleaned_schemas)

    return f"""-- Idempotent PostgreSQL EVENT TRIGGER auto-enabling RLS on newly created tables.
BEGIN;

CREATE OR REPLACE FUNCTION {fn_schema}.{fn_name}()
 RETURNS event_trigger
 LANGUAGE plpgsql
 SECURITY DEFINER
 SET search_path TO 'pg_catalog'
AS $function$
DECLARE
  cmd record;
BEGIN
  FOR cmd IN
    SELECT *
    FROM pg_event_trigger_ddl_commands()
    WHERE command_tag IN ('CREATE TABLE', 'CREATE TABLE AS', 'SELECT INTO')
      AND object_type IN ('table', 'partitioned table')
  LOOP
    IF cmd.schema_name IS NOT NULL
       AND cmd.schema_name IN ({schema_list})
       AND cmd.schema_name NOT IN ('pg_catalog', 'information_schema')
       AND cmd.schema_name NOT LIKE 'pg_toast%'
       AND cmd.schema_name NOT LIKE 'pg_temp%' THEN
      BEGIN
        EXECUTE format('ALTER TABLE IF EXISTS %s ENABLE ROW LEVEL SECURITY', cmd.object_identity);
        RAISE LOG '{fn_name}: enabled RLS on %', cmd.object_identity;
      EXCEPTION
        WHEN OTHERS THEN
          RAISE LOG '{fn_name}: failed to enable RLS on %', cmd.object_identity;
      END;
    ELSE
      RAISE LOG '{fn_name}: skipped % (schema % not enforced)',
        cmd.object_identity, cmd.schema_name;
    END IF;
  END LOOP;
END;
$function$;

DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_event_trigger WHERE evtname = '{trig_name}') THEN
    CREATE EVENT TRIGGER {trig_name}
      ON ddl_command_end
      WHEN TAG IN ('CREATE TABLE', 'CREATE TABLE AS', 'SELECT INTO')
      EXECUTE FUNCTION {fn_schema}.{fn_name}();
  END IF;
END
$$;

COMMIT;
"""


@dataclass(frozen=True, slots=True)
class RlsTriggerFacts:
    """Observed database catalog posture for the ``ensure_rls`` event trigger."""

    function_present: bool
    function_security_definer: bool
    function_search_path: str | None
    function_body_md5: str | None
    trigger_present: bool
    trigger_event: str | None
    trigger_enabled: str | None
    trigger_tags: tuple[str, ...] = ()
    tables_total: int = 0
    tables_rls_on: int = 0
    rls_off_tables: tuple[str, ...] = ()
    policy_less_tables: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RlsTriggerFacts:
        return cls(
            function_present=bool(payload.get("function_present", False)),
            function_security_definer=bool(payload.get("function_security_definer", False)),
            function_search_path=(
                str(payload["function_search_path"])
                if payload.get("function_search_path") is not None
                else None
            ),
            function_body_md5=(
                str(payload["function_body_md5"])
                if payload.get("function_body_md5") is not None
                else None
            ),
            trigger_present=bool(payload.get("trigger_present", False)),
            trigger_event=(
                str(payload["trigger_event"])
                if payload.get("trigger_event") is not None
                else None
            ),
            trigger_enabled=(
                str(payload["trigger_enabled"])
                if payload.get("trigger_enabled") is not None
                else None
            ),
            trigger_tags=tuple(str(t) for t in (payload.get("trigger_tags") or ())),
            tables_total=int(payload.get("tables_total", 0)),
            tables_rls_on=int(payload.get("tables_rls_on", 0)),
            rls_off_tables=tuple(str(t) for t in (payload.get("rls_off_tables") or ())),
            policy_less_tables=tuple(
                str(t) for t in (payload.get("policy_less_tables") or ())
            ),
        )


@dataclass(frozen=True, slots=True)
class RlsTriggerVerification:
    """Structured verdict from :func:`verify_ensure_rls_trigger`."""

    ok: bool
    violations: tuple[str, ...] = ()
    unexempt_policy_less_tables: tuple[str, ...] = ()
    unexempt_rls_off_tables: tuple[str, ...] = ()
    body_md5: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


def compute_sql_md5(sql: str) -> str:
    """Compute a stable MD5 digest over normalized SQL text for cross-cell drift checks."""

    return hashlib.md5(sql.strip().encode("utf-8"), usedforsecurity=False).hexdigest()


def verify_ensure_rls_trigger(
    facts: RlsTriggerFacts,
    *,
    expected_body_md5: str | None = None,
    exempt_rls_off_tables: Iterable[str] = (),
    exempt_policy_less_tables: Iterable[str] = (),
    fail_on_policy_less: bool = False,
    fail_on_rls_off: bool = False,
) -> RlsTriggerVerification:
    """Verify PostgreSQL event-trigger installation, safety settings, and drift posture."""

    violations: list[str] = []
    notes: list[str] = []

    if not facts.function_present:
        violations.append("rls_auto_enable event-trigger function is missing")
    else:
        if not facts.function_security_definer:
            violations.append("rls_auto_enable function is not SECURITY DEFINER")
        if (facts.function_search_path or "").strip("'\" ") != "pg_catalog":
            violations.append(
                f"rls_auto_enable search_path is {facts.function_search_path!r}; "
                "must be pinned to 'pg_catalog' for SECURITY DEFINER safety"
            )
        if expected_body_md5 and facts.function_body_md5 != expected_body_md5:
            violations.append(
                f"rls_auto_enable body_md5 drift: observed {facts.function_body_md5!r}, "
                f"expected {expected_body_md5!r}"
            )

    if not facts.trigger_present:
        violations.append("ensure_rls event trigger is not installed")
    else:
        if facts.trigger_event != "ddl_command_end":
            violations.append(
                f"ensure_rls event is {facts.trigger_event!r}; expected 'ddl_command_end'"
            )
        if facts.trigger_enabled not in ("O", "A"):
            violations.append(
                f"ensure_rls trigger is not enabled (evtenabled={facts.trigger_enabled!r}; "
                "expected 'O' or 'A')"
            )
        observed_tags = {tag.upper() for tag in facts.trigger_tags}
        missing_tags = sorted(REQUIRED_DDL_TAGS - observed_tags)
        if missing_tags:
            violations.append(
                f"ensure_rls trigger is missing DDL tags: {', '.join(missing_tags)}"
            )

    rls_off_exempt = set(exempt_rls_off_tables)
    policy_less_exempt = set(exempt_policy_less_tables)
    unexempt_rls_off = tuple(sorted(t for t in facts.rls_off_tables if t not in rls_off_exempt))
    unexempt_policy_less = tuple(
        sorted(t for t in facts.policy_less_tables if t not in policy_less_exempt)
    )

    if unexempt_rls_off:
        msg = (
            f"{len(unexempt_rls_off)} table(s) have RLS disabled without exemption: "
            + ", ".join(unexempt_rls_off)
        )
        if fail_on_rls_off:
            violations.append(msg)
        else:
            notes.append(msg)

    if unexempt_policy_less:
        msg = (
            f"{len(unexempt_policy_less)} RLS-enabled table(s) have no policy (deny-all under "
            "non-bypassing app roles): " + ", ".join(unexempt_policy_less)
        )
        if fail_on_policy_less:
            violations.append(msg)
        else:
            notes.append(msg)

    return RlsTriggerVerification(
        ok=not violations,
        violations=tuple(violations),
        unexempt_policy_less_tables=unexempt_policy_less,
        unexempt_rls_off_tables=unexempt_rls_off,
        body_md5=facts.function_body_md5,
        notes=tuple(notes),
    )


def read_rls_trigger_facts(
    connection: Any,
    *,
    schema: str = DEFAULT_FUNCTION_SCHEMA,
    function_name: str = DEFAULT_FUNCTION_NAME,
    trigger_name: str = DEFAULT_TRIGGER_NAME,
) -> RlsTriggerFacts:
    """Read catalog state for the RLS auto-enable function, event trigger, and tables."""

    cleaned_schema = _validate_pg_ident(schema, label="schema")
    cleaned_fn = _validate_pg_ident(function_name, label="function_name")
    cleaned_trigger = _validate_pg_ident(trigger_name, label="trigger_name")

    with connection.cursor() as cur:
        cur.execute(
            """
            SELECT p.prosecdef, p.proconfig, md5(pg_get_functiondef(p.oid))
            FROM pg_proc p
            JOIN pg_namespace n ON n.oid = p.pronamespace
            WHERE n.nspname = %s AND p.proname = %s
            """,
            [cleaned_schema, cleaned_fn],
        )
        fn_row = cur.fetchone()

        cur.execute(
            """
            SELECT e.evtevent, e.evtenabled, e.evttags
            FROM pg_event_trigger e
            WHERE e.evtname = %s
            """,
            [cleaned_trigger],
        )
        trig_row = cur.fetchone()

        cur.execute(
            """
            SELECT c.relname, c.relrowsecurity,
                   EXISTS (
                       SELECT 1 FROM pg_policies p
                       WHERE p.schemaname = n.nspname AND p.tablename = c.relname
                   ) AS has_policy
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = %s AND c.relkind IN ('r', 'p')
            ORDER BY c.relname
            """,
            [cleaned_schema],
        )
        table_rows = cur.fetchall()

    search_path: str | None = None
    if fn_row is not None:
        prosecdef, proconfig, body_md5 = fn_row
        for item in proconfig or []:
            key, _, val = str(item).partition("=")
            if key.strip().lower() == "search_path":
                search_path = val.strip()
        fn_present = True
        fn_secdef = bool(prosecdef)
        fn_md5 = str(body_md5) if body_md5 is not None else None
    else:
        fn_present = False
        fn_secdef = False
        fn_md5 = None

    if trig_row is not None:
        evtevent, evtenabled, evttags = trig_row
        trig_present = True
        trig_event = str(evtevent) if evtevent is not None else None
        trig_enabled = str(evtenabled) if evtenabled is not None else None
        trig_tags = tuple(str(t) for t in (evttags or ()))
    else:
        trig_present = False
        trig_event = None
        trig_enabled = None
        trig_tags = ()

    rls_off: list[str] = []
    policy_less: list[str] = []
    rls_on_count = 0
    for relname, relrowsecurity, has_policy in table_rows:
        name = str(relname)
        if relrowsecurity:
            rls_on_count += 1
            if not has_policy:
                policy_less.append(name)
        else:
            rls_off.append(name)

    return RlsTriggerFacts(
        function_present=fn_present,
        function_security_definer=fn_secdef,
        function_search_path=search_path,
        function_body_md5=fn_md5,
        trigger_present=trig_present,
        trigger_event=trig_event,
        trigger_enabled=trig_enabled,
        trigger_tags=trig_tags,
        tables_total=len(table_rows),
        tables_rls_on=rls_on_count,
        rls_off_tables=tuple(rls_off),
        policy_less_tables=tuple(policy_less),
    )
