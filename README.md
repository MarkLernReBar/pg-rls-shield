# pg-rls-shield

**Stop silent zero-row bugs, bypassed Django database routers, and unsafe DDL credentials before you drop `BYPASSRLS` in multi-tenant PostgreSQL.**

`pg-rls-shield` pairs six pure-AST Django migration and multi-DB routing gates, a tri-state tenant DB connection manager seam with savepoint-safe statement timeouts, a PostgreSQL DDL `EVENT TRIGGER` auto-RLS template and verifier, an AST Celery task-bind census, an over-reporting SQL read-tripwire with a PostgreSQL `scan.l` DDL classifier, a fail-closed DDL provenance guard, and a `NOBYPASSRLS` differential test runner using only the Python 3.11+ standard library and an optional `[django]` extra.

[![CI](https://github.com/MarkLernReBar/pg-rls-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/MarkLernReBar/pg-rls-shield/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests: 133 passed](https://img.shields.io/badge/tests-133%20passed-brightgreen)
![Dependencies: stdlib only](https://img.shields.io/badge/deps-stdlib%20only-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

## Why standard approaches break

| Failure mode | What naive setups do | What pg-rls-shield guarantees mechanically |
| --- | --- | --- |
| Silent zero-row reads after dropping `BYPASSRLS` | Flip the application role to `NOBYPASSRLS` and watch error logs. Unbound `SELECT` statements return zero rows with no exception. | `ReadTripwire` intercepts every statement touching declared RLS tables in `log` and fail-closed `refuse` modes, detects cross-alias bind divergence, and uses a PostgreSQL `scan.l` lexer to exempt pure schema DDL while still refusing CTAS and DML. |
| Bare `@transaction.atomic` bypassing `DATABASE_ROUTERS` | Rely on Django `DATABASE_ROUTERS` to isolate tenant shards. Both `@transaction.atomic` and `transaction.atomic()` pass `using=None` and silently pin the transaction to `default`. | `gate_atomic_using` scans both call sites and parenthesis-less decorators across `def`, `async def`, and `class` via Python AST, enforcing a per-file count ratchet that only shrinks. |
| Stale `django.db.connection` allowlists hiding routing bugs | Allowlist files with a bare list of paths and skip `tests/` wholesale. Stale entries never expire, and no one remembers what each exemption suppresses. | `gate_bare_connection` rejects any entry missing a written reason, flags vacuous entries as `[SUPPRESSED NOTHING]`, counts every path-exempted file, and scans routed `models.py` files even inside `tests/`. |
| Background tasks binding the DB alias without the RLS GUC | Treat physical database routing as proof of RLS safety, or grep for binder names inside task bodies and miss decorators or internal-only helper calls. | `run_task_bind_census` computes module-qualified call graphs and class hierarchies to a fixpoint, separating `can_bind_alias` from `can_bind_guc`, crediting only enclosing scopes (decorators, `with`, direct-call binders), and flagging segmented task bases. |
| Unsafe migration roles, client-side timeouts, and vacuous RLS tests | Check `SHOW lock_timeout` (which passes on `-c lock_timeout=`) and run RLS tests as `postgres`, where superuser or table-owner status bypasses every policy. | `evaluate_migration_guard` checks `(session_user, current_user)`, allowlisted `pg_db_role_setting` provenance (`user`, `database`, `database user`), timeout bounds, and RLS table ownership. `non_owner_role` and `run_probes` prove row counts move under a `NOBYPASSRLS` non-owner role. |
| Direct model imports, unbounded backfills, and hardcoded default pins | Import live models in `RunPython`, update full tables in one statement, or pin tenant runtime paths to `"default"` or `DEFAULT_DB_ALIAS`. | `gate_runpython_model_import`, diff-scoped `gate_unbounded_backfill`, diff-scoped `gate_literal_default_alias`, and whole-tree AST-anchored `gate_tenant_runtime_default_alias` block unsafe migrations and hardcoded shared-DB pins in CI. |
| Dedicated-to-shared DB fallback, pooler session leaks, and unprotected new tables | Catch a tenant bind error and continue on `"default"`, connect through Supavisor `:5432`, or create new `public` tables with RLS off. | `BoundTenantDatabase` stays refusing across failed binds until `release_tenant_db_binding()`, `TenantAliasRegistry` splits `app` and `migrator` namespaces and refuses `:5432`, `pg_statement_timeout` avoids masking `57014` with `25P02`, and `rls_trigger` renders and verifies a `ddl_command_end` auto-RLS event trigger. |

## Verify in 30 seconds

Run the full unit test suite, linter, type checker, and offline five-check demo with zero PostgreSQL server and zero API keys:

```bash
git clone https://github.com/MarkLernReBar/pg-rls-shield.git
cd pg-rls-shield
python3 -m pip install -e ".[dev]"

# Offline demo catching all 5 multi-tenant PostgreSQL RLS and router failure modes in under 1s
PYTHONPATH=src python3 examples/demo.py

# Full test, lint, and static type gates
PYTHONPATH=src python3 -m pytest -q
ruff check src tests examples
mypy src
```

Captured output from `PYTHONPATH=src python3 examples/demo.py`:

```text
--- Check 1: Multi-DB AST gates (atomic-using & bare-connection) ---
atomic-using: FAIL (app/orders/services.py:3)
  -> 1 `transaction.atomic` entry(ies) without an explicit `using=` alias, baseline allows 0 (sites at lines: 3)
bare-connection: FAIL (app/orders/services.py:1)
  -> vacuous allowlist detected: ['app/orders/migrated.py']
PASS: bare @transaction.atomic, bare connection proxy, and vacuous allowlist caught

--- Check 2: AST Celery task-bind census (alias vs RLS GUC) ---
  billing.alias_only_trap      alias=True  guc=False -> ALIAS_ONLY_MISSING_GUC
  billing.callee_only_trap     alias=False guc=False -> UNBOUND
  billing.fully_bound          alias=True  guc=True  -> BOUND_FULL
  billing.segmented_worker     alias=True  guc=False -> ALIAS_ONLY_MISSING_GUC
PASS: alias-only, callee-only, and segmented tasks separated from GUC-bound tasks

--- Check 3: SQL read-tripwire (log mode, refuse mode, DDL allowlist) ---
log mode:    executed=1 reports=1
  marker:    SECURITY tenant_unbound_read alias=default table=billing_invoice class=fail_closed txn=autocommit site=__main__.demo_read_tripwire:174 framework=- stmt=SELECT ... WHERE "status" = 'open'
refuse mode: blocked BEFORE execute (executed=0)
  error:     tenant-scoped statement refused (policy=refuse): alias=default txn=autocommit table=billing_invoice ...
schema DDL:  allowed safely (executed=1)
CTAS probe:  refused (CREATE TABLE AS reads rows at DDL time)
bound tx:    allowed cleanly (executed=2)
PASS: unbound SELECT caught in log/refuse, DDL exempted, CTAS refused

--- Check 4: Pre-migration DDL provenance guard ---
unsafe migrator: REFUSED with 7 provenance/role violations
governed migrator: PASSED all 5 DDL assertions

--- Check 5: NOBYPASSRLS differential row-count probe ---
site                                               bound  unbound  verdict
billing.tasks.sync_open:42                            42        0  tenant_sensitive_unbound
catalog.views.regions:15                              12       12  tenant_insensitive
jobs.tasks.bootstrap_sweep:88                          -        -  undecidable

sites exercised: 3
counts: tenant_sensitive_unbound=1 tenant_insensitive=1 scoped=0 undecidable=1
undecidable:
  jobs.tasks.bootstrap_sweep:88: task accepts no tenant_id argument

DEMO OK
```

## Architecture

Each check guards one layer of a PostgreSQL RLS and multi-DB cutover so static CI gates, migration preflight, runtime staging soaks, and non-owner differential tests agree on the same invariants.

```mermaid
flowchart LR
    SRC["Application source"] --> AST["multi_db_ast<br/>atomic-using + bare-connection"]
    SRC --> CEN["task_bind_census<br/>alias vs RLS GUC fixpoint"]
    DDL["Migration runner"] --> MG["migration_guard<br/>pg_db_role_setting + ownership"]
    SQL["Runtime SQL wrapper"] --> TW["read_tripwire<br/>log / refuse + PG DDL lexer"]
    TEST["Test suite"] --> DIFF["rls_differential<br/>NOBYPASSRLS non_owner_role"]
    AST --> CI["Fail-closed CI verdict"]
    CEN --> CI
    MG --> SAFE["Safe PostgreSQL cutover"]
    TW --> SAFE
    DIFF --> SAFE
```

## Core mechanics

### 1. Over-reporting SQL read-tripwire (`read_tripwire.py`)

`ReadTripwire` wraps statement execution on any DB-API or Django connection wrapper. In `log` mode it emits one single-line marker per `(alias, table, site, framework)` without blocking execution. In `refuse` mode it emits the marker and raises `UnboundTenantReadError` before the query executes, ignoring log throttles on repeats.

```python
from pg_rls_shield import POLICY_REFUSE, ReadTripwire, TripwireConfig

tripwire = ReadTripwire(
    TripwireConfig(
        rls_tables={"billing_invoice": "fail_closed", "orders_order": "fail_closed"},
        guc_name="app.tenant_id",
        policy=POLICY_REFUSE,
    )
)
# With optional [django] extra installed:
# tripwire.install_django_signal()
```

Key invariants enforced by `ReadTripwire`:

- **Over-reporting bias.** Any misspelled policy value defaults to `log` rather than `allow`. Any lexer ambiguity or unterminated SQL quote fails closed.
- **PostgreSQL `scan.l` DDL allowlist.** `is_schema_ddl()` uses PostgreSQL whitespace (`[ \t\n\r\f\v]`), newline (`[\n\r]`), nested block comments, `E'...'` escape boundaries, and dollar-quoting rules. It exempts pure schema DDL (`ALTER`, `CREATE POLICY`, `CREATE INDEX`, non-AS `CREATE TABLE`, `SET CONSTRAINTS`) while refusing CTAS (`CREATE TABLE ... AS SELECT`), `DO` blocks, `TRUNCATE`, and mixed DDL plus DML strings.
- **Disjoint telemetry markers.** Absence (`SECURITY tenant_unbound_read`), cross-alias bind divergence (`SECURITY tenant_alias_divergence`), adjudicated suppressions (`SECURITY rls_adjudicated_suppression`), and migrator exemptions (`SECURITY rls_migrator_exemption`) share no discriminating word so log filters never conflate populations.
- **Refuse-only escapes.** Parameterized self-binding CTEs (`set_config('app.tenant_id', %s, true)`), single-use prebind bootstrap sentinel reads, and pytest-only `harness_flush_window()` `TRUNCATE` blocks are narrowly exempted without creating table-wide blind spots.

### 2. Multi-DB AST static gates (`multi_db_ast.py`)

`gate_atomic_using` catches both `transaction.atomic()` calls and parenthesis-less `@transaction.atomic` decorators (plus `from django.db.transaction import atomic` aliases) missing an explicit `using=` keyword argument. A JSON baseline ratchet blocks new unaliased sites while letting existing counts shrink without failing on line drift.

`gate_bare_connection` detects `from django.db import connection` and `django.db.connection` attribute accesses. Every allowlist entry must carry a non-empty written reason. Entries whose files no longer import `connection` are reported as vacuous (`[SUPPRESSED NOTHING]`) and can fail CI via `fail_on_vacuous=True`. Routed `models.py` files nested inside `tests/` are scanned instead of silently dropped.

```python
from pathlib import Path
from pg_rls_shield import MultiDbConfig, gate_atomic_using, gate_bare_connection

cfg = MultiDbConfig(search_paths=("app",), pinned_app_labels=frozenset({"accounts"}))
atomic_result = gate_atomic_using(Path("."), baseline_path=Path("atomic_baseline.json"), config=cfg)
conn_result = gate_bare_connection(
    Path("."),
    allowlist={"app/health.py": "read-only connectivity probe on shared primary"},
    fail_on_vacuous=True,
    config=cfg,
)
```

### 3. AST Celery task-bind census (`task_bind_census.py`)

`run_task_bind_census` parses your Python tree with `ast` (zero imports, zero Django setup) and classifies every Celery task on two separate verdicts:

- **`can_bind_alias`.** The task reaches a physical tenant database alias bind.
- **`can_bind_guc`.** The task binds the transaction-local RLS GUC across its own statements.

Call edges are keyed by `(module, name)` and resolved only through local definitions, explicit `from` imports, and imported module receivers, so `Model.objects.create()` never collides with an unrelated `create()` helper. Reachability closes to a fixpoint across decorators and class inheritance hierarchies, while task credit requires an enclosing scope (decorator, `with` block, direct-call side-effect binder, or raw `set_config` literal in the task body). A plain call to a helper that binds internally credits nothing because the caller's earlier queries ran unbound. A content-hashed `blake2b` LRU cache invalidates automatically when any scanned file changes.

### 4. Fail-closed pre-migration DDL provenance guard (`migration_guard.py`)

`evaluate_migration_guard` and `check_migration_connection` enforce five rules before DDL runs on PostgreSQL:

1. **Governed alias and credential separation.** The alias is declared, `MIGRATION_MIGRATOR_ROLE` is configured, and `session_user` is never `MIGRATION_APP_ROLE`.
2. **Role and database `lock_timeout` provenance.** Reads `pg_db_role_setting` keyed on `session_user` OID (with `pg_settings.source` fallback) against the strict allowlist `{"user", "database", "database user"}` and rejects zero or out-of-range durations.
3. **Role and database `statement_timeout` provenance.** Applies the same provenance allowlist and `[min, max]` millisecond bounds.
4. **Identity pair enforcement.** Verifies `session_user` (never `current_user` alone) against `migrator_role`, and checks `(session_user, current_user)` when `MIGRATION_EXPECTED_CURRENT_USER` is set for `SET ROLE` ownership.
5. **Declared RLS table ownership.** Verifies `current_user` owns every existing table in `declared_tables` (refusing an empty table map rather than passing vacuously).

### 5. `NOBYPASSRLS` non-owner differential harness (`rls_differential.py`)

`non_owner_role` creates a temporary `NOLOGIN NOSUPERUSER NOBYPASSRLS` role, grants the exact `(privileges, table)` pairs requested, runs `SET ROLE`, verifies `(current_user, rolsuper, rolbypassrls) == (role, False, False)` in `pg_roles`, and unconditionally runs `RESET ROLE` and `DROP ROLE` in `finally`.

`run_probes` executes each read probe unbound first (in autocommit) and bound second (inside an inner transaction) and classifies the counts with `classify()`:

- `unbound_rows == 0` and `bound_rows > 0` yields `tenant_sensitive_unbound` (silent zero-row defect).
- `bound_rows == 0` yields `undecidable` so an empty fixture never fabricates a defect or launders a pass.
- Every report prints `sites exercised: N` alongside counts so a zero finding count is always read against its denominator.

### 6. Tri-state connection manager seam and savepoint-safe timeouts (`connection_manager.py`)

`BoundTenantDatabase(tier, alias)` stores a tri-state token in one `ContextVar` separating unbound contexts, shared-tier tenants, resolved dedicated tenants, and unresolved dedicated tenants. If a dedicated bind raises before entering the `with` block, the ContextVar stays refusing inside the caller's recovery handler until `release_tenant_db_binding()` clears it. `TenantAliasRegistry` separates `app` (`tenant_<hash>`) and `migrator` (`tenant_migrator_<hash>`) alias namespaces, rejects cross-class credential smuggling, and refuses Supavisor `:5432` session-mode ports in favor of `:6543`. `pg_statement_timeout` sets `statement_timeout` inside a savepoint and restores it only on normal exit after `yield`, preventing `25P02` errors from masking PostgreSQL `57014` cancellations.

### 7. PostgreSQL DDL auto-RLS event trigger (`rls_trigger.py`)

`render_ensure_rls_trigger_sql()` renders an idempotent `SECURITY DEFINER` function (`SET search_path TO 'pg_catalog'`) and guarded `CREATE EVENT TRIGGER ensure_rls ON ddl_command_end` covering `CREATE TABLE`, `CREATE TABLE AS`, and `SELECT INTO`. Every new table in `public` starts with RLS enabled and zero policies (deny-all for non-bypassing roles) until classified. `verify_ensure_rls_trigger()` checks catalog facts for function security settings, enabled state, tag completeness, cross-environment `body_md5` parity, and policy-less or RLS-off tables.

## CLI reference

Install the package to expose the `pg-rls-shield` entry point (or run `python3 -m pg_rls_shield.cli`):

```bash
# Multi-DB AST gates
pg-rls-shield atomic-using . --search-path app --write-baseline atomic_baseline.json
pg-rls-shield atomic-using . --search-path app --baseline atomic_baseline.json --json
pg-rls-shield bare-connection . --search-path app --allowlist allowlist.json --fail-on-vacuous

# Celery task-bind census
pg-rls-shield task-census ./app --fail-on-unbound --json

# SQL tripwire and PostgreSQL DDL classifier
pg-rls-shield check-sql --tables billing_invoice --policy refuse \
  --sql 'SELECT * FROM "billing_invoice" WHERE status = '\''open'\'''

# Offline migration connection facts evaluation
pg-rls-shield check-migration --facts facts.json \
  --migrator-role app_migrator --app-role app_runtime --expected-current-user app_owner
```

## Explicit non-goals

- **Does not prove query semantics when bound.** The tripwire proves a bind was recorded for the active transaction, and the differential probe proves row counts move with the bind. Neither replaces authorization unit tests.
- **Does not require Django or PostgreSQL at import time.** All core AST gates, SQL classifiers, connection-manager contracts, trigger verifiers, policy evaluators, and differential classifiers run on Python 3.11+ stdlib. Install `pg-rls-shield[django]` only when wiring Django signals.

## Layout

```text
src/pg_rls_shield/
  read_tripwire.py       # SQL read-tripwire (log/refuse), PG scan.l DDL lexer, Django signal hook
  task_bind_census.py    # Pure-AST Celery task-bind census (alias vs RLS GUC, content-hashed LRU)
  multi_db_ast.py        # 6 pure-AST migration and multi-DB routing gates with AST-anchored sites
  connection_manager.py  # Tri-state ContextVar, app vs migrator registry, :6543 guard, savepoint timeout
  rls_trigger.py         # PostgreSQL ddl_command_end auto-RLS EVENT TRIGGER SQL renderer and verifier
  migration_guard.py     # Fail-closed DDL provenance guard (pg_db_role_setting + table ownership)
  rls_differential.py    # NOBYPASSRLS non_owner_role manager and differential probe classifier
  cli.py                 # Unified CLI for offline checks
examples/demo.py         # Offline 6-check demonstration running in under 1s
tests/                   # 133 offline unit tests covering all modules and the CLI
```

<!-- PORTFOLIO_STACK_START -->
## Part of the Proof-Carrying Agents stack

This repository belongs to **Layer 5. Agentic software governance, release gates, and CI security** in Mark Lerner's open-source [Proof-Carrying Agents portfolio](https://github.com/MarkLernReBar). Every repository replaces prompt guesswork with a mechanical check you can verify offline.

| Repository | Mechanical guarantee |
| --- | --- |
| [phactory](https://github.com/MarkLernReBar/phactory) | Git-native agent ownership compiler, SHA-256 review packets, exact-head merge-queue finalizer, and behavioral-claims conflict guard |
| [jsx-ui-contract-guard](https://github.com/MarkLernReBar/jsx-ui-contract-guard) | Zero-browser TypeScript AST CI gate banning inert React buttons, raw visual tokens, and design-system drift with downward-only ratchets |
| [deliverable-release-gate](https://github.com/MarkLernReBar/deliverable-release-gate) | Fail-closed release harness proving HTML-to-workbook metric parity, citation completeness, SHA-256 sealing, and formula-safe XLSX export |
| [arch-check](https://github.com/MarkLernReBar/arch-check) | Executable AST tier boundaries, singular-authority owner gates, claim-verified YAML docs, and silent-exception baselines |
| [proof-closure-pin](https://github.com/MarkLernReBar/proof-closure-pin) | Stdlib AST import-closure test caching and adversarial PR eval-tamper pinning |
| **pg-rls-shield** (this repo) | PostgreSQL RLS SQL tripwire, 6 AST multi-DB/migration gates, tri-state Supavisor manager, and DDL auto-RLS event triggers |
| [devflow-agent-factory](https://github.com/MarkLernReBar/devflow-agent-factory) | Multi-IDE agent pack projector (Cursor, Claude, Codex, OpenCode) and YAML model router |

Explore all 6 layers and the complete 50-repository architecture map on the [MarkLernReBar profile](https://github.com/MarkLernReBar).
<!-- PORTFOLIO_STACK_END -->

## License

MIT. See [LICENSE](LICENSE).
