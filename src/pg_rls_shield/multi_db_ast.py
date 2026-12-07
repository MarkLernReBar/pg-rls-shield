"""Pure-AST static safety gates for multi-database Django applications.

Six gates catch migration and routing bugs that Django's ``DATABASE_ROUTERS``
cannot intercept:

``atomic-using``
    Detects ``transaction.atomic(...)`` calls and parenthesis-less
    ``@transaction.atomic`` decorators without an explicit ``using=`` alias.
``bare-connection``
    Detects ``from django.db import connection`` and ``django.db.connection``
    attribute access with mandatory allowlist reasons and vacuity reporting.
``runpython-model-import``
    Rejects ``RunPython`` migrations that import concrete application or
    ``django.contrib`` models at module scope instead of ``apps.get_model()``.
``unbounded-backfill``
    Diff-scoped to added migrations: detects unbounded queryset iteration,
    comprehensions, and single-statement bulk writes lacking slice/batch bounds.
``literal-default-alias``
    Diff-scoped to authored lines: rejects bare ``"default"`` literals in the
    five database-alias positions where ``DEFAULT_DB_ALIAS`` belongs.
``tenant-runtime-default-alias``
    Whole-tree semantic boundary for tenant-owned runtime code: rejects direct
    pins to either ``"default"`` or ``DEFAULT_DB_ALIAS`` with AST-anchored site
    identities for reviewed shared/control-plane exceptions and debt ratchets.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict


class AtomicUsingEntry(TypedDict):
    count: int
    lines: list[int]

DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".venv", "venv", "node_modules", ".git", "build", "dist"}
)
_DECORATED_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


class MultiDbSafetyError(RuntimeError):
    """Raised when a static gate cannot produce a verdict (e.g. missing baseline)."""


@dataclass(frozen=True)
class Finding:
    gate: str
    path: str
    line: int
    message: str
    remediation: str

    def render(self) -> str:
        return (
            f"{self.path}:{self.line}: [{self.gate}] {self.message}\n"
            f"    fix: {self.remediation}"
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "gate": self.gate,
            "path": self.path,
            "line": self.line,
            "message": self.message,
            "remediation": self.remediation,
        }


@dataclass
class GateResult:
    gate: str
    findings: list[Finding] = field(default_factory=list)
    scanned_files: int = 0
    note: str = ""
    vacuous_allowlist_entries: tuple[str, ...] = ()
    exempted_by_path: int = 0

    @property
    def ok(self) -> bool:
        return not self.findings

    def as_dict(self) -> dict[str, object]:
        return {
            "gate": self.gate,
            "ok": self.ok,
            "scanned_files": self.scanned_files,
            "note": self.note,
            "vacuous_allowlist_entries": list(self.vacuous_allowlist_entries),
            "exempted_by_path": self.exempted_by_path,
            "findings": [finding.as_dict() for finding in self.findings],
        }


@dataclass(frozen=True)
class MultiDbConfig:
    """Scope configuration for multi-DB static AST gates."""

    search_paths: tuple[str, ...] = (".",)
    excluded_dir_names: frozenset[str] = DEFAULT_EXCLUDED_DIRS
    #: App labels pinned to the shared ``default`` database. Any ``models.py``
    #: under a non-pinned app label routes across databases and is scanned even
    #: if nested under a ``tests/`` directory.
    pinned_app_labels: frozenset[str] = frozenset()
    #: Optional top-level search path prefixes that register a database router.
    #: Empty means every search path is treated as routed.
    routed_search_paths: tuple[str, ...] = ()


def relative_path(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def is_migration_path(rel: str) -> bool:
    return "/migrations/" in f"/{rel}"


def is_test_path(rel: str) -> bool:
    parts = rel.split("/")
    name = parts[-1]
    if "tests" in parts[:-1] or "testing" in parts[:-1]:
        return True
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def _is_models_module(rel: str) -> bool:
    parts = rel.split("/")
    return parts[-1] == "models.py" or "models" in parts[:-1]


def _app_label_for(rel: str, search_paths: tuple[str, ...]) -> str:
    parts = rel.split("/")
    if len(parts) >= 2 and parts[0] in search_paths and parts[0] != ".":
        return parts[1]
    return parts[0]


def is_routed_model_path(rel: str, config: MultiDbConfig) -> bool:
    """True when ``rel`` declares models for a non-pinned (routed) app label."""

    if is_migration_path(rel) or not _is_models_module(rel):
        return False
    if config.routed_search_paths:
        top = rel.split("/", 1)[0]
        if top not in config.routed_search_paths:
            return False
    return _app_label_for(rel, config.search_paths) not in config.pinned_app_labels


def iter_python_sources(root: Path, config: MultiDbConfig | None = None) -> Iterator[Path]:
    cfg = config or MultiDbConfig()
    seen: set[Path] = set()
    for name in cfg.search_paths:
        base = root if name in ("", ".") else root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel_parts = path.resolve().relative_to(root.resolve()).parts
            if cfg.excluded_dir_names.intersection(rel_parts):
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            yield path


def parse_source(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None


# ---------------------------------------------------------------------------
# Gate 1: atomic-using
# ---------------------------------------------------------------------------


def _django_atomic_bindings(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Return ``(transaction_aliases, direct_atomic_aliases)`` imported from Django."""

    tx_names: set[str] = {"transaction"}
    direct_atomic: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "django.db":
                for alias in node.names:
                    if alias.name == "transaction":
                        tx_names.add(alias.asname or alias.name)
            elif node.module == "django.db.transaction":
                for alias in node.names:
                    if alias.name == "atomic":
                        direct_atomic.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "django.db.transaction":
                    tx_names.add(alias.asname or alias.name)
    return tx_names, direct_atomic


def _is_atomic_target(
    node: ast.AST,
    tx_names: set[str],
    direct_atomic: set[str],
) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == "atomic":
        if isinstance(node.value, ast.Name) and node.value.id in tx_names:
            return True
    if isinstance(node, ast.Name) and node.id in direct_atomic:
        return True
    return False


def _atomic_using_lines(tree: ast.Module | None) -> list[int]:
    if tree is None:
        return []
    tx_names, direct_atomic = _django_atomic_bindings(tree)
    lines: list[int] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_atomic_target(node.func, tx_names, direct_atomic):
            if not any(keyword.arg == "using" for keyword in node.keywords):
                lines.append(node.lineno)
        elif isinstance(node, _DECORATED_NODES):
            for decorator in node.decorator_list:
                if _is_atomic_target(decorator, tx_names, direct_atomic):
                    lines.append(decorator.lineno)
    return sorted(lines)


def scan_atomic_using(
    root: Path,
    *,
    config: MultiDbConfig | None = None,
) -> dict[str, AtomicUsingEntry]:
    """Return ``{relative_path: {"count": int, "lines": [int, ...]}}`` for unaliased atomics."""

    observed: dict[str, AtomicUsingEntry] = {}
    for path in iter_python_sources(root, config):
        rel = relative_path(path, root)
        lines = _atomic_using_lines(parse_source(path))
        if lines:
            observed[rel] = {"count": len(lines), "lines": lines}
    return observed


def render_atomic_using_baseline(observed: Mapping[str, AtomicUsingEntry]) -> str:
    payload = {
        "schema_version": 1,
        "purpose": (
            "Per-file count ratchet for transaction.atomic entries without an explicit "
            "using= alias (both call sites and bare @transaction.atomic decorators). "
            "Line numbers are informational; only counts are enforced."
        ),
        "files": {
            rel: {"count": entry["count"], "lines": list(entry["lines"])}
            for rel, entry in sorted(observed.items())
        },
    }
    return json.dumps(payload, indent=2) + "\n"


def write_atomic_using_baseline(
    root: Path,
    baseline_path: Path,
    *,
    config: MultiDbConfig | None = None,
) -> dict[str, AtomicUsingEntry]:
    observed = scan_atomic_using(root, config=config)
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(render_atomic_using_baseline(observed), encoding="utf-8")
    return observed


def load_atomic_using_baseline(path: Path) -> dict[str, AtomicUsingEntry]:
    if not path.exists():
        raise MultiDbSafetyError(
            f"missing atomic-using baseline at {path}; generate one with "
            "`pg-rls-shield atomic-using <root> --write-baseline <path>`"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MultiDbSafetyError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise MultiDbSafetyError(f"{path} did not parse to a mapping")
    files = payload.get("files")
    if files is None:
        return {}
    if not isinstance(files, dict):
        raise MultiDbSafetyError(f"{path}: `files` must be a mapping")
    normalized: dict[str, AtomicUsingEntry] = {}
    for rel, entry in files.items():
        if not isinstance(entry, dict):
            raise MultiDbSafetyError(f"{path}: entry for {rel!r} must be a mapping")
        normalized[str(rel)] = {
            "count": int(entry.get("count", 0)),
            "lines": [int(n) for n in (entry.get("lines") or [])],
        }
    return normalized


def gate_atomic_using(
    root: Path,
    *,
    baseline_path: Path | None = None,
    baseline: Mapping[str, Mapping[str, object]] | None = None,
    config: MultiDbConfig | None = None,
) -> GateResult:
    """Enforce that unaliased ``transaction.atomic`` counts do not exceed the baseline.

    When neither ``baseline_path`` nor ``baseline`` is provided, enforces zero
    unaliased sites across all scanned files.
    """

    observed = scan_atomic_using(root, config=config)
    loaded_baseline: dict[str, int] = {}
    if baseline_path is not None:
        for rel, entry in load_atomic_using_baseline(baseline_path).items():
            loaded_baseline[rel] = entry["count"]
    elif baseline is not None:
        for rel, raw_entry in baseline.items():
            raw_count = raw_entry.get("count", 0)
            loaded_baseline[str(rel)] = int(raw_count) if isinstance(raw_count, (int, str)) else 0

    result = GateResult(gate="atomic-using", scanned_files=len(observed))
    for rel, entry in sorted(observed.items()):
        allowed = loaded_baseline.get(rel, 0)
        count = entry["count"]
        if count <= allowed:
            continue
        site_lines = entry["lines"]
        lines_rendered = ", ".join(str(line) for line in site_lines)
        result.findings.append(
            Finding(
                gate="atomic-using",
                path=rel,
                line=site_lines[0],
                message=(
                    f"{count} `transaction.atomic` entry(ies) without an explicit "
                    f"`using=` alias, baseline allows {allowed} (sites at lines: {lines_rendered})"
                ),
                remediation=(
                    "pass `using=<alias>` explicitly. Both `@transaction.atomic` and "
                    "`transaction.atomic()` bind to `using=None`, bypassing "
                    "`DATABASE_ROUTERS` and opening the transaction on `default`."
                ),
            )
        )

    total = sum(entry["count"] for entry in observed.values())
    baseline_total = sum(loaded_baseline.values())
    result.note = (
        f"{total} unaliased site(s) across {len(observed)} file(s); "
        f"baseline allows {baseline_total} across {len(loaded_baseline)} file(s)"
    )
    return result


# ---------------------------------------------------------------------------
# Gate 2: bare-connection with mandatory reasons and vacuous-allowlist detection
# ---------------------------------------------------------------------------


def _allowlist_with_reasons(allowlist: Mapping[str, str] | Iterable[str]) -> dict[str, str]:
    if isinstance(allowlist, Mapping):
        return {str(rel): str(reason) for rel, reason in allowlist.items()}
    return {str(rel): "" for rel in allowlist}


def _bare_connection_lines(tree: ast.Module | None) -> list[int]:
    if tree is None:
        return []
    lines: set[int] = set()
    django_db_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "django.db" and any(
                alias.name == "connection" for alias in node.names
            ):
                lines.add(node.lineno)
            elif node.module == "django" and any(alias.name == "db" for alias in node.names):
                for alias in node.names:
                    if alias.name == "db":
                        django_db_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "django.db":
                    django_db_aliases.add(alias.asname or "django.db")
    if django_db_aliases:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "connection":
                if isinstance(node.value, ast.Name) and node.value.id in django_db_aliases:
                    lines.add(node.lineno)
                elif (
                    isinstance(node.value, ast.Attribute)
                    and node.value.attr == "db"
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id == "django"
                ):
                    lines.add(node.lineno)
    return sorted(lines)


def gate_bare_connection(
    root: Path,
    *,
    allowlist: Mapping[str, str] | Iterable[str] = (),
    fail_on_vacuous: bool = False,
    config: MultiDbConfig | None = None,
) -> GateResult:
    """Detect bare ``django.db.connection`` imports/accesses and audit the allowlist.

    Rules enforced:
    * Any unallowlisted product file importing or referencing ``django.db.connection``
      is a finding.
    * Any allowlist entry with a blank reason (or passed as a reasonless iterable)
      is a finding.
    * Any allowlist entry whose file holds no bare connection reference is flagged
      as vacuous (``[SUPPRESSED NOTHING]``) in ``result.note`` and
      ``result.vacuous_allowlist_entries``, and becomes a finding when
      ``fail_on_vacuous=True``.
    * Files skipped as tests or migrations are counted explicitly in ``result.note``;
      routed ``models.py`` files inside ``tests/`` are scanned rather than skipped.
    """

    cfg = config or MultiDbConfig()
    allowed = _allowlist_with_reasons(allowlist)
    result = GateResult(gate="bare-connection")
    exempt_by_path = 0
    routed_models = 0
    suppressed: set[str] = set()

    for path in iter_python_sources(root, cfg):
        rel = relative_path(path, root)
        if is_test_path(rel) or is_migration_path(rel):
            if is_routed_model_path(rel, cfg):
                routed_models += 1
            else:
                exempt_by_path += 1
                continue
        result.scanned_files += 1
        for lineno in _bare_connection_lines(parse_source(path)):
            if rel in allowed:
                suppressed.add(rel)
                continue
            result.findings.append(
                Finding(
                    gate="bare-connection",
                    path=rel,
                    line=lineno,
                    message="uses the bare `django.db.connection` proxy",
                    remediation=(
                        "use `connections[<alias>]` with an explicit database alias, or "
                        "add the file to the allowlist with a reviewed written reason."
                    ),
                )
            )

    for rel, reason in sorted(allowed.items()):
        if reason.strip():
            continue
        result.findings.append(
            Finding(
                gate="bare-connection",
                path=rel,
                line=0,
                message="is allowlisted with no reason, hiding what the entry suppresses",
                remediation=(
                    "provide a non-empty written reason explaining why the bare proxy is "
                    "safe here, or remove the allowlist entry."
                ),
            )
        )

    vacuous = tuple(sorted(rel for rel in allowed if rel not in suppressed))
    result.vacuous_allowlist_entries = vacuous
    result.exempted_by_path = exempt_by_path

    if fail_on_vacuous:
        for rel in vacuous:
            result.findings.append(
                Finding(
                    gate="bare-connection",
                    path=rel,
                    line=0,
                    message="allowlist entry is vacuous (suppressed nothing on this tree)",
                    remediation="remove the stale allowlist entry.",
                )
            )

    note = [f"allowlist holds {len(allowed)} product site(s), each with its reason:"]
    for rel, reason in sorted(allowed.items()):
        state = "SUPPRESSED NOTHING" if rel in vacuous else "live"
        note.append(f"  [{state}] {rel}: {reason.strip() or '(no reason given)'}")
    note.append(
        f"  {len(vacuous)} of {len(allowed)} entry(ies) suppressed nothing on this tree"
    )
    note.append(
        f"  path exemption dropped {exempt_by_path} file(s) before consulting the allowlist "
        "(test paths and migrations)"
    )
    if routed_models:
        note.append(
            f"  {routed_models} routed model path(s) inside test paths were scanned rather "
            "than dropped"
        )
    result.note = "\n".join(note)
    return result


def run_multi_db_gates(
    root: Path,
    *,
    atomic_baseline_path: Path | None = None,
    atomic_baseline: Mapping[str, Mapping[str, object]] | None = None,
    bare_connection_allowlist: Mapping[str, str] | Iterable[str] = (),
    fail_on_vacuous: bool = False,
    config: MultiDbConfig | None = None,
    include_migration_and_runtime_gates: bool = False,
    base: str | None = None,
    literal_default_allowlist: Mapping[str, str] | None = None,
    tenant_runtime_exceptions: Mapping[str, str] | None = None,
    tenant_runtime_baseline: Mapping[str, str] | None = None,
) -> list[GateResult]:
    """Run multi-DB AST safety gates and return their results."""

    results = [
        gate_atomic_using(
            root,
            baseline_path=atomic_baseline_path,
            baseline=atomic_baseline,
            config=config,
        ),
        gate_bare_connection(
            root,
            allowlist=bare_connection_allowlist,
            fail_on_vacuous=fail_on_vacuous,
            config=config,
        ),
    ]
    if include_migration_and_runtime_gates:
        results.extend(
            [
                gate_runpython_model_import(root, config=config),
                gate_unbounded_backfill(root, base=base, config=config),
                gate_literal_default_alias(
                    root,
                    base=base,
                    allowlist=literal_default_allowlist,
                    config=config,
                ),
                gate_tenant_runtime_default_alias(
                    root,
                    exceptions=tenant_runtime_exceptions,
                    baseline=tenant_runtime_baseline,
                    config=config,
                ),
            ]
        )
    return results


# ---------------------------------------------------------------------------
# Gate 3: runpython-model-import
# ---------------------------------------------------------------------------


def _local_app_packages(root: Path, cfg: MultiDbConfig) -> frozenset[str]:
    packages: set[str] = set()
    for name in cfg.search_paths:
        base = root if name in ("", ".") else root / name
        if not base.is_dir():
            continue
        for child in base.iterdir():
            if not child.is_dir():
                continue
            if child.name.startswith(".") or child.name in cfg.excluded_dir_names:
                continue
            packages.add(child.name)
    return frozenset(packages)


def _references_run_python(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "RunPython":
            return True
        if isinstance(node, ast.Name) and node.id == "RunPython":
            return True
    return False


def _is_application_model_import(
    node: ast.ImportFrom,
    app_packages: frozenset[str],
) -> bool:
    if node.level and node.level > 0:
        return node.module is None or node.module == "models" or node.module.endswith(".models")
    module = node.module or ""
    if not (module == "models" or module.endswith(".models")):
        return False
    head = module.split(".", 1)[0]
    if head in app_packages:
        return True
    return module.startswith("django.contrib.")


def gate_runpython_model_import(
    root: Path,
    *,
    config: MultiDbConfig | None = None,
) -> GateResult:
    """Reject ``RunPython`` migrations that import application models directly."""

    cfg = config or MultiDbConfig()
    app_packages = _local_app_packages(root, cfg)
    result = GateResult(gate="runpython-model-import")

    for path in iter_python_sources(root, cfg):
        rel = relative_path(path, root)
        if not is_migration_path(rel) or path.name == "__init__.py":
            continue
        result.scanned_files += 1
        tree = parse_source(path)
        if tree is None or not _references_run_python(tree):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if not _is_application_model_import(node, app_packages):
                continue
            imported = ", ".join(alias.name for alias in node.names)
            result.findings.append(
                Finding(
                    gate="runpython-model-import",
                    path=rel,
                    line=node.lineno,
                    message=(
                        f"migration references RunPython and imports application "
                        f"model(s) `{imported}` directly"
                    ),
                    remediation=(
                        'resolve models from frozen migration state via '
                        '`apps.get_model("<app>", "<Model>")` inside the RunPython callable.'
                    ),
                )
            )
    return result


# ---------------------------------------------------------------------------
# Git diff helpers + Gate 4: unbounded-backfill (diff-scoped)
# ---------------------------------------------------------------------------

UNBOUNDED_BULK_WRITES: frozenset[str] = frozenset(
    {"update", "delete", "bulk_update", "bulk_create"}
)
UNBOUNDED_QUERYSET_PRODUCERS: frozenset[str] = frozenset(
    {"all", "filter", "exclude", "iterator", "only", "defer", "values", "values_list"}
)
BATCHING_KEYWORDS: frozenset[str] = frozenset({"batch_size", "chunk_size"})

DEFAULT_ALIAS_LITERAL = "default"
ALIAS_ATTRIBUTE_TAILS: frozenset[str] = frozenset({"db", "alias", "_db", "db_alias"})
_HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(?P<start>\d+)(?:,(?P<count>\d+))? @@")


def _git(args: Sequence[str], root: Path) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        raise MultiDbSafetyError(
            "git " + " ".join(args) + " failed: " + (completed.stderr.strip() or "unknown error")
        )
    return completed.stdout


def _path_in_config_roots(rel: str, cfg: MultiDbConfig) -> bool:
    if not rel.endswith(".py"):
        return False
    if "." in cfg.search_paths or "" in cfg.search_paths:
        return True
    head = rel.split("/", 1)[0]
    return head in cfg.search_paths


def added_migration_files(
    base: str,
    root: Path,
    *,
    config: MultiDbConfig | None = None,
) -> list[str]:
    """Return migration files added since ``base`` (plus untracked migrations)."""

    cfg = config or MultiDbConfig()
    output = _git(["diff", "--name-only", "--diff-filter=A", f"{base}...HEAD"], root)
    untracked = _git(["ls-files", "--others", "--exclude-standard"], root)
    candidates = set(output.split()) | set(untracked.split())
    return sorted(
        rel
        for rel in candidates
        if _path_in_config_roots(rel, cfg)
        and is_migration_path(rel)
        and not rel.endswith("/__init__.py")
    )


def _chain_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    current: ast.AST | None = node
    while True:
        if isinstance(current, ast.Call):
            current = current.func
        elif isinstance(current, ast.Attribute):
            names.append(current.attr)
            current = current.value
        elif isinstance(current, ast.Subscript):
            names.append("__subscript__")
            current = current.value
        else:
            break
    names.reverse()
    return names


def _has_bound(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Subscript) and isinstance(child.slice, ast.Slice):
            return True
        if isinstance(child, ast.Call):
            if any(keyword.arg in BATCHING_KEYWORDS for keyword in child.keywords):
                return True
    return False


def _is_queryset_expression(node: ast.AST) -> bool:
    names = _chain_names(node)
    if "objects" in names:
        return True
    return any(name in UNBOUNDED_QUERYSET_PRODUCERS for name in names) and any(
        name in {"objects", "using", "get_model"} for name in names
    )


def scan_unbounded_backfill(tree: ast.Module, rel: str) -> list[Finding]:
    """Scan a parsed migration AST for unbounded queryset loops and bulk writes."""

    findings: list[Finding] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor)):
            if _is_queryset_expression(node.iter) and not _has_bound(node.iter):
                findings.append(
                    Finding(
                        gate="unbounded-backfill",
                        path=rel,
                        line=node.lineno,
                        message="iterates a queryset with no slice or chunk bound",
                        remediation=(
                            "walk rows in bounded chunks using `.iterator(chunk_size=N)` "
                            "or an explicit primary-key slice loop."
                        ),
                    )
                )
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            for generator in node.generators:
                if _is_queryset_expression(generator.iter) and not _has_bound(generator.iter):
                    findings.append(
                        Finding(
                            gate="unbounded-backfill",
                            path=rel,
                            line=node.lineno,
                            message="comprehension materializes a queryset with no bound",
                            remediation=(
                                "materialize in bounded chunks using `.iterator(chunk_size=N)` "
                                "or an explicit slice."
                            ),
                        )
                    )
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            terminal = node.func.attr
            if terminal not in UNBOUNDED_BULK_WRITES:
                continue
            if not _is_queryset_expression(node.func.value):
                continue
            if _has_bound(node):
                continue
            findings.append(
                Finding(
                    gate="unbounded-backfill",
                    path=rel,
                    line=node.lineno,
                    message=(
                        f"`.{terminal}(...)` writes an unbounded queryset in a single statement"
                    ),
                    remediation=(
                        f"pass `batch_size=` where `.{terminal}()` supports it, "
                        "or drive updates from a bounded primary-key slice loop."
                    ),
                )
            )
    return findings


def gate_unbounded_backfill(
    root: Path,
    *,
    base: str | None = None,
    added_files: Iterable[str] | None = None,
    config: MultiDbConfig | None = None,
) -> GateResult:
    """Diff-scoped gate rejecting unbounded data backfills in newly added migrations.

    Refuses to pass blind when neither ``base`` nor explicit ``added_files`` is supplied.
    """

    result = GateResult(gate="unbounded-backfill")
    if added_files is None and not base:
        result.findings.append(
            Finding(
                gate="unbounded-backfill",
                path="<diff>",
                line=0,
                message=(
                    "no --base given, so newly added migrations cannot be identified; "
                    "this gate is diff-scoped and refuses to pass blind"
                ),
                remediation="re-run with `--base origin/main` or pass explicit `added_files`.",
            )
        )
        return result

    target_files = (
        sorted(str(rel) for rel in added_files)
        if added_files is not None
        else added_migration_files(str(base), root, config=config)
    )
    result.scanned_files = len(target_files)
    for rel in target_files:
        path = root / rel
        if not path.exists():
            continue
        tree = parse_source(path)
        if tree is None or not _references_run_python(tree):
            continue
        result.findings.extend(scan_unbounded_backfill(tree, rel))
    scope_desc = f"since {base}" if added_files is None else "from explicit diff set"
    result.note = f"{len(target_files)} migration(s) added {scope_desc}"
    return result


# ---------------------------------------------------------------------------
# Gate 5: literal-default-alias (diff-scoped)
# ---------------------------------------------------------------------------


def _is_default_alias_literal(node: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value == DEFAULT_ALIAS_LITERAL
    )


def _is_alias_expression(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and node.attr in ALIAS_ATTRIBUTE_TAILS


def _first_positional(node: ast.Call) -> ast.expr | None:
    return node.args[0] if node.args else None


def _is_transaction_atomic_call(
    node: ast.Call,
    tx_names: set[str],
    direct_atomic: set[str],
) -> bool:
    return _is_atomic_target(node.func, tx_names, direct_atomic)


def scan_literal_default_alias(tree: ast.Module) -> list[tuple[int, str]]:
    """Return ``[(line, description), ...]`` for bare ``"default"`` in alias positions."""

    tx_names, direct_atomic = _django_atomic_bindings(tree)
    hits: dict[tuple[int, int], str] = {}

    def record(literal: ast.AST, description: str) -> None:
        key = (getattr(literal, "lineno", 0), getattr(literal, "col_offset", -1))
        hits.setdefault(key, description)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "using" and _is_default_alias_literal(keyword.value):
                    record(keyword.value, '`using="default"` keyword argument')
            positional = _first_positional(node)
            if positional is not None and _is_default_alias_literal(positional):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "using":
                    record(positional, '`.using("default")` queryset alias')
                elif _is_transaction_atomic_call(node, tx_names, direct_atomic):
                    record(positional, '`transaction.atomic("default")` positional alias')
            continue
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            literals = [value for value in node.values if _is_default_alias_literal(value)]
            if literals and any(_is_alias_expression(value) for value in node.values):
                record(literals[0], '`<alias expression> or "default"` fallback')
            continue
        if isinstance(node, ast.Subscript):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "connections"
                and _is_default_alias_literal(node.slice)
            ):
                record(node.slice, '`connections["default"]` alias lookup')
    return sorted({(line, description) for (line, _col), description in hits.items()})


def _added_lines_from_diff(diff: str) -> dict[str, set[int]]:
    added: dict[str, set[int]] = {}
    current: str | None = None
    for raw in diff.splitlines():
        if raw.startswith("+++ "):
            target = raw[4:].strip()
            if target == "/dev/null":
                current = None
            elif target[:2] in ("a/", "b/"):
                current = target[2:]
            else:
                current = target
            continue
        if raw.startswith("@@") and current is not None:
            match = _HUNK_HEADER.match(raw)
            if not match:
                continue
            start = int(match.group("start"))
            count = 1 if match.group("count") is None else int(match.group("count"))
            if count:
                added.setdefault(current, set()).update(range(start, start + count))
    return added


def changed_source_lines(
    base: str,
    root: Path,
    *,
    config: MultiDbConfig | None = None,
) -> dict[str, frozenset[int]]:
    """Return ``{relative_path: frozenset(added_line_numbers)}`` authored since ``base``."""

    cfg = config or MultiDbConfig()
    try:
        merge_base = _git(["merge-base", base, "HEAD"], root).strip() or base
    except MultiDbSafetyError:
        merge_base = base
    diff = _git(["diff", "--unified=0", "--no-color", "--no-ext-diff", merge_base], root)
    added = {
        rel: lines
        for rel, lines in _added_lines_from_diff(diff).items()
        if _path_in_config_roots(rel, cfg)
    }
    for rel in _git(["ls-files", "--others", "--exclude-standard"], root).split():
        if not _path_in_config_roots(rel, cfg):
            continue
        path = root / rel
        try:
            total = len(path.read_text(encoding="utf-8").splitlines())
        except (OSError, UnicodeDecodeError):
            continue
        added.setdefault(rel, set()).update(range(1, total + 1))
    return {rel: frozenset(lines) for rel, lines in sorted(added.items()) if lines}


def gate_literal_default_alias(
    root: Path,
    *,
    base: str | None = None,
    changed_lines: Mapping[str, Iterable[int]] | None = None,
    allowlist: Mapping[str, str] | None = None,
    config: MultiDbConfig | None = None,
) -> GateResult:
    """Diff-scoped gate rejecting bare ``"default"`` literals in database-alias positions."""

    allowed = dict(allowlist or {})
    result = GateResult(gate="literal-default-alias")
    if changed_lines is None and not base:
        result.findings.append(
            Finding(
                gate="literal-default-alias",
                path="<diff>",
                line=0,
                message=(
                    "no --base given, so authored lines cannot be identified; "
                    "this gate is diff-scoped and refuses to pass blind"
                ),
                remediation="re-run with `--base origin/main` or pass explicit `changed_lines`.",
            )
        )
        return result

    authored: dict[str, frozenset[int]] = (
        {str(rel): frozenset(int(line) for line in lines) for rel, lines in changed_lines.items()}
        if changed_lines is not None
        else changed_source_lines(str(base), root, config=config)
    )
    result.scanned_files = len(authored)
    for rel, lines in sorted(authored.items()):
        path = root / rel
        if not path.exists():
            continue
        tree = parse_source(path)
        if tree is None:
            continue
        for line, description in scan_literal_default_alias(tree):
            if line not in lines:
                continue
            if rel in allowed or f"{rel}:{line}" in allowed:
                continue
            result.findings.append(
                Finding(
                    gate="literal-default-alias",
                    path=rel,
                    line=line,
                    message=(
                        f'authored line uses the bare `"default"` literal as a database '
                        f"alias ({description})"
                    ),
                    remediation=(
                        "import `DEFAULT_DB_ALIAS` from `django.db` (or resolve the tenant "
                        "alias dynamically), or add a reasoned allowlist entry."
                    ),
                )
            )
    total_lines = sum(len(lines) for lines in authored.values())
    result.note = (
        f"{total_lines} authored line(s) across {len(authored)} file(s); "
        f"allowlist holds {len(allowed)} named site(s)"
    )
    return result


# ---------------------------------------------------------------------------
# Gate 6: tenant-runtime-default-alias (whole-tree with AST-anchored identities)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TenantRuntimeAliasSite:
    """Stable AST-anchored site identity for a direct default-database pin."""

    line: int
    description: str
    symbol: str
    ordinal: int
    anchor: str

    def identity(self, path: str) -> str:
        return f"{path}::{self.symbol}::{self.description}::{self.ordinal}::{self.anchor}"


def _default_alias_import_names(tree: ast.Module) -> frozenset[str]:
    names: set[str] = {"DEFAULT_DB_ALIAS"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.module != "django.db":
            continue
        for imported in node.names:
            if imported.name == "DEFAULT_DB_ALIAS":
                names.add(imported.asname or imported.name)
    return frozenset(names)


def _is_direct_default_alias(node: ast.AST | None, names: frozenset[str]) -> bool:
    if _is_default_alias_literal(node):
        return True
    if isinstance(node, ast.Name) and node.id in names:
        return True
    return isinstance(node, ast.Attribute) and node.attr == "DEFAULT_DB_ALIAS"


def _symbol_ranges(tree: ast.Module) -> list[tuple[int, int, str]]:
    ranges: list[tuple[int, int, str]] = []

    def visit(nodes: Iterable[ast.stmt], prefix: str = "") -> None:
        for node in nodes:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            symbol = f"{prefix}.{node.name}" if prefix else node.name
            end_line = getattr(node, "end_lineno", None) or node.lineno
            ranges.append((node.lineno, end_line, symbol))
            visit(node.body, symbol)

    visit(tree.body)
    return ranges


def scan_tenant_runtime_default_alias_sites(tree: ast.Module) -> list[TenantRuntimeAliasSite]:
    """Find every direct default-alias pin (``"default"`` or ``DEFAULT_DB_ALIAS``) with anchor."""

    names = _default_alias_import_names(tree)
    tx_names, direct_atomic = _django_atomic_bindings(tree)
    parents = {
        id(child): parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    sibling_context: dict[int, tuple[str, str]] = {}
    for parent in ast.walk(tree):
        for _field, value in ast.iter_fields(parent):
            if (
                not isinstance(value, list)
                or not value
                or not all(isinstance(item, ast.stmt) for item in value)
            ):
                continue
            dumps = [ast.unparse(item) for item in value]
            for index, statement in enumerate(value):
                before = dumps[index - 1] if index else "<start>"
                after = dumps[index + 1] if index + 1 < len(dumps) else "<end>"
                sibling_context[id(statement)] = (before, after)

    hits: dict[tuple[int, int], tuple[str, str]] = {}

    def record(alias_node: ast.AST, description: str) -> None:
        key = (getattr(alias_node, "lineno", 0), getattr(alias_node, "col_offset", -1))
        statement: ast.AST = alias_node
        while not isinstance(statement, ast.stmt) and id(statement) in parents:
            statement = parents[id(statement)]
        statement_dump = ast.unparse(statement)
        before, after = sibling_context.get(id(statement), ("<start>", "<end>"))
        anchor = hashlib.sha256(
            f"{before}\n{statement_dump}\n{after}".encode()
        ).hexdigest()[:16]
        hits.setdefault(key, (description, anchor))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "using" and _is_direct_default_alias(keyword.value, names):
                    record(keyword.value, "direct default `using=` alias")
            positional = _first_positional(node)
            if positional is not None and _is_direct_default_alias(positional, names):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "using":
                    record(positional, "direct default queryset `.using(...)` alias")
                elif _is_transaction_atomic_call(node, tx_names, direct_atomic):
                    record(positional, "direct default `transaction.atomic(...)` alias")
            continue
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            defaults = [value for value in node.values if _is_direct_default_alias(value, names)]
            if defaults and any(_is_alias_expression(value) for value in node.values):
                record(defaults[0], "direct default alias fallback")
            continue
        if isinstance(node, ast.Subscript):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "connections"
                and _is_direct_default_alias(node.slice, names)
            ):
                record(node.slice, "direct default `connections[...]` alias lookup")

    ranges = _symbol_ranges(tree)
    ordinals: dict[tuple[str, str], int] = {}
    sites: list[TenantRuntimeAliasSite] = []
    for (line, _col), (description, anchor) in sorted(hits.items()):
        enclosing = [item for item in ranges if item[0] <= line <= item[1]]
        symbol = min(enclosing, key=lambda item: item[1] - item[0])[2] if enclosing else "<module>"
        ordinal_key = (symbol, description)
        ordinal = ordinals.get(ordinal_key, 0) + 1
        ordinals[ordinal_key] = ordinal
        sites.append(TenantRuntimeAliasSite(line, description, symbol, ordinal, anchor))
    return sites


def gate_tenant_runtime_default_alias(
    root: Path,
    *,
    exceptions: Mapping[str, str] | None = None,
    baseline: Mapping[str, str] | None = None,
    config: MultiDbConfig | None = None,
) -> GateResult:
    """Whole-tree gate rejecting direct default-database pins in tenant runtime code."""

    cfg = config or MultiDbConfig()
    reviewed = dict(exceptions or {})
    frozen = dict(baseline or {})
    result = GateResult(gate="tenant-runtime-default-alias")
    live: set[str] = set()
    live_debt: set[str] = set()
    excluded_tests = 0
    excluded_migrations = 0

    for entry, reason in sorted({**frozen, **reviewed}.items()):
        if not str(reason).strip():
            result.findings.append(
                Finding(
                    gate=result.gate,
                    path=entry.split("::", 1)[0],
                    line=0,
                    message="retained direct-default site has no written reason",
                    remediation="state the exception or debt reason, or remove the entry.",
                )
            )

    for path in iter_python_sources(root, cfg):
        rel = relative_path(path, root)
        if is_test_path(rel):
            excluded_tests += 1
            continue
        if is_migration_path(rel):
            excluded_migrations += 1
            continue
        tree = parse_source(path)
        if tree is None:
            continue
        result.scanned_files += 1
        for site in scan_tenant_runtime_default_alias_sites(tree):
            identity = site.identity(rel)
            service_key = f"{rel}::*"
            matched = (
                identity
                if identity in reviewed
                else service_key
                if service_key in reviewed
                else None
            )
            if matched is not None:
                live.add(matched)
                continue
            if identity in frozen:
                live_debt.add(identity)
                continue
            result.findings.append(
                Finding(
                    gate=result.gate,
                    path=rel,
                    line=site.line,
                    message=f"tenant runtime operation uses a {site.description}",
                    remediation=(
                        "resolve the alias through `current_tenant_db_alias()`, or add the "
                        f"stable site identity `{identity}` to exceptions with a written reason."
                    ),
                )
            )

    stale = sorted(set(reviewed) - live)
    stale_debt = sorted(set(frozen) - live_debt)
    result.vacuous_allowlist_entries = tuple(stale)
    result.exempted_by_path = excluded_tests + excluded_migrations
    summary = (
        f"{result.scanned_files} runtime file(s) scanned; "
        f"{excluded_tests} test file(s) and {excluded_migrations} migration file(s) excluded; "
        f"{len(live)} live and {len(stale)} stale reviewed exception(s); "
        f"{len(live_debt)}/{len(frozen)} pre-existing debt site(s) remain"
    )
    lines = [summary]
    lines.extend(f"live exception: {entry} ({reviewed[entry]})" for entry in sorted(live))
    lines.extend(f"stale exception: {entry} (suppressed nothing)" for entry in stale)
    lines.extend(f"retired debt: {entry}" for entry in stale_debt)
    result.note = "\n".join(lines)
    return result


def render_gate_report(results: Sequence[GateResult]) -> str:
    lines: list[str] = []
    for result in results:
        status = "PASS" if result.ok else "FAIL"
        lines.append(f"[{status}] {result.gate} (scanned {result.scanned_files} file(s))")
        if result.note:
            for note_line in result.note.splitlines():
                lines.append(f"  {note_line}")
        for finding in result.findings:
            lines.append("  " + finding.render().replace("\n", "\n  "))
    return "\n".join(lines)
