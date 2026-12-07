"""Pure-AST static safety gates for multi-database Django applications.

Two gates catch routing bugs that Django's ``DATABASE_ROUTERS`` cannot intercept:

``atomic-using``
    Detects ``transaction.atomic(...)`` calls and parenthesis-less
    ``@transaction.atomic`` decorators without an explicit ``using=`` alias.
    ``transaction.atomic`` never consults ``DATABASE_ROUTERS``; omitting ``using=``
    silently opens the transaction on ``default``. Supports a per-file count
    ratchet baseline so legacy debt can only shrink while new sites fail CI.

``bare-connection``
    Detects ``from django.db import connection`` (and direct ``django.db.connection``
    attribute access) in product code. Requires every allowlisted path to state a
    non-empty written reason, reports vacuous allowlist entries that suppressed
    nothing, counts files dropped by test/migration path exemptions, and scans
    routed ``models.py`` files even when nested inside a ``tests/`` directory.
"""

from __future__ import annotations

import ast
import json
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
) -> list[GateResult]:
    """Run both multi-DB AST safety gates and return their results."""

    return [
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
