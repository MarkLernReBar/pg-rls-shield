"""Pure-AST Celery task-bind census separating DB-alias binding from RLS GUC binding.

In multi-tenant PostgreSQL architectures that use both physical database routing
and Row-Level Security, "is this background task bound?" is two distinct questions:

1. ``can_bind_alias``: establishes which physical database alias statements hit.
2. ``can_bind_guc``: sets the transaction-local RLS GUC (for example
   ``app.tenant_id``) so rows are visible under a ``NOBYPASSRLS`` role.

A task that binds only the physical alias still silently reads zero rows under
fail-closed RLS. A task that calls a helper which binds internally does NOT
protect the task's own earlier statements.

This module resolves module-qualified call graphs and class inheritance hierarchies
to a fixpoint with zero imports, zero database access, and a content-hashed LRU
cache keyed on the exact source bytes scanned.
"""

from __future__ import annotations

import ast
import hashlib
import pathlib
import re
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

DEFAULT_ALIAS_BIND_CALLS: frozenset[str] = frozenset(
    {"bind_tenant_database", "tenant_connection"}
)
DEFAULT_GUC_BIND_CALLS: frozenset[str] = frozenset(
    {
        "tenant_database_unit",
        "tenant_database_unit_if_unbound",
        "bind_tenant_session",
    }
)
DEFAULT_DIRECT_CALL_SCOPING_BINDS: frozenset[str] = frozenset({"bind_tenant_session"})
DEFAULT_GUC_HOLDING_ROOT_BASES: frozenset[str] = frozenset({"TenantTask"})
DEFAULT_SEGMENTED_ROOT_BASES: frozenset[str] = frozenset({"SegmentedTenantTask"})
DEFAULT_TASK_DECORATOR_SUFFIXES: tuple[str, ...] = (
    "shared_task",
    "app.task",
    "celery_app.task",
)
DEFAULT_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {"tests", "testing", "migrations", "__pycache__", ".venv", "venv", ".git"}
)

CENSUS_CACHE_MAX_ENTRIES = 64

_Ref = tuple[str, str]
_MISSING = object()
_Value = TypeVar("_Value")


@dataclass(frozen=True)
class CensusConfig:
    """Caller-supplied rules defining binders, task bases, and outbox registrations."""

    alias_bind_calls: frozenset[str] = DEFAULT_ALIAS_BIND_CALLS
    guc_bind_calls: frozenset[str] = DEFAULT_GUC_BIND_CALLS
    #: Plain side-effect functions that bind the current transaction when called
    #: directly in a task body. Never include ``@contextmanager`` helpers here:
    #: calling a context manager without ``with`` creates and discards a generator.
    direct_call_scoping_binds: frozenset[str] = DEFAULT_DIRECT_CALL_SCOPING_BINDS
    guc_holding_root_bases: frozenset[str] = DEFAULT_GUC_HOLDING_ROOT_BASES
    segmented_root_bases: frozenset[str] = DEFAULT_SEGMENTED_ROOT_BASES
    task_decorator_suffixes: tuple[str, ...] = DEFAULT_TASK_DECORATOR_SUFFIXES
    guc_name: str = "app.tenant_id"
    migrated_task_names: frozenset[str] = frozenset()
    segmented_migrated_task_names: frozenset[str] = frozenset()
    skip_dir_names: frozenset[str] = DEFAULT_SKIP_DIR_NAMES

    @property
    def sentinel_binders(self) -> frozenset[str]:
        return self.alias_bind_calls | self.guc_bind_calls

    @property
    def all_bound_root_bases(self) -> frozenset[str]:
        return self.guc_holding_root_bases | self.segmented_root_bases

    def fingerprint_bytes(self) -> bytes:
        parts = [
            f"guc={self.guc_name}",
            "alias=" + ",".join(sorted(self.alias_bind_calls)),
            "guc_calls=" + ",".join(sorted(self.guc_bind_calls)),
            "direct=" + ",".join(sorted(self.direct_call_scoping_binds)),
            "holding_bases=" + ",".join(sorted(self.guc_holding_root_bases)),
            "segmented_bases=" + ",".join(sorted(self.segmented_root_bases)),
            "decorators=" + ",".join(self.task_decorator_suffixes),
            "migrated=" + ",".join(sorted(self.migrated_task_names)),
            "segmented_migrated=" + ",".join(sorted(self.segmented_migrated_task_names)),
            "skip=" + ",".join(sorted(self.skip_dir_names)),
        ]
        return "\0".join(parts).encode("utf-8")


@dataclass(frozen=True)
class TaskRecord:
    """Dual-verdict binding classification for one discovered Celery task."""

    name: str
    module: str
    func: str
    lineno: int
    on_bound_base: bool
    migrated: bool
    binds_alias: bool
    binds_guc: bool = False
    segmented: bool = False

    @property
    def location(self) -> str:
        return f"{self.module.replace('.', '/')}.py:{self.lineno}"

    @property
    def can_bind_alias(self) -> bool:
        """True when the task reaches a physical tenant DB alias bind."""

        return self.on_bound_base or self.migrated or self.binds_alias

    @property
    def base_holds_guc(self) -> bool:
        """True when the task base or outbox holds the RLS GUC across ``run()``."""

        return (self.on_bound_base or self.migrated) and not self.segmented

    @property
    def can_bind_guc(self) -> bool:
        """True when the task sets the RLS GUC across its own statements."""

        return self.base_holds_guc or self.binds_guc

    @property
    def binds_alias_but_not_guc(self) -> bool:
        """Routes to the right DB alias yet still reads zero rows under fail-closed RLS."""

        return self.can_bind_alias and not self.can_bind_guc


@dataclass(frozen=True)
class CensusEvaluation:
    """Result of evaluating task census records against declared exception registers."""

    new_unbound_alias: tuple[TaskRecord, ...]
    stale_unbound_alias: tuple[str, ...]
    new_guc_gap: tuple[TaskRecord, ...]
    stale_guc_gap: tuple[str, ...]
    blank_reason_entries: tuple[str, ...]
    overlapping_register_entries: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not (
            self.new_unbound_alias
            or self.stale_unbound_alias
            or self.new_guc_gap
            or self.stale_guc_gap
            or self.blank_reason_entries
            or self.overlapping_register_entries
        )


@dataclass
class _FuncInfo:
    refs: set[_Ref] = field(default_factory=set)
    sentinels: set[str] = field(default_factory=set)
    scoping_refs: set[_Ref] = field(default_factory=set)
    scoping_sentinels: set[str] = field(default_factory=set)


class _LruMemo(Generic[_Value]):
    def __init__(self, max_entries: int = CENSUS_CACHE_MAX_ENTRIES) -> None:
        self._entries: OrderedDict[str, _Value] = OrderedDict()
        self._max_entries = max_entries
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Any:
        try:
            value = self._entries[key]
        except KeyError:
            self._misses += 1
            return _MISSING
        self._entries.move_to_end(key)
        self._hits += 1
        return value

    def put(self, key: str, value: _Value) -> None:
        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()
        self._hits = 0
        self._misses = 0

    def stats(self) -> dict[str, int]:
        return {
            "hits": self._hits,
            "misses": self._misses,
            "entries": len(self._entries),
        }


_CENSUS_MEMO: _LruMemo[tuple[TaskRecord, ...]] = _LruMemo()
_SEGMENTED_FAMILY_MEMO: _LruMemo[frozenset[str]] = _LruMemo()


def clear_census_cache() -> None:
    """Empty both content-hashed LRU memos and reset hit/miss counters."""

    _CENSUS_MEMO.clear()
    _SEGMENTED_FAMILY_MEMO.clear()


def census_cache_stats() -> dict[str, dict[str, int]]:
    """Return hits, misses, and entry count separately for each memo."""

    return {
        "census": _CENSUS_MEMO.stats(),
        "segmented_base_family": _SEGMENTED_FAMILY_MEMO.stats(),
    }


def _iter_source_files(
    root: pathlib.Path, skip_dir_names: frozenset[str]
) -> Iterable[pathlib.Path]:
    for path in sorted(root.rglob("*.py")):
        rel_parts = path.relative_to(root).parts
        if any(part in skip_dir_names for part in rel_parts[:-1]):
            continue
        yield path


def _file_fingerprint(root: pathlib.Path, config: CensusConfig) -> str:
    digest = hashlib.blake2b(digest_size=32)
    digest.update(config.fingerprint_bytes())
    digest.update(b"\0")
    for path in _iter_source_files(root, config.skip_dir_names):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.blake2b(path.read_bytes(), digest_size=32).digest())
    return digest.hexdigest()


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return f"{head}.{node.attr}" if head else None
    return None


def _import_bindings(tree: ast.AST, module: str) -> tuple[dict[str, _Ref], dict[str, str]]:
    from_imports: dict[str, _Ref] = {}
    module_aliases: dict[str, str] = {}
    package = module.rsplit(".", 1)[0] if "." in module else ""

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".") if package else []
                base = ".".join(parts[: len(parts) - node.level + 1]) if parts else ""
                target = ".".join(p for p in (base, node.module) if p)
            else:
                target = node.module or ""
            if not target:
                continue
            for alias in node.names:
                local = alias.asname or alias.name
                from_imports[local] = (target, alias.name)
                module_aliases.setdefault(local, f"{target}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    module_aliases[alias.asname] = alias.name
                else:
                    module_aliases[alias.name.split(".")[0]] = alias.name.split(".")[0]
                    module_aliases.setdefault(alias.name, alias.name)
    return from_imports, module_aliases


def _class_bases(tree: ast.AST) -> dict[str, set[str]]:
    bases: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        names = bases.setdefault(node.name, set())
        for base in node.bases:
            dotted = _dotted(base)
            if dotted:
                names.add(dotted.rsplit(".", 1)[-1])
    return bases


def _base_family(classes: dict[str, set[str]], roots: frozenset[str]) -> frozenset[str]:
    family = set(roots)
    while True:
        grown = {
            name
            for name, base_names in classes.items()
            if name not in family and base_names & family
        }
        if not grown:
            return frozenset(family)
        family |= grown


def _resolve(
    node: ast.AST,
    *,
    module: str,
    defined: set[str],
    from_imports: dict[str, _Ref],
    module_aliases: dict[str, str],
    sentinel_binders: frozenset[str],
) -> tuple[_Ref | None, str | None]:
    if isinstance(node, ast.Name):
        name = node.id
        sentinel = name if name in sentinel_binders else None
        if name in from_imports:
            return from_imports[name], sentinel
        if name in defined:
            return (module, name), sentinel
        return None, sentinel

    if isinstance(node, ast.Attribute):
        attr = node.attr
        sentinel = attr if attr in sentinel_binders else None
        receiver = _dotted(node.value)
        if receiver is None:
            return None, sentinel
        target_module = module_aliases.get(receiver)
        if target_module is None and receiver in from_imports:
            owner, name = from_imports[receiver]
            target_module = f"{owner}.{name}"
        if target_module is None:
            return None, sentinel
        return (target_module, attr), sentinel

    return None, None


def _function_references(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    module: str,
    defined: set[str],
    from_imports: dict[str, _Ref],
    module_aliases: dict[str, str],
    config: CensusConfig,
    raw_guc_write_re: re.Pattern[str],
) -> _FuncInfo:
    info = _FuncInfo()
    sentinels = config.sentinel_binders
    raw_guc_sentinel = "__raw_guc_write__"

    def record(target: ast.AST) -> str | None:
        ref, sentinel = _resolve(
            target,
            module=module,
            defined=defined,
            from_imports=from_imports,
            module_aliases=module_aliases,
            sentinel_binders=sentinels,
        )
        if ref is not None:
            info.refs.add(ref)
        if sentinel is not None:
            info.sentinels.add(sentinel)
        return sentinel

    def record_scoping(target: ast.AST) -> None:
        ref, sentinel = _resolve(
            target,
            module=module,
            defined=defined,
            from_imports=from_imports,
            module_aliases=module_aliases,
            sentinel_binders=sentinels,
        )
        if ref is not None:
            info.scoping_refs.add(ref)
        if sentinel is not None:
            info.scoping_sentinels.add(sentinel)

    for statement in node.body:
        for sub in ast.walk(statement):
            if isinstance(sub, ast.Call):
                if record(sub.func) in config.direct_call_scoping_binds:
                    record_scoping(sub.func)
            elif isinstance(sub, (ast.With, ast.AsyncWith)):
                for item in sub.items:
                    if isinstance(item.context_expr, ast.Call):
                        record_scoping(item.context_expr.func)
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                if raw_guc_write_re.search(sub.value):
                    info.sentinels.add(raw_guc_sentinel)
                    info.scoping_sentinels.add(raw_guc_sentinel)

    for decorator in node.decorator_list:
        for sub in ast.walk(decorator):
            if isinstance(sub, (ast.Name, ast.Attribute)):
                record(sub)
                record_scoping(sub)

    return info


def _task_declaration(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    decorator_suffixes: tuple[str, ...],
) -> tuple[str | None, str | None] | None:
    for decorator in node.decorator_list:
        call = decorator if isinstance(decorator, ast.Call) else None
        target = call.func if call else decorator
        label = ast.unparse(target)
        if not label.endswith(decorator_suffixes):
            continue
        explicit_name: str | None = None
        base: str | None = None
        for keyword in call.keywords if call else ():
            if (
                keyword.arg == "name"
                and isinstance(keyword.value, ast.Constant)
                and isinstance(keyword.value.value, str)
            ):
                explicit_name = keyword.value.value
            if keyword.arg == "base":
                base = ast.unparse(keyword.value).split(".")[-1]
        return explicit_name, base
    return None


def _all_class_bases(root: pathlib.Path, skip_dir_names: frozenset[str]) -> dict[str, set[str]]:
    classes: dict[str, set[str]] = {}
    for path in _iter_source_files(root, skip_dir_names):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for name, base_names in _class_bases(tree).items():
            classes.setdefault(name, set()).update(base_names)
    return classes


def _close(functions: dict[_Ref, _FuncInfo], seeds: frozenset[str]) -> set[_Ref]:
    binders = {ref for ref, info in functions.items() if info.sentinels & seeds}
    while True:
        grown = {
            ref
            for ref, info in functions.items()
            if ref not in binders and info.refs & binders
        }
        if not grown:
            return binders
        binders |= grown


def segmented_base_family(
    root: pathlib.Path,
    *,
    config: CensusConfig | None = None,
) -> frozenset[str]:
    """Return every class name transitively subclassing ``config.segmented_root_bases``."""

    cfg = config or CensusConfig()
    key = _file_fingerprint(root, cfg)
    cached = _SEGMENTED_FAMILY_MEMO.get(key)
    if cached is _MISSING:
        cached = _base_family(_all_class_bases(root, cfg.skip_dir_names), cfg.segmented_root_bases)
        _SEGMENTED_FAMILY_MEMO.put(key, cached)
    return cached  # type: ignore[no-any-return]


def _census_uncached(root: pathlib.Path, config: CensusConfig) -> list[TaskRecord]:
    functions: dict[_Ref, _FuncInfo] = {}
    classes: dict[str, set[str]] = {}
    tasks: list[tuple[str, str, int, str | None, str | None, _FuncInfo]] = []
    raw_guc_write_re = re.compile(rf"set_config\(\s*'{re.escape(config.guc_name)}'")
    raw_guc_sentinel = frozenset({"__raw_guc_write__"})

    for path in _iter_source_files(root, config.skip_dir_names):
        rel = path.relative_to(root).as_posix()
        module = rel[:-3].replace("/", ".")
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue

        from_imports, module_aliases = _import_bindings(tree, module)
        defined = {
            n.name
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for class_name, base_names in _class_bases(tree).items():
            classes.setdefault(class_name, set()).update(base_names)

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            info = _function_references(
                node,
                module=module,
                defined=defined,
                from_imports=from_imports,
                module_aliases=module_aliases,
                config=config,
                raw_guc_write_re=raw_guc_write_re,
            )
            existing = functions.get((module, node.name))
            if existing is None:
                functions[(module, node.name)] = info
            else:
                existing.refs |= info.refs
                existing.sentinels |= info.sentinels
                existing.scoping_refs |= info.scoping_refs
                existing.scoping_sentinels |= info.scoping_sentinels
            declaration = _task_declaration(node, config.task_decorator_suffixes)
            if declaration is not None:
                explicit, base = declaration
                tasks.append((module, node.name, node.lineno, explicit, base, info))

    alias_seeds = config.alias_bind_calls | config.guc_bind_calls | raw_guc_sentinel
    guc_seeds = config.guc_bind_calls | raw_guc_sentinel
    alias_binders = _close(functions, alias_seeds)
    guc_binders = _close(functions, guc_seeds)
    bound_family = _base_family(classes, config.all_bound_root_bases)
    segmented_family = _base_family(classes, config.segmented_root_bases)

    records: list[TaskRecord] = []
    for module, func, lineno, explicit, base, info in tasks:
        name = explicit or f"{module}.{func}"
        records.append(
            TaskRecord(
                name=name,
                module=module,
                func=func,
                lineno=lineno,
                on_bound_base=bool(base and base in bound_family),
                migrated=name in config.migrated_task_names,
                binds_alias=bool(info.scoping_refs & alias_binders)
                or bool(info.scoping_sentinels & alias_seeds),
                binds_guc=bool(info.scoping_refs & guc_binders)
                or bool(info.scoping_sentinels & guc_seeds),
                segmented=(
                    name in config.segmented_migrated_task_names
                    or bool(base and base in segmented_family)
                ),
            )
        )
    return sorted(records, key=lambda r: r.name)


def run_task_bind_census(
    root: pathlib.Path,
    *,
    config: CensusConfig | None = None,
) -> list[TaskRecord]:
    """Scan ``root`` and return every Celery task classified on both verdicts.

    Memoized on the exact file bytes and config; always returns a fresh list.
    """

    cfg = config or CensusConfig()
    key = _file_fingerprint(root, cfg)
    cached = _CENSUS_MEMO.get(key)
    if cached is _MISSING:
        cached = tuple(_census_uncached(root, cfg))
        _CENSUS_MEMO.put(key, cached)
    return list(cached)


def unbound_alias_tasks(
    root: pathlib.Path,
    *,
    config: CensusConfig | None = None,
) -> list[TaskRecord]:
    """Return tasks that cannot bind a physical tenant DB alias."""

    return [r for r in run_task_bind_census(root, config=config) if not r.can_bind_alias]


def alias_bound_but_missing_guc_tasks(
    root: pathlib.Path,
    *,
    config: CensusConfig | None = None,
) -> list[TaskRecord]:
    """Return tasks that bind a DB alias yet leave the RLS GUC unbound."""

    return [r for r in run_task_bind_census(root, config=config) if r.binds_alias_but_not_guc]


def evaluate_task_census(
    records: Iterable[TaskRecord],
    *,
    known_unbound_alias: Mapping[str, str] | None = None,
    known_guc_gap: Mapping[str, str] | None = None,
) -> CensusEvaluation:
    """Enforce bidirectional drift control against written exception registers.

    Fails when:
    * a task becomes unbound outside ``known_unbound_alias`` or ``known_guc_gap``;
    * a register row goes stale because its task now binds;
    * any register row carries a blank reason;
    * the same task appears in both registers.
    """

    alias_reg = dict(known_unbound_alias or {})
    guc_reg = dict(known_guc_gap or {})

    record_list = list(records)
    actual_unbound_alias = {r.name: r for r in record_list if not r.can_bind_alias}
    actual_guc_gap = {r.name: r for r in record_list if r.binds_alias_but_not_guc}

    new_unbound_alias = tuple(
        actual_unbound_alias[name]
        for name in sorted(actual_unbound_alias)
        if name not in alias_reg
    )
    stale_unbound_alias = tuple(
        name for name in sorted(alias_reg) if name not in actual_unbound_alias
    )
    new_guc_gap = tuple(
        actual_guc_gap[name] for name in sorted(actual_guc_gap) if name not in guc_reg
    )
    stale_guc_gap = tuple(name for name in sorted(guc_reg) if name not in actual_guc_gap)

    blank_reasons = sorted(
        {
            *(name for name, reason in alias_reg.items() if not str(reason or "").strip()),
            *(name for name, reason in guc_reg.items() if not str(reason or "").strip()),
        }
    )
    overlap = sorted(set(alias_reg) & set(guc_reg))

    return CensusEvaluation(
        new_unbound_alias=new_unbound_alias,
        stale_unbound_alias=stale_unbound_alias,
        new_guc_gap=new_guc_gap,
        stale_guc_gap=stale_guc_gap,
        blank_reason_entries=tuple(blank_reasons),
        overlapping_register_entries=tuple(overlap),
    )
