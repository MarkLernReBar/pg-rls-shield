"""Over-reporting-biased SQL read tripwire for PostgreSQL Row-Level Security.

When an application connects under a ``BYPASSRLS`` or table-owner role, fail-closed
RLS policies such as::

    tenant_id::text = current_setting('app.tenant_id', true)

are silently bypassed. The moment the application switches to a ``NOBYPASSRLS``
non-owner role, every unbound ``SELECT`` returns zero rows silently instead of
raising an error.

This module intercepts SQL statements before execution in three modes:

* ``allow``: disabled (installs no wrapper).
* ``log`` (alias ``report``): logs unbound statements touching declared RLS tables,
  throttled per ``(alias, table, site, framework)``, without raising.
* ``refuse``: logs the same marker and raises :class:`UnboundTenantReadError`
  BEFORE the statement executes, ignoring log throttles.

Where any classification is uncertain, the tripwire falls toward over-reporting.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from types import FrameType
from typing import Any, Literal, NamedTuple

logger = logging.getLogger(__name__)

POLICY_ALLOW: Literal["allow"] = "allow"
POLICY_LOG: Literal["log"] = "log"
POLICY_REPORT: Literal["log"] = "log"
POLICY_REFUSE: Literal["refuse"] = "refuse"
TripwirePolicy = Literal["allow", "log", "refuse"]

UNBOUND_READ_MARKER = "SECURITY tenant_unbound_read"
ALIAS_DIVERGENCE_MARKER = "SECURITY tenant_alias_divergence"
ADJUDICATED_SUPPRESSION_MARKER = "SECURITY rls_adjudicated_suppression"
MIGRATOR_EXEMPTION_MARKER = "SECURITY rls_migrator_exemption"

SITE_UNRESOLVED = "<site-unresolved>"

DEFAULT_SKIP_PATH_FRAGMENTS: tuple[str, ...] = (
    "/django/",
    "/psycopg/",
    "/psycopg2/",
    "/asgiref/",
    "/rest_framework/",
)
DEFAULT_WIDENED_PATH_FRAGMENTS: tuple[str, ...] = ("/rest_framework/",)

_QUOTED_IDENTIFIER = re.compile(r'"([A-Za-z0-9_]+)"')
_BARE_IDENTIFIER = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_PLAIN_SELECT_RE = re.compile(r"^\s*SELECT\b", re.IGNORECASE)
_LOCKING_CLAUSE_RE = re.compile(
    r"\bFOR\s+(?:NO\s+KEY\s+UPDATE|UPDATE|KEY\s+SHARE|SHARE)\b",
    re.IGNORECASE,
)
_FLUSH_TRUNCATE_RE = re.compile(r"^\s*TRUNCATE\b", re.IGNORECASE)
_TAIL_CLAUSE_RE = re.compile(r"\b(WHERE|SET|VALUES)\b", re.IGNORECASE)
_STATEMENT_PREFIX_LENGTH = 200
_SELF_MODULE = __name__

_HARNESS_FLUSH_STATE = threading.local()


class UnboundTenantReadError(RuntimeError):
    """Raised under ``refuse`` before an unbound RLS-table statement executes."""


def parse_tripwire_policy(raw: str | None) -> TripwirePolicy:
    """Parse ``allow`` | ``log`` | ``report`` | ``refuse``.

    An absent or empty value defaults to ``allow`` so the wrapper incurs zero
    cost when unconfigured. A non-empty unrecognized value fails toward
    over-reporting (``log``), never silently toward ``allow``.
    """

    if raw is None:
        return POLICY_ALLOW
    normalized = str(raw).strip().lower()
    if not normalized:
        return POLICY_ALLOW
    if normalized == POLICY_ALLOW:
        return POLICY_ALLOW
    if normalized in (POLICY_LOG, "report"):
        return POLICY_LOG
    if normalized == POLICY_REFUSE:
        return POLICY_REFUSE
    return POLICY_LOG


def _normalize_rls_tables(tables: Mapping[str, str] | Iterable[str]) -> dict[str, str]:
    if isinstance(tables, Mapping):
        return {str(name): str(cls or "rls") for name, cls in tables.items()}
    return {str(name): "rls" for name in tables}


class ConnectionBindTracker:
    """In-memory transaction-scoped bind registry keyed per connection object."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()
        self._fallback: dict[int, str] = {}

    def bind(self, connection: Any, tenant_id: str) -> None:
        tenant = str(tenant_id).strip()
        if not tenant:
            self.clear(connection)
            return
        with self._lock:
            try:
                self._records[connection] = tenant
            except TypeError:
                self._fallback[id(connection)] = tenant

    def clear(self, connection: Any) -> None:
        with self._lock:
            try:
                self._records.pop(connection, None)
            except TypeError:
                pass
            self._fallback.pop(id(connection), None)

    def current_tenant(self, connection: Any) -> str | None:
        with self._lock:
            try:
                if connection in self._records:
                    return self._records[connection]
            except TypeError:
                pass
            return self._fallback.get(id(connection))

    def is_live(self, connection: Any) -> bool:
        return bool(getattr(connection, "in_atomic_block", False)) and (
            self.current_tenant(connection) is not None
        )


def _in_harness_flush_window() -> bool:
    return bool(getattr(_HARNESS_FLUSH_STATE, "active", False))


@contextlib.contextmanager
def harness_flush_window() -> Iterator[None]:
    """Exempt a leading ``TRUNCATE`` test-teardown flush from ``refuse`` on this thread.

    Refuses to open outside a ``pytest`` process so production code cannot open
    the window. Clears in ``finally`` so an aborted teardown never leaks state.
    """

    if "pytest" not in sys.modules:
        raise RuntimeError(
            "harness_flush_window() refused to open: may only be opened inside a pytest process"
        )
    _HARNESS_FLUSH_STATE.active = True
    try:
        yield
    finally:
        _HARNESS_FLUSH_STATE.active = False


def _statement_is_exempt_harness_flush(text: str) -> bool:
    if not _in_harness_flush_window():
        return False
    return _FLUSH_TRUNCATE_RE.match(text) is not None


# ---------------------------------------------------------------------------
# Hand-written PostgreSQL SQL splitter and closed schema-DDL allowlist.
# Follows PostgreSQL scan.l character sets so lexer disagreements fail closed.
# ---------------------------------------------------------------------------

_LEADING_DDL_KEYWORDS = frozenset({"ALTER", "DROP", "COMMENT", "GRANT", "REVOKE", "CREATE", "SET"})
_ANY_OBJECT_KEYWORDS = frozenset({"ALTER", "DROP", "GRANT", "REVOKE"})
_CREATE_OBJECTS = frozenset(
    {
        "POLICY",
        "INDEX",
        "TRIGGER",
        "FUNCTION",
        "PROCEDURE",
        "SEQUENCE",
        "TYPE",
        "DOMAIN",
        "EXTENSION",
        "SCHEMA",
        "RULE",
    }
)
_CREATE_OR_REPLACE_OBJECTS = frozenset({"FUNCTION", "PROCEDURE", "TRIGGER", "VIEW", "RULE"})

_WORD = "word"
_QIDENT = "qident"
_LITERAL = "literal"
_PUNCT = "punct"
_Token = tuple[str, str]

_PG_NEWLINE = re.compile(r"[\n\r]")
_PG_SPACE = frozenset(" \t\n\r\f\v")


class _Unparseable(Exception):
    """Raised when SQL cannot be tokenized identically to PostgreSQL."""


def _is_identifier_char(char: str) -> bool:
    return (char.isascii() and (char.isalnum() or char in "_$")) or ord(char) >= 0x80


def _follows_identifier_char(text: str, i: int) -> bool:
    return i > 0 and _is_identifier_char(text[i - 1])


def _block_comment_end(text: str, start: int) -> int | None:
    depth, j, n = 0, start, len(text)
    while j < n:
        if text.startswith("/*", j):
            depth, j = depth + 1, j + 2
        elif text.startswith("*/", j):
            depth, j = depth - 1, j + 2
            if depth == 0:
                return j
        else:
            j += 1
    return None


def _line_comment_end(text: str, start: int) -> int:
    newline = _PG_NEWLINE.search(text, start)
    return len(text) if newline is None else newline.end()


def _doubled_quote_end(text: str, start: int, quote: str) -> int | None:
    j = start + 1
    while True:
        k = text.find(quote, j)
        if k < 0:
            return None
        if text.startswith(quote, k + 1):
            j = k + 2
            continue
        return k + 1


def _e_string_end(text: str, quote: int) -> int | None:
    j, n = quote + 1, len(text)
    while j < n:
        char = text[j]
        if char == "\\" or (char == "'" and text.startswith("'", j + 1)):
            j += 2
        elif char == "'":
            return j + 1
        else:
            j += 1
    return None


def _refuse_e_string_continuation(text: str, end: int) -> None:
    i, n = end, len(text)
    while i < n:
        if text[i] in _PG_SPACE:
            i += 1
        elif text.startswith("--", i):
            i = _line_comment_end(text, i)
        elif text.startswith("/*", i):
            block_end = _block_comment_end(text, i)
            i = n if block_end is None else block_end
        else:
            break
    if text.startswith("'", i):
        raise _Unparseable


def _dollar_quote_end(text: str, start: int) -> int | None:
    j, n = start + 1, len(text)
    while j < n and text[j] != "$" and _is_identifier_char(text[j]):
        j += 1
    if j >= n or text[j] != "$":
        return None
    if not text[start + 1 : j].isascii():
        raise _Unparseable
    delimiter = text[start : j + 1]
    close = text.find(delimiter, j + 1)
    if close < 0:
        raise _Unparseable
    return close + len(delimiter)


def _run_end(text: str, start: int, accepts: Callable[[str], bool]) -> int:
    j = start
    while j < len(text) and accepts(text[j]):
        j += 1
    return j


def _is_number_char(char: str) -> bool:
    return char.isascii() and (char.isalnum() or char in "_.")


def _refuse_identifier_or_quote_at(text: str, i: int) -> None:
    if i < len(text) and (_is_identifier_char(text[i]) or text[i] in "'\""):
        raise _Unparseable


def _split_statements(text: str) -> list[list[_Token]]:
    statements: list[list[_Token]] = [[]]
    i, n = 0, len(text)
    while i < n:
        char = text[i]
        if char in _PG_SPACE:
            i += 1
        elif char == ";":
            statements.append([])
            i += 1
        elif text.startswith("--", i):
            i = _line_comment_end(text, i)
        elif text.startswith("/*", i):
            end = _block_comment_end(text, i)
            if end is None:
                raise _Unparseable
            i = end
        elif char in "'\"":
            end = _doubled_quote_end(text, i, char)
            if end is None:
                raise _Unparseable
            statements[-1].append((_LITERAL if char == "'" else _QIDENT, text[i + 1 : end - 1]))
            i = end
        elif char == "$":
            if _follows_identifier_char(text, i):
                raise _Unparseable
            if i + 1 < n and text[i + 1].isascii() and text[i + 1].isdigit():
                end = _run_end(text, i + 1, lambda c: c.isascii() and c.isdigit())
                _refuse_identifier_or_quote_at(text, end)
                statements[-1].append((_LITERAL, text[i:end]))
                i = end
                continue
            end = _dollar_quote_end(text, i)
            if end is None:
                statements[-1].append((_PUNCT, char))
                i += 1
            else:
                statements[-1].append((_LITERAL, text[i:end]))
                i = end
        elif char.isascii() and char.isdigit():
            end = _run_end(text, i, _is_number_char)
            _refuse_identifier_or_quote_at(text, end)
            statements[-1].append((_LITERAL, text[i:end]))
            i = end
        elif _is_identifier_char(char):
            end = _run_end(text, i, _is_identifier_char)
            word = text[i:end].upper()
            if word == "E" and text.startswith("'", end):
                if _follows_identifier_char(text, i):
                    raise _Unparseable
                quote_end = _e_string_end(text, end)
                if quote_end is None:
                    raise _Unparseable
                _refuse_e_string_continuation(text, quote_end)
                statements[-1].append((_LITERAL, text[end + 1 : quote_end - 1]))
                i = quote_end
            else:
                statements[-1].append((_WORD, word))
                i = end
        else:
            statements[-1].append((_PUNCT, char))
            i += 1
    return [statement for statement in statements if statement]


def _leading_keyword(text: str) -> str:
    i, n = 0, len(text)
    while i < n:
        if text[i] in _PG_SPACE or text[i] == ";":
            i += 1
        elif text.startswith("--", i):
            i = _line_comment_end(text, i)
        elif text.startswith("/*", i):
            end = _block_comment_end(text, i)
            if end is None:
                return ""
            i = end
        else:
            break
    end = _run_end(text, i, lambda c: c.isascii() and c.isalpha())
    return text[i:end].upper()


def _is_name_list(tokens: list[_Token]) -> bool:
    expect_name = True
    qualified = False
    for token in tokens:
        if expect_name:
            if token[0] not in (_WORD, _QIDENT):
                return False
            expect_name = False
        elif token == (_PUNCT, ".") and not qualified:
            expect_name, qualified = True, True
        elif token == (_PUNCT, ","):
            expect_name, qualified = True, False
        else:
            return False
    return not expect_name


def _is_set_constraints(tokens: list[_Token]) -> bool:
    if len(tokens) < 4 or tokens[1] != (_WORD, "CONSTRAINTS"):
        return False
    if tokens[-1] not in ((_WORD, "IMMEDIATE"), (_WORD, "DEFERRED")):
        return False
    names = tokens[2:-1]
    return names == [(_WORD, "ALL")] or _is_name_list(names)


def _has_as_at_depth_zero(tokens: list[_Token]) -> bool:
    depth = 0
    for token in tokens:
        if token == (_PUNCT, "("):
            depth += 1
        elif token == (_PUNCT, ")"):
            depth -= 1
            if depth < 0:
                return True
        elif depth == 0 and token == (_WORD, "AS"):
            return True
    return False


def _create_is_schema_ddl(tokens: list[_Token], words: list[str | None]) -> bool:
    if words[1] == "OR":
        return words[2] == "REPLACE" and words[3] in _CREATE_OR_REPLACE_OBJECTS
    if words[1] in _CREATE_OBJECTS:
        return True
    if words[1] == "UNIQUE":
        return words[2] == "INDEX"
    if words[1] == "CONSTRAINT":
        return words[2] == "TRIGGER"
    position = 1
    scoped = words[position] in ("GLOBAL", "LOCAL")
    if scoped:
        position += 1
    unlogged = words[position] == "UNLOGGED"
    if unlogged or words[position] in ("TEMP", "TEMPORARY"):
        position += 1
    if words[position] == "TABLE":
        return not _has_as_at_depth_zero(tokens[position + 1 :])
    if scoped or unlogged:
        return False
    if words[position] == "RECURSIVE":
        position += 1
    return words[position] == "VIEW"


def _statement_is_schema_ddl(tokens: list[_Token]) -> bool:
    words = [value if kind == _WORD else None for kind, value in tokens] + [None] * 3
    head = words[0]
    if head in _ANY_OBJECT_KEYWORDS:
        return True
    if head == "COMMENT":
        return words[1] == "ON"
    if head == "CREATE":
        return _create_is_schema_ddl(tokens, words)
    if head == "SET":
        return _is_set_constraints(tokens)
    return False


def is_schema_ddl(text: str) -> bool:
    """Return True only when every statement in ``text`` is on the closed DDL allowlist.

    Fails closed (returns False) on any row-touching verb, CTAS, ``DO`` block,
    ``TRUNCATE``, ``COPY``, ``WITH``, malformed quoting, or lexer ambiguity.
    """

    if _leading_keyword(text) not in _LEADING_DDL_KEYWORDS:
        return False
    try:
        statements = _split_statements(text)
    except _Unparseable:
        return False
    return bool(statements) and all(_statement_is_schema_ddl(s) for s in statements)


def _statement_prefix(text: str) -> str:
    collapsed = " ".join((text or "").split())
    match = _TAIL_CLAUSE_RE.search(collapsed)
    if match is None:
        return collapsed[:_STATEMENT_PREFIX_LENGTH]
    verb = collapsed.split(" ", 1)[0]
    return f"{verb} ... {collapsed[match.start() :]}"[:_STATEMENT_PREFIX_LENGTH]


def _reason_prefix(reason: str) -> str:
    return " ".join((reason or "").split())[:_STATEMENT_PREFIX_LENGTH]


def _role_of(connection: Any) -> str:
    try:
        settings_dict = getattr(connection, "settings_dict", None)
        if isinstance(settings_dict, Mapping):
            return str(settings_dict.get("USER") or "-")
        user = getattr(connection, "user", None)
        return str(user or "-")
    except Exception:
        return "-"


def _normalized_roots(roots: Iterable[str]) -> tuple[str, ...]:
    normalized: list[str] = []
    for root in roots:
        if not root:
            continue
        abs_root = os.path.abspath(root)
        if not abs_root.endswith(os.sep):
            abs_root += os.sep
        normalized.append(abs_root)
    return tuple(normalized)


def _emitting_sites(
    *,
    application_roots: tuple[str, ...] = (),
    skip_path_fragments: tuple[str, ...] = DEFAULT_SKIP_PATH_FRAGMENTS,
    widened_path_fragments: tuple[str, ...] = DEFAULT_WIDENED_PATH_FRAGMENTS,
    skip_modules: frozenset[str] = frozenset(),
) -> tuple[str, str]:
    frame: FrameType | None = sys._getframe(1)
    framework = ""
    while frame is not None:
        filename = frame.f_code.co_filename
        module = frame.f_globals.get("__name__", "?")
        if module != _SELF_MODULE and module not in skip_modules:
            rendered = f"{module}.{frame.f_code.co_qualname}:{frame.f_lineno}"
            if not framework and any(fragment in filename for fragment in widened_path_fragments):
                framework = rendered
            in_app = (
                any(filename.startswith(root) for root in application_roots)
                if application_roots
                else True
            )
            if in_app and not any(fragment in filename for fragment in skip_path_fragments):
                return rendered, framework
        frame = frame.f_back
    return SITE_UNRESOLVED, framework


class _Finding(NamedTuple):
    site: str
    framework: str
    tables: tuple[str, ...]


@dataclass(frozen=True)
class TripwireConfig:
    """Configuration for :class:`ReadTripwire`."""

    rls_tables: Mapping[str, str] | Iterable[str]
    guc_name: str = "app.tenant_id"
    policy: str | Callable[[], str] = POLICY_LOG
    adjudicated_suppressions: (
        Mapping[tuple[str, str], str] | Callable[[], Mapping[tuple[str, str], str]]
    ) = field(default_factory=dict)
    prebind_bootstrap_tables: frozenset[str] = frozenset()
    match_unquoted: bool = True
    is_bound: Callable[[Any], bool] | None = None
    divergence_probe: Callable[[str], tuple[str, str] | None] | None = None
    prebind_sentinel_lookup: Callable[[Any], object | None] | None = None
    is_migrator_alias: Callable[[str], bool] | None = None
    application_roots: tuple[str, ...] = ()
    skip_path_fragments: tuple[str, ...] = DEFAULT_SKIP_PATH_FRAGMENTS
    widened_path_fragments: tuple[str, ...] = DEFAULT_WIDENED_PATH_FRAGMENTS
    skip_modules: frozenset[str] = frozenset()


class ReadTripwire:
    """DB-API / Django ``execute_wrapper`` catching unbound RLS-table SQL."""

    def __init__(
        self,
        config: TripwireConfig,
        *,
        bind_tracker: ConnectionBindTracker | None = None,
        tripwire_logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.declared_tables: dict[str, str] = _normalize_rls_tables(config.rls_tables)
        self.bind_tracker = bind_tracker or ConnectionBindTracker()
        self._logger = tripwire_logger or logger
        self._app_roots = _normalized_roots(config.application_roots)
        self._self_bind_re = re.compile(
            rf"\bset_config\s*\(\s*'{re.escape(config.guc_name)}'\s*,\s*"
            r"(?:%(?:\(\w+\))?s|\$\d+)\s*,",
            re.IGNORECASE,
        )
        self._reports: list[str] = []
        self._reported_sites: set[tuple[str, str, str, str]] = set()
        self._suppressed: list[str] = []
        self._suppressed_keys: set[tuple[str, str, str, str]] = set()
        self._divergences: list[str] = []
        self._divergence_keys: set[tuple[str, str, str, str]] = set()
        self._exempted_connection_keys: set[tuple[int, str]] = set()
        self._spent_prebind_records: dict[int, object] = {}

    def current_policy(self) -> TripwirePolicy:
        raw = self.config.policy() if callable(self.config.policy) else self.config.policy
        return parse_tripwire_policy(raw)

    def current_suppressions(self) -> Mapping[tuple[str, str], str]:
        raw = self.config.adjudicated_suppressions
        return raw() if callable(raw) else raw

    def validate_adjudicated_suppressions(self) -> list[str]:
        """Return validation problems for blank reasons or undeclared tables."""

        problems: list[str] = []
        for (alias, table), reason in self.current_suppressions().items():
            if not str(reason or "").strip():
                problems.append(
                    f"adjudication for ({alias}, {table}) carries no written reason"
                )
            if table not in self.declared_tables:
                problems.append(
                    f"adjudication for ({alias}, {table}) names a table not in rls_tables"
                )
        return problems

    @property
    def reports(self) -> list[str]:
        return list(self._reports)

    @property
    def suppressions(self) -> list[str]:
        return list(self._suppressed)

    @property
    def divergences(self) -> list[str]:
        return list(self._divergences)

    def reset_reports(self) -> None:
        """Clear all in-memory sinks and per-process throttles (tests only)."""

        self._reports.clear()
        self._reported_sites.clear()
        self._suppressed.clear()
        self._suppressed_keys.clear()
        self._divergences.clear()
        self._divergence_keys.clear()
        self._exempted_connection_keys.clear()
        self._spent_prebind_records.clear()

    def note_new_connection(self, connection: Any) -> None:
        """Clear any stale bind record when a new physical connection opens."""

        self.bind_tracker.clear(connection)
        self._spent_prebind_records.pop(id(connection), None)

    def touched_tables(self, text: str) -> list[str]:
        found = {t for t in _QUOTED_IDENTIFIER.findall(text) if t in self.declared_tables}
        if self.config.match_unquoted:
            for ident in _BARE_IDENTIFIER.findall(text):
                if ident in self.declared_tables:
                    found.add(ident)
                else:
                    lowered = ident.lower()
                    if lowered in self.declared_tables:
                        found.add(lowered)
        return sorted(found)

    def _connection_is_bound(self, connection: Any) -> bool:
        if self.config.is_bound is not None:
            return bool(self.config.is_bound(connection))
        return self.bind_tracker.is_live(connection)

    def _passes_prebind_sentinel(self, connection: Any, text: str) -> bool:
        if not bool(getattr(connection, "in_atomic_block", False)):
            return False
        if self.config.prebind_sentinel_lookup is None:
            return False
        record = self.config.prebind_sentinel_lookup(connection)
        if record is None:
            return False
        touched = set(self.touched_tables(text))
        if not touched:
            return False
        conn_key = id(connection)
        if self._spent_prebind_records.get(conn_key) is record:
            return False
        self._spent_prebind_records[conn_key] = record
        return (
            _PLAIN_SELECT_RE.match(text) is not None
            and _LOCKING_CLAUSE_RE.search(text) is None
            and touched <= self.config.prebind_bootstrap_tables
        )

    def _probe_divergence(self, alias: str) -> tuple[str, str] | None:
        if self.config.divergence_probe is None:
            return None
        try:
            result = self.config.divergence_probe(alias)
        except Exception:
            return None
        if result is None:
            return None
        bound_alias, bound_tenant = result
        if not bound_alias or bound_alias == alias or not bound_tenant:
            return None
        return str(bound_alias), str(bound_tenant)

    def _report(
        self,
        text: str,
        alias: str,
        *,
        in_atomic_block: bool,
        role: str = "-",
    ) -> _Finding | None:
        touched = self.touched_tables(text)
        if not touched:
            return None
        if is_schema_ddl(text):
            return None

        site, framework = _emitting_sites(
            application_roots=self._app_roots,
            skip_path_fragments=self.config.skip_path_fragments,
            widened_path_fragments=self.config.widened_path_fragments,
            skip_modules=self.config.skip_modules,
        )
        suppressions = self.current_suppressions()
        divergence = self._probe_divergence(alias)

        refusable: list[str] = []
        for table in touched:
            key = (alias, table, site, framework)
            if (alias, table) in suppressions:
                if key not in self._suppressed_keys:
                    self._suppressed_keys.add(key)
                    suppressed_message = (
                        f"{ADJUDICATED_SUPPRESSION_MARKER} alias={alias} "
                        f"table={table} class={self.declared_tables[table]} "
                        f"site={site} framework={framework or '-'} "
                        f"reason={_reason_prefix(suppressions[(alias, table)])}"
                    )
                    self._suppressed.append(suppressed_message)
                    self._logger.warning(suppressed_message)
                continue

            if divergence is not None:
                bound_alias, bound_tenant = divergence
                refusable.append(
                    f"table={table} class={self.declared_tables[table]} "
                    f"bound_alias={bound_alias}"
                )
                divergence_key = (alias, table, bound_alias, site)
                if divergence_key not in self._divergence_keys:
                    self._divergence_keys.add(divergence_key)
                    divergence_message = (
                        f"{ALIAS_DIVERGENCE_MARKER} exec_alias={alias} "
                        f"role={role} bound_alias={bound_alias} tenant={bound_tenant} "
                        f"table={table} site={site} stmt={_statement_prefix(text)}"
                    )
                    self._divergences.append(divergence_message)
                    self._logger.warning(divergence_message)
                continue

            refusable.append(f"table={table} class={self.declared_tables[table]}")
            if key in self._reported_sites:
                continue
            self._reported_sites.add(key)
            txn = "open" if in_atomic_block else "autocommit"
            message = (
                f"{UNBOUND_READ_MARKER} alias={alias} table={table} "
                f"class={self.declared_tables[table]} txn={txn} "
                f"site={site} framework={framework or '-'} "
                f"stmt={_statement_prefix(text)}"
            )
            self._reports.append(message)
            self._logger.warning(message)

        if not refusable:
            return None
        return _Finding(site=site, framework=framework, tables=tuple(refusable))

    def _refusal_message(self, finding: _Finding, *, alias: str, in_atomic_block: bool) -> str:
        txn = "open" if in_atomic_block else "autocommit"
        return (
            f"tenant-scoped statement refused (policy=refuse): "
            f"alias={alias} txn={txn} {' '.join(finding.tables)} "
            f"site={finding.site} framework={finding.framework or '-'}. "
            f"{self.config.guc_name} is not bound on this connection, so under "
            "fail-closed RLS this statement would silently see zero rows."
        )

    def __call__(
        self,
        execute: Callable[..., Any],
        sql: Any,
        params: Any,
        many: bool,
        context: Mapping[str, Any],
    ) -> Any:
        connection = context["connection"]
        if self._connection_is_bound(connection):
            return execute(sql, params, many, context)

        text = sql if isinstance(sql, str) else str(sql)
        if self._passes_prebind_sentinel(connection, text):
            return execute(sql, params, many, context)

        alias = str(getattr(connection, "alias", "default"))
        in_atomic_block = bool(getattr(connection, "in_atomic_block", False))
        role = _role_of(connection)
        finding = self._report(text, alias, in_atomic_block=in_atomic_block, role=role)

        if (
            finding is not None
            and self.current_policy() == POLICY_REFUSE
            and not self._self_bind_re.search(text)
            and not _statement_is_exempt_harness_flush(text)
        ):
            raise UnboundTenantReadError(
                self._refusal_message(finding, alias=alias, in_atomic_block=in_atomic_block)
            )
        return execute(sql, params, many, context)

    def install_on_connection(self, connection: Any) -> bool:
        """Attach this tripwire to ``connection`` at most once.

        Returns True when attached, False when skipped (``allow`` policy or
        exempted migrator connection).
        """

        policy = self.current_policy()
        if policy == POLICY_ALLOW:
            return False

        alias = str(getattr(connection, "alias", "default"))
        if self.config.is_migrator_alias is not None and self.config.is_migrator_alias(alias):
            self.uninstall_on_connection(connection)
            key = (os.getpid(), alias)
            if key not in self._exempted_connection_keys:
                self._exempted_connection_keys.add(key)
                self._logger.warning(
                    "%s alias=%s pid=%s policy=%s",
                    MIGRATOR_EXEMPTION_MARKER,
                    alias,
                    key[0],
                    policy,
                )
            return False

        for wrapper in connection.execute_wrappers:
            if wrapper is self:
                self.note_new_connection(connection)
                return True
        self.note_new_connection(connection)
        connection.execute_wrappers.append(self)
        return True

    def uninstall_on_connection(self, connection: Any) -> None:
        """Remove this tripwire from ``connection.execute_wrappers``."""

        connection.execute_wrappers[:] = [
            w for w in connection.execute_wrappers if w is not self
        ]

    def install_django_signal(
        self, *, dispatch_uid: str = "pg_rls_shield.read_tripwire.install"
    ) -> None:
        """Connect to Django's ``connection_created`` signal (requires ``[django]``)."""

        from django.db.backends.signals import connection_created

        def _on_connection_created(sender: Any, connection: Any, **kwargs: Any) -> None:
            self.install_on_connection(connection)

        connection_created.connect(_on_connection_created, dispatch_uid=dispatch_uid)
