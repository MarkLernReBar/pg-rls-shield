"""Offline unit tests for pg_rls_shield.multi_db_ast."""

from __future__ import annotations

from pathlib import Path

import pytest

from pg_rls_shield.multi_db_ast import (
    MultiDbConfig,
    MultiDbSafetyError,
    gate_atomic_using,
    gate_bare_connection,
    render_gate_report,
    run_multi_db_gates,
    scan_atomic_using,
    write_atomic_using_baseline,
)


def _write(root: Path, rel: str, source: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Gate 1: atomic-using
# ---------------------------------------------------------------------------


def test_atomic_using_catches_call_and_bare_decorators_without_using(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "app/orders/services.py",
        "from django.db import transaction\n\n"
        "@transaction.atomic\n"
        "def create_order():\n"
        "    with transaction.atomic():\n"
        "        pass\n\n"
        "@transaction.atomic\n"
        "async def async_order():\n"
        "    pass\n\n"
        "@transaction.atomic\n"
        "class OrderBatch:\n"
        "    pass\n",
    )
    observed = scan_atomic_using(tmp_path, config=MultiDbConfig(search_paths=("app",)))
    assert observed["app/orders/services.py"]["count"] == 4

    result = gate_atomic_using(tmp_path, config=MultiDbConfig(search_paths=("app",)))
    assert not result.ok
    assert result.findings[0].path == "app/orders/services.py"
    assert "baseline allows 0" in result.findings[0].message


def test_atomic_using_catches_direct_and_aliased_django_imports(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "app/orders/direct.py",
        "from django.db.transaction import atomic\n"
        "from django.db import transaction as tx\n\n"
        "@atomic\n"
        "def a():\n"
        "    with tx.atomic():\n"
        "        pass\n",
    )
    observed = scan_atomic_using(tmp_path, config=MultiDbConfig(search_paths=("app",)))
    assert observed["app/orders/direct.py"]["count"] == 2


def test_atomic_using_ignores_explicit_using_and_unrelated_atomic(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "app/orders/clean.py",
        "from django.db import transaction\n"
        "import other_lib\n\n"
        "@transaction.atomic(using='tenant_shard')\n"
        "def a():\n"
        "    with transaction.atomic(using='tenant_shard'):\n"
        "        pass\n\n"
        "@other_lib.atomic\n"
        "def b():\n"
        "    pass\n\n"
        "@atomic\n"
        "def c():\n"
        "    pass\n",
    )
    assert scan_atomic_using(tmp_path, config=MultiDbConfig(search_paths=("app",))) == {}


def test_parenthesized_decorator_counted_exactly_once(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "app/orders/services.py",
        "from django.db import transaction\n\n"
        "@transaction.atomic()\n"
        "def a():\n"
        "    pass\n",
    )
    observed = scan_atomic_using(tmp_path, config=MultiDbConfig(search_paths=("app",)))
    assert observed["app/orders/services.py"]["count"] == 1


def test_atomic_using_baseline_ratchet_semantics(tmp_path: Path) -> None:
    cfg = MultiDbConfig(search_paths=("app",))
    baseline = tmp_path / "atomic_baseline.json"
    _write(
        tmp_path,
        "app/orders/services.py",
        "from django.db import transaction\n\n"
        "def a():\n    with transaction.atomic():\n        pass\n",
    )
    write_atomic_using_baseline(tmp_path, baseline, config=cfg)
    assert gate_atomic_using(tmp_path, baseline_path=baseline, config=cfg).ok

    # Line drift alone passes.
    _write(
        tmp_path,
        "app/orders/services.py",
        "from django.db import transaction\n\n\n# shifted lines\n\n"
        "def a():\n    with transaction.atomic():\n        pass\n",
    )
    assert gate_atomic_using(tmp_path, baseline_path=baseline, config=cfg).ok

    # Adding a bare @transaction.atomic over baseline fails.
    _write(
        tmp_path,
        "app/orders/services.py",
        "from django.db import transaction\n\n"
        "@transaction.atomic\ndef a():\n    with transaction.atomic():\n        pass\n",
    )
    res = gate_atomic_using(tmp_path, baseline_path=baseline, config=cfg)
    assert not res.ok
    assert "baseline allows 1" in res.findings[0].message

    # Removing a site still passes so debt only shrinks.
    _write(
        tmp_path,
        "app/orders/services.py",
        "from django.db import transaction\n\n"
        "def a():\n    with transaction.atomic(using='t'):\n        pass\n",
    )
    assert gate_atomic_using(tmp_path, baseline_path=baseline, config=cfg).ok


def test_missing_baseline_raises_error_instead_of_passing(tmp_path: Path) -> None:
    with pytest.raises(MultiDbSafetyError, match="missing atomic-using baseline"):
        gate_atomic_using(tmp_path, baseline_path=tmp_path / "does_not_exist.json")


# ---------------------------------------------------------------------------
# Gate 2: bare-connection with mandatory reasons and vacuous-allowlist detection
# ---------------------------------------------------------------------------


def test_bare_connection_catches_import_and_attribute_access(tmp_path: Path) -> None:
    _write(tmp_path, "app/orders/raw.py", "from django.db import connection\n")
    _write(
        tmp_path,
        "app/orders/attr.py",
        "import django.db\n\ndef probe():\n    return django.db.connection.cursor()\n",
    )
    _write(
        tmp_path,
        "app/orders/clean.py",
        "from django.db import connections\n\ndef ok():\n    return connections['shard_a']\n",
    )
    result = gate_bare_connection(tmp_path, config=MultiDbConfig(search_paths=("app",)))
    assert not result.ok
    assert sorted(f.path for f in result.findings) == ["app/orders/attr.py", "app/orders/raw.py"]


def test_bare_connection_allowlist_requires_non_empty_reason(tmp_path: Path) -> None:
    _write(tmp_path, "app/orders/raw.py", "from django.db import connection\n")
    cfg = MultiDbConfig(search_paths=("app",))

    # Good reason passes and prints [live] + reason in note.
    ok_res = gate_bare_connection(
        tmp_path,
        allowlist={"app/orders/raw.py": "health check against shared primary only"},
        config=cfg,
    )
    assert ok_res.ok
    assert "[live] app/orders/raw.py" in ok_res.note
    assert "health check against shared primary only" in ok_res.note
    assert ok_res.vacuous_allowlist_entries == ()

    # Blank reason fails with missing-reason finding.
    blank_res = gate_bare_connection(
        tmp_path, allowlist={"app/orders/raw.py": "  \n"}, config=cfg
    )
    assert not blank_res.ok
    assert len(blank_res.findings) == 1
    assert blank_res.findings[0].line == 0
    assert "no reason" in blank_res.findings[0].message

    # Reasonless iterable fails closed.
    iter_res = gate_bare_connection(tmp_path, allowlist=("app/orders/raw.py",), config=cfg)
    assert not iter_res.ok
    assert "no reason" in iter_res.findings[0].message


def test_vacuous_allowlist_entry_is_detected_and_optionally_fails(tmp_path: Path) -> None:
    _write(tmp_path, "app/orders/clean.py", "from django.db import connections\n")
    cfg = MultiDbConfig(search_paths=("app",))

    soft = gate_bare_connection(
        tmp_path,
        allowlist={"app/orders/clean.py": "legacy raw SQL migrated to connections[alias]"},
        config=cfg,
    )
    assert soft.ok
    assert soft.vacuous_allowlist_entries == ("app/orders/clean.py",)
    assert "[SUPPRESSED NOTHING] app/orders/clean.py" in soft.note
    assert "1 of 1 entry(ies) suppressed nothing" in soft.note

    strict = gate_bare_connection(
        tmp_path,
        allowlist={"app/orders/clean.py": "legacy raw SQL migrated to connections[alias]"},
        fail_on_vacuous=True,
        config=cfg,
    )
    assert not strict.ok
    assert "vacuous" in strict.findings[0].message


def test_path_exemption_counts_dropped_files_but_scans_routed_models_in_tests(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "app/orders/tests/test_x.py", "from django.db import connection\n")
    _write(tmp_path, "app/orders/migrations/0001_initial.py", "from django.db import connection\n")
    _write(tmp_path, "app/orders/tests/models.py", "from django.db import connection\n")
    _write(tmp_path, "app/accounts/tests/models.py", "from django.db import connection\n")

    cfg = MultiDbConfig(
        search_paths=("app",),
        pinned_app_labels=frozenset({"accounts"}),
    )
    result = gate_bare_connection(tmp_path, config=cfg)
    assert not result.ok
    # orders is routed, so app/orders/tests/models.py is scanned and flagged!
    # accounts is pinned, so app/accounts/tests/models.py stays exempt.
    assert [f.path for f in result.findings] == ["app/orders/tests/models.py"]
    assert result.exempted_by_path == 3
    assert "path exemption dropped 3 file(s)" in result.note
    assert "1 routed model path(s)" in result.note


def test_run_multi_db_gates_and_report_rendering(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "app/orders/bad.py",
        "from django.db import connection, transaction\n\n"
        "@transaction.atomic\ndef f():\n    pass\n",
    )
    results = run_multi_db_gates(tmp_path, config=MultiDbConfig(search_paths=("app",)))
    assert len(results) == 2
    assert all(not r.ok for r in results)
    rendered = render_gate_report(results)
    assert "[FAIL] atomic-using" in rendered
    assert "[FAIL] bare-connection" in rendered
