"""Offline CLI tests for pg_rls_shield.cli."""

from __future__ import annotations

import json
from pathlib import Path

from pg_rls_shield.cli import main


def _write(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_cli_atomic_using_write_baseline_and_gate(tmp_path: Path, capsys) -> None:
    _write(
        tmp_path,
        "app/svc.py",
        "from django.db import transaction\n\n@transaction.atomic\ndef f():\n    pass\n",
    )
    assert main(["atomic-using", str(tmp_path), "--search-path", "app"]) == 1

    baseline = tmp_path / "baseline.json"
    assert (
        main(
            [
                "atomic-using",
                str(tmp_path),
                "--search-path",
                "app",
                "--write-baseline",
                str(baseline),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        main(
            [
                "atomic-using",
                str(tmp_path),
                "--search-path",
                "app",
                "--baseline",
                str(baseline),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True


def test_cli_bare_connection_and_vacuous_allowlist(tmp_path: Path, capsys) -> None:
    _write(tmp_path, "app/clean.py", "from django.db import connections\n")
    allowlist = tmp_path / "allowlist.json"
    allowlist.write_text(json.dumps({"app/clean.py": "legacy raw probe"}), encoding="utf-8")

    assert (
        main(
            [
                "bare-connection",
                str(tmp_path),
                "--search-path",
                "app",
                "--allowlist",
                str(allowlist),
                "--fail-on-vacuous",
                "--json",
            ]
        )
        == 1
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["vacuous_allowlist_entries"] == ["app/clean.py"]


def test_cli_task_census(tmp_path: Path, capsys) -> None:
    _write(
        tmp_path,
        "billing/tasks.py",
        "from celery import shared_task\n"
        "from tenancy import bind_tenant_database\n\n"
        "@shared_task\n"
        "def sync_invoices(tid):\n"
        "    with bind_tenant_database(tid):\n"
        "        pass\n",
    )
    code = main(["task-census", str(tmp_path), "--fail-on-unbound", "--json"])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_tasks"] == 1
    assert payload["alias_bound_missing_guc_count"] == 1


def test_cli_check_sql_and_check_migration(tmp_path: Path, capsys) -> None:
    assert (
        main(
            [
                "check-sql",
                "--tables",
                "billing_invoice",
                "--policy",
                "refuse",
                "--sql",
                'SELECT * FROM "billing_invoice" WHERE status = \'open\'',
                "--json",
            ]
        )
        == 1
    )
    sql_payload = json.loads(capsys.readouterr().out)
    assert sql_payload["refused"] is True
    assert sql_payload["executed"] is False

    assert (
        main(
            [
                "check-sql",
                "--tables",
                "billing_invoice",
                "--policy",
                "refuse",
                "--sql",
                'ALTER TABLE "billing_invoice" ADD COLUMN "note" text NULL',
                "--json",
            ]
        )
        == 0
    )
    ddl_payload = json.loads(capsys.readouterr().out)
    assert ddl_payload["is_schema_ddl"] is True
    assert ddl_payload["executed"] is True

    facts_file = tmp_path / "facts.json"
    facts_file.write_text(
        json.dumps(
            {
                "alias": "default",
                "alias_is_declared": True,
                "session_user": "app_runtime",
                "current_user": "app_runtime",
                "database": "prod",
                "gucs": {
                    "lock_timeout": {
                        "raw_value": "5s",
                        "effective_source": "session",
                        "role_setting_source": None,
                    },
                    "statement_timeout": {
                        "raw_value": "0",
                        "effective_source": "default",
                        "role_setting_source": None,
                    },
                },
                "declared_table_owners": {"billing_invoice": "app_owner"},
            }
        ),
        encoding="utf-8",
    )
    code = main(
        [
            "check-migration",
            "--facts",
            str(facts_file),
            "--migrator-role",
            "app_migrator",
            "--app-role",
            "app_runtime",
            "--expected-current-user",
            "app_owner",
            "--json",
        ]
    )
    assert code == 1
    mig_payload = json.loads(capsys.readouterr().out)
    assert mig_payload["ok"] is False
    assert len(mig_payload["reasons"]) >= 4
