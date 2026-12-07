"""Tests for the four extended AST migration and tenant-runtime routing gates."""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

from pg_rls_shield.multi_db_ast import (
    MultiDbConfig,
    gate_literal_default_alias,
    gate_runpython_model_import,
    gate_tenant_runtime_default_alias,
    gate_unbounded_backfill,
    parse_source,
    scan_tenant_runtime_default_alias_sites,
)


def _write(root: Path, rel: str, source: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source).lstrip("\n"), encoding="utf-8")
    return path


class TestRunPythonModelImportGate:
    def test_flags_direct_app_and_contrib_model_imports_in_runpython_migrations(
        self, tmp_path: Path
    ) -> None:
        _write(tmp_path, "app/billing/__init__.py", "")
        _write(
            tmp_path,
            "app/billing/migrations/0002_bad.py",
            """
            from django.db import migrations
            from billing.models import Invoice
            from django.contrib.auth.models import User

            def forwards(apps, schema_editor):
                pass

            class Migration(migrations.Migration):
                operations = [migrations.RunPython(forwards)]
            """,
        )
        _write(
            tmp_path,
            "app/billing/migrations/0003_good.py",
            """
            from django.db import migrations

            def forwards(apps, schema_editor):
                Invoice = apps.get_model("billing", "Invoice")
                return Invoice

            class Migration(migrations.Migration):
                operations = [migrations.RunPython(forwards)]
            """,
        )
        # Non-RunPython migration is ignored by this gate.
        _write(
            tmp_path,
            "app/billing/migrations/0001_initial.py",
            """
            from django.db import migrations
            from billing.models import Invoice

            class Migration(migrations.Migration):
                operations = []
            """,
        )

        result = gate_runpython_model_import(tmp_path, config=MultiDbConfig(search_paths=("app",)))
        assert not result.ok
        assert result.scanned_files == 3
        assert len(result.findings) == 2
        assert all(f.path == "app/billing/migrations/0002_bad.py" for f in result.findings)


class TestUnboundedBackfillGate:
    def test_refuses_to_pass_blind_without_base_or_added_files(self, tmp_path: Path) -> None:
        result = gate_unbounded_backfill(tmp_path)
        assert not result.ok
        assert "refuses to pass blind" in result.findings[0].message

    def test_flags_unbounded_loops_comprehensions_and_bulk_writes_while_allowing_bounded(
        self, tmp_path: Path
    ) -> None:
        _write(
            tmp_path,
            "app/billing/migrations/0004_backfill.py",
            """
            from django.db import migrations

            def forwards(apps, schema_editor):
                Invoice = apps.get_model("billing", "Invoice")
                for row in Invoice.objects.all():
                    pass
                ids = [row.id for row in Invoice.objects.filter(open=True)]
                Invoice.objects.filter(open=True).update(migrated=True)

                # Bounded forms must pass cleanly:
                for row in Invoice.objects.all().iterator(chunk_size=500):
                    pass
                for row in Invoice.objects.all()[:1000]:
                    pass
                Invoice.objects.bulk_update([], ["migrated"], batch_size=500)

            class Migration(migrations.Migration):
                operations = [migrations.RunPython(forwards)]
            """,
        )

        result = gate_unbounded_backfill(
            tmp_path,
            added_files=["app/billing/migrations/0004_backfill.py"],
        )
        assert not result.ok
        assert len(result.findings) == 3
        assert [f.line for f in result.findings] == [5, 7, 8]


class TestLiteralDefaultAliasGate:
    def test_refuses_blind_without_base_and_catches_all_five_alias_shapes(
        self, tmp_path: Path
    ) -> None:
        blind = gate_literal_default_alias(tmp_path)
        assert not blind.ok
        assert "refuses to pass blind" in blind.findings[0].message

        _write(
            tmp_path,
            "app/orders/service.py",
            """
            from django.db import DEFAULT_DB_ALIAS, connections, transaction

            def run(order, qs):
                mode = order.kind or "default"  # non-alias expression => allowed
                with transaction.atomic(using="default"):
                    pass
                alias = order._state.db or "default"
                conn = connections["default"]
                qs.using("default")
                with transaction.atomic("default"):
                    pass
                with transaction.atomic(using=DEFAULT_DB_ALIAS):
                    pass
                return mode, alias, conn
            """,
        )

        # Scope strictly to lines 4..12; line 4 is not an alias expression, line 12 uses constant.
        res = gate_literal_default_alias(
            tmp_path,
            changed_lines={"app/orders/service.py": range(4, 13)},
            allowlist={"app/orders/service.py:10": "contract allows positional test"},
        )
        assert not res.ok
        assert [f.line for f in res.findings] == [5, 7, 8, 9]

    def test_git_diff_scoping_ignores_untouched_legacy_lines(self, tmp_path: Path) -> None:
        def _git(*args: str) -> None:
            subprocess.run(
                ["git", *args],
                cwd=tmp_path,
                check=True,
                capture_output=True,
                text=True,
            )

        _git("init")
        _git("config", "user.email", "test@example.com")
        _git("config", "user.name", "Test")
        _write(
            tmp_path,
            "app/legacy.py",
            """
            from django.db import transaction

            def old():
                with transaction.atomic(using="default"):
                    pass
            """,
        )
        _git("add", ".")
        _git("commit", "-m", "base")

        # Author a clean new function without touching line 4.
        _write(
            tmp_path,
            "app/legacy.py",
            """
            from django.db import DEFAULT_DB_ALIAS, transaction

            def old():
                with transaction.atomic(using="default"):
                    pass

            def new():
                with transaction.atomic(using=DEFAULT_DB_ALIAS):
                    pass
            """,
        )
        res = gate_literal_default_alias(
            tmp_path,
            base="HEAD",
            config=MultiDbConfig(search_paths=("app",)),
        )
        assert res.ok, res.findings


class TestTenantRuntimeDefaultAliasGate:
    def test_whole_tree_rejects_both_literal_and_constant_and_anchors_survive_line_drift(
        self, tmp_path: Path
    ) -> None:
        _write(
            tmp_path,
            "app/billing/service.py",
            """
            from django.db import DEFAULT_DB_ALIAS as DEF, connections, transaction

            def charge(alias_fn, qs):
                with transaction.atomic(using=alias_fn()):
                    pass
                with transaction.atomic(using=DEF):
                    pass
                qs.using("default")
                return connections[DEF]
            """,
        )
        _write(
            tmp_path,
            "app/billing/tests/test_service.py",
            """
            from django.db import DEFAULT_DB_ALIAS, transaction

            def test_ok():
                with transaction.atomic(using=DEFAULT_DB_ALIAS):
                    pass
            """,
        )
        cfg = MultiDbConfig(search_paths=("app",))

        initial = gate_tenant_runtime_default_alias(tmp_path, config=cfg)
        assert not initial.ok
        assert initial.scanned_files == 1  # test file excluded
        assert len(initial.findings) == 3

        tree = parse_source(tmp_path / "app/billing/service.py")
        assert tree is not None
        sites = scan_tenant_runtime_default_alias_sites(tree)
        identities = [site.identity("app/billing/service.py") for site in sites]
        assert len(identities) == 3

        # Insert comments/blank lines above charge() to shift line numbers; anchors stay identical.
        _write(
            tmp_path,
            "app/billing/service.py",
            """
            # Leading comment shifting every line number down by 3.


            from django.db import DEFAULT_DB_ALIAS as DEF, connections, transaction

            def charge(alias_fn, qs):
                with transaction.atomic(using=alias_fn()):
                    pass
                with transaction.atomic(using=DEF):
                    pass
                qs.using("default")
                return connections[DEF]
            """,
        )
        with_exceptions = gate_tenant_runtime_default_alias(
            tmp_path,
            exceptions={
                identities[0]: "reviewed shared control-plane lookup",
                identities[1]: "reviewed shared directory lookup",
            },
            baseline={identities[2]: "pre-existing debt slated for removal"},
            config=cfg,
        )
        assert with_exceptions.ok, with_exceptions.findings

        # Blank reason fails closed.
        blank_reason = gate_tenant_runtime_default_alias(
            tmp_path,
            exceptions={identities[0]: "   "},
            config=cfg,
        )
        assert not blank_reason.ok
        assert any("no written reason" in f.message for f in blank_reason.findings)
