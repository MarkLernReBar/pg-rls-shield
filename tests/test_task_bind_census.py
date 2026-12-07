"""Offline unit tests for pg_rls_shield.task_bind_census."""

from __future__ import annotations

import textwrap
from pathlib import Path

from pg_rls_shield.task_bind_census import (
    CensusConfig,
    alias_bound_but_missing_guc_tasks,
    census_cache_stats,
    clear_census_cache,
    evaluate_task_census,
    run_task_bind_census,
    segmented_base_family,
    unbound_alias_tasks,
)


def _write(root: Path, rel: str, source: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return path


def test_separates_physical_alias_binding_from_rls_guc_binding(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "billing/tasks.py",
        """
        from celery import shared_task
        from tenancy import bind_tenant_database, tenant_database_unit

        @shared_task
        def alias_only_task(tenant_id):
            with bind_tenant_database(tenant_id):
                return 1

        @shared_task
        def full_guc_task(tenant_id):
            with tenant_database_unit(tenant_id):
                return 2

        @shared_task
        def completely_unbound_task():
            return 3
        """,
    )
    records = {r.func: r for r in run_task_bind_census(tmp_path)}

    assert records["alias_only_task"].can_bind_alias is True
    assert records["alias_only_task"].can_bind_guc is False
    assert records["alias_only_task"].binds_alias_but_not_guc is True

    assert records["full_guc_task"].can_bind_alias is True
    assert records["full_guc_task"].can_bind_guc is True
    assert records["full_guc_task"].binds_alias_but_not_guc is False

    assert records["completely_unbound_task"].can_bind_alias is False
    assert records["completely_unbound_task"].can_bind_guc is False

    assert [r.func for r in unbound_alias_tasks(tmp_path)] == ["completely_unbound_task"]
    assert [r.func for r in alias_bound_but_missing_guc_tasks(tmp_path)] == ["alias_only_task"]


def test_callee_internal_bind_does_not_credit_caller_but_decorator_and_with_do(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "billing/helpers.py",
        """
        from contextlib import contextmanager
        from tenancy import tenant_database_unit

        def helper_that_binds_internally(tenant_id):
            with tenant_database_unit(tenant_id):
                return True

        def hop_two(tenant_id):
            return helper_that_binds_internally(tenant_id)

        @contextmanager
        def entered_unit(tenant_id):
            with tenant_database_unit(tenant_id):
                yield

        def bound_decorator(fn):
            def wrapped(tenant_id):
                with tenant_database_unit(tenant_id):
                    return fn(tenant_id)
            return wrapped
        """,
    )
    _write(
        tmp_path,
        "billing/tasks.py",
        """
        from celery import shared_task
        from billing.helpers import bound_decorator, entered_unit, hop_two

        @shared_task
        def plain_callee_task(tenant_id):
            # Earlier statements would run unbound before hop_two binds.
            return hop_two(tenant_id)

        @shared_task
        @bound_decorator
        def decorated_task(tenant_id):
            return 1

        @shared_task
        def with_entered_task(tenant_id):
            with entered_unit(tenant_id):
                return 1

        @shared_task
        def bare_contextmanager_call_task(tenant_id):
            # Calling a @contextmanager without `with` builds and discards a generator.
            entered_unit(tenant_id)
            return 1
        """,
    )
    records = {r.func: r for r in run_task_bind_census(tmp_path)}
    assert records["plain_callee_task"].can_bind_alias is False
    assert records["plain_callee_task"].can_bind_guc is False
    assert records["decorated_task"].can_bind_alias is True
    assert records["decorated_task"].can_bind_guc is True
    assert records["with_entered_task"].can_bind_alias is True
    assert records["with_entered_task"].can_bind_guc is True
    assert records["bare_contextmanager_call_task"].can_bind_alias is False
    assert records["bare_contextmanager_call_task"].can_bind_guc is False


def test_direct_call_side_effect_binder_and_raw_guc_write_credit_task(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "billing/tasks.py",
        """
        from celery import shared_task
        from tenancy import bind_tenant_session, tenant_database_unit

        @shared_task
        def direct_session_bind_task(tenant_id):
            if not bind_tenant_session(tenant_id):
                return
            return 1

        @shared_task
        def bare_unit_not_entered_task(tenant_id):
            tenant_database_unit(tenant_id)
            return 1

        @shared_task
        def raw_sql_guc_task(cursor, tenant_id):
            cursor.execute("SELECT set_config('app.tenant_id', %s, true)", [tenant_id])
        """,
    )
    records = {r.func: r for r in run_task_bind_census(tmp_path)}
    assert records["direct_session_bind_task"].can_bind_guc is True
    assert records["bare_unit_not_entered_task"].can_bind_guc is False
    assert records["raw_sql_guc_task"].can_bind_guc is True


def test_orm_method_call_does_not_collide_with_unrelated_same_named_function(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "other/utils.py",
        """
        from tenancy import tenant_database_unit

        def create(tenant_id):
            with tenant_database_unit(tenant_id):
                pass
        """,
    )
    _write(
        tmp_path,
        "billing/tasks.py",
        """
        from celery import shared_task

        @shared_task
        def orm_create_task(Order):
            Order.objects.create(total=10)
        """,
    )
    records = {r.func: r for r in run_task_bind_census(tmp_path)}
    assert records["orm_create_task"].can_bind_alias is False
    assert records["orm_create_task"].can_bind_guc is False


def test_fixpoint_closure_finds_binder_six_hops_deep(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "billing/chain.py",
        """
        from tenancy import tenant_database_unit

        def h6(t):
            with tenant_database_unit(t):
                return True
        def h5(t): return h6(t)
        def h4(t): return h5(t)
        def h3(t): return h4(t)
        def h2(t): return h3(t)
        def h1(fn):
            def inner(t):
                h2(t)
                return fn(t)
            return inner
        """,
    )
    _write(
        tmp_path,
        "billing/tasks.py",
        """
        from celery import shared_task
        from billing.chain import h1

        @shared_task
        @h1
        def deep_bound_task(t):
            return 1
        """,
    )
    records = {r.func: r for r in run_task_bind_census(tmp_path)}
    assert records["deep_bound_task"].can_bind_guc is True


def test_segmented_base_subclasses_two_generations_deep_do_not_hold_guc(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "core/bases.py",
        """
        class TenantTask:
            pass

        class SegmentedTenantTask(TenantTask):
            pass

        class MidSegmentedTask(SegmentedTenantTask):
            pass

        class LeafSegmentedTask(MidSegmentedTask):
            pass
        """,
    )
    _write(
        tmp_path,
        "billing/tasks.py",
        """
        from celery import shared_task
        from core.bases import LeafSegmentedTask, TenantTask
        from tenancy import tenant_database_unit

        @shared_task(base=TenantTask, name="billing.holding")
        def holding_task():
            pass

        @shared_task(base=LeafSegmentedTask, name="billing.segmented_no_unit")
        def segmented_no_unit():
            pass

        @shared_task(base=LeafSegmentedTask, name="billing.segmented_with_unit")
        def segmented_with_unit(tenant_id):
            with tenant_database_unit(tenant_id):
                pass
        """,
    )
    family = segmented_base_family(tmp_path)
    assert {"SegmentedTenantTask", "MidSegmentedTask", "LeafSegmentedTask"} <= family

    records = {r.name: r for r in run_task_bind_census(tmp_path)}
    assert records["billing.holding"].base_holds_guc is True
    assert records["billing.holding"].can_bind_guc is True

    assert records["billing.segmented_no_unit"].segmented is True
    assert records["billing.segmented_no_unit"].can_bind_alias is True
    assert records["billing.segmented_no_unit"].base_holds_guc is False
    assert records["billing.segmented_no_unit"].can_bind_guc is False

    assert records["billing.segmented_with_unit"].segmented is True
    assert records["billing.segmented_with_unit"].base_holds_guc is False
    assert records["billing.segmented_with_unit"].can_bind_guc is True


def test_migrated_and_segmented_task_names_work_via_config(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "billing/tasks.py",
        """
        from celery import shared_task

        @shared_task(name="billing.outbox_full")
        def outbox_full():
            pass

        @shared_task(name="billing.outbox_segmented")
        def outbox_segmented():
            pass
        """,
    )
    cfg = CensusConfig(
        migrated_task_names=frozenset({"billing.outbox_full", "billing.outbox_segmented"}),
        segmented_migrated_task_names=frozenset({"billing.outbox_segmented"}),
    )
    records = {r.name: r for r in run_task_bind_census(tmp_path, config=cfg)}
    assert records["billing.outbox_full"].can_bind_guc is True
    assert records["billing.outbox_segmented"].can_bind_alias is True
    assert records["billing.outbox_segmented"].can_bind_guc is False


def test_evaluate_task_census_enforces_bidirectional_registers(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "billing/tasks.py",
        """
        from celery import shared_task
        from tenancy import bind_tenant_database, tenant_database_unit

        @shared_task(name="billing.ok")
        def ok_task(t):
            with tenant_database_unit(t):
                pass

        @shared_task(name="billing.alias_only")
        def alias_only(t):
            with bind_tenant_database(t):
                pass

        @shared_task(name="billing.unbound")
        def unbound_task():
            pass
        """,
    )
    records = run_task_bind_census(tmp_path)

    clean = evaluate_task_census(
        records,
        known_unbound_alias={"billing.unbound": "global cleanup job"},
        known_guc_gap={"billing.alias_only": "tracked for RLS cutover"},
    )
    assert clean.ok

    bad = evaluate_task_census(
        records,
        known_unbound_alias={"billing.ok": "stale row", "billing.unbound": "   "},
        known_guc_gap={"billing.unbound": "overlap"},
    )
    assert not bad.ok
    assert bad.stale_unbound_alias == ("billing.ok",)
    assert [r.name for r in bad.new_guc_gap] == ["billing.alias_only"]
    assert bad.blank_reason_entries == ("billing.unbound",)
    assert bad.overlapping_register_entries == ("billing.unbound",)


def test_content_hashed_lru_memo_hits_invalidates_on_edit_and_isolates_lists(
    tmp_path: Path,
) -> None:
    clear_census_cache()
    _write(
        tmp_path,
        "billing/tasks.py",
        """
        from celery import shared_task

        @shared_task(name="billing.t1")
        def t1():
            pass
        """,
    )
    first = run_task_bind_census(tmp_path)
    assert first[0].can_bind_guc is False
    first.clear()  # Mutating returned list must not corrupt cached tuple.

    second = run_task_bind_census(tmp_path)
    assert len(second) == 1
    stats = census_cache_stats()
    assert stats["census"]["misses"] == 1
    assert stats["census"]["hits"] == 1
    assert stats["segmented_base_family"]["hits"] == 0

    # Rewriting bytes at the same path invalidates cache immediately.
    _write(
        tmp_path,
        "billing/tasks.py",
        """
        from celery import shared_task
        from tenancy import tenant_database_unit

        @shared_task(name="billing.t1")
        def t1(tenant_id):
            with tenant_database_unit(tenant_id):
                pass
        """,
    )
    third = run_task_bind_census(tmp_path)
    assert third[0].can_bind_guc is True
    assert census_cache_stats()["census"]["misses"] == 2
