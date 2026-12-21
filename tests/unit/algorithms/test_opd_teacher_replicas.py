"""[CUSTOM] Tests for teacher replicas (num_replicas): config expansion, alias -> replica pool
mapping, replica selection and per-replica locking. Mock workers, no GPU, no Ray cluster."""

import threading
import time

import pytest
import torch

from nemo_rl.algorithms.opd import (
    TeacherReplicaRouter,
    TeacherResourceConfig,
    build_alias_to_group_alias,
    check_teacher_replicas,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.policy.teacher_worker_group import (
    create_teacher_configs_from_opd_config,
)
from tests.unit.algorithms.test_opd import _make_collector, _MockShardingAnnotations

SIX = {f"branding_simple_agent_t{i}": "/ckpt/armC9" for i in range(1, 7)}
BASE = {"tensor_model_parallel_size": 4, "num_nodes": 1, "gpus_per_node": 4}


def _cfg(models, default=None, overrides=None, dedup=True):
    return {
        "teacher_model_by_agent_name": models,
        "deduplicate_shared_teacher_checkpoints": dedup,
        "non_colocated_teachers": {
            "default_teacher_cfg": {**BASE, **(default or {})},
            "teacher_overrides": overrides or {},
        },
    }


# ---------------------------------------------------------------------------
# Config expansion
# ---------------------------------------------------------------------------


def test_resource_config_num_replicas_optional_and_validated():
    assert TeacherResourceConfig().num_replicas is None
    assert "num_replicas" not in TeacherResourceConfig().model_dump(exclude_none=True)
    assert TeacherResourceConfig(num_replicas=3).num_replicas == 3
    with pytest.raises(ValueError):
        TeacherResourceConfig(num_replicas=0)


def test_default_is_one_group_per_path_with_alias_keys():
    models = {"math": "/ckpt/math", "code": "/ckpt/code", "chat": "/ckpt/math"}
    configs = create_teacher_configs_from_opd_config(_cfg(models))
    assert [c.alias for c in configs] == ["math", "code"]
    assert all(c.num_replicas == 1 and c.pool == c.alias for c in configs)
    assert "num_replicas" not in configs[0].megatron_cfg_overrides
    assert build_alias_to_group_alias(models, configs) == {
        "math": ["math"],
        "code": ["code"],
        "chat": ["math"],
    }


def test_six_aliases_one_path_share_one_pool():
    configs = create_teacher_configs_from_opd_config(
        _cfg(SIX, default={"num_replicas": 6})
    )
    pool = "branding_simple_agent_t1"
    keys = [f"{pool}-r{i}" for i in range(6)]
    assert [c.alias for c in configs] == keys
    assert {c.pool for c in configs} == {pool}
    assert {c.model_name for c in configs} == {"/ckpt/armC9"}
    assert sum(c.num_nodes for c in configs) == 6  # node reservation in grpo.setup
    assert "num_replicas" not in configs[0].megatron_cfg_overrides
    mapping = build_alias_to_group_alias(SIX, configs)
    assert mapping == {a: keys for a in SIX}


def test_num_replicas_from_any_alias_override_of_the_path():
    overrides = {"branding_simple_agent_t3": {**BASE, "num_replicas": 3}}
    configs = create_teacher_configs_from_opd_config(_cfg(SIX, overrides=overrides))
    assert [c.replica_index for c in configs] == [0, 1, 2]


def test_conflicting_num_replicas_on_one_path_raises():
    overrides = {
        "branding_simple_agent_t1": {**BASE, "num_replicas": 6},
        "branding_simple_agent_t2": {**BASE, "num_replicas": 2},
    }
    with pytest.raises(ValueError, match="conflicting"):
        create_teacher_configs_from_opd_config(_cfg(SIX, overrides=overrides))


def test_mopd_multi_teacher_replicas_per_path():
    models = {"math": "/ckpt/math", "code": "/ckpt/code"}
    overrides = {"code": {**BASE, "num_replicas": 2}}
    configs = create_teacher_configs_from_opd_config(_cfg(models, overrides=overrides))
    assert [c.alias for c in configs] == ["math", "code-r0", "code-r1"]
    assert build_alias_to_group_alias(models, configs) == {
        "math": ["math"],
        "code": ["code-r0", "code-r1"],
    }


def test_megatron_teacher_replicas_rejected():
    configs = create_teacher_configs_from_opd_config(
        _cfg(SIX, default={"num_replicas": 2})
    )
    with pytest.raises(ValueError, match="DTensor teachers only"):
        check_teacher_replicas(configs, {"dtensor_cfg": {"enabled": False}})
    check_teacher_replicas(configs, {"dtensor_cfg": {"enabled": True}})
    single = create_teacher_configs_from_opd_config(_cfg(SIX))
    check_teacher_replicas(single, {"megatron_cfg": {"enabled": True}})


# ---------------------------------------------------------------------------
# Replica selection and locking
# ---------------------------------------------------------------------------


def test_router_accepts_legacy_string_mapping():
    router = TeacherReplicaRouter(["math"], {"math_agent": "math"})
    assert router.replicas("math_agent") == ["math"]
    assert router.replicas("unmapped") == ["unmapped"]
    with router.use(["math"]) as key:
        assert key == "math" and router.locks["math"].locked()
    assert not router.locks["math"].locked()


def test_router_round_robin_when_idle_and_least_busy_when_loaded():
    keys = ["p-r0", "p-r1", "p-r2"]
    router = TeacherReplicaRouter(keys, {"a": keys})
    picked = []
    for _ in range(4):
        with router.use(keys) as k:
            picked.append(k)
    assert picked == ["p-r0", "p-r1", "p-r2", "p-r0"]
    # hold r1 busy: the next two calls avoid it
    with router.use(keys) as busy:
        assert busy == "p-r1"
        with router.use(keys) as k1:
            with router.use(keys) as k2:
                assert {k1, k2} == {"p-r0", "p-r2"}
    assert all(v == 0 for v in router._in_flight.values())


class _SlowTeacher:
    """Sleeps per call; records the max number of concurrent calls into this group."""

    def __init__(self, fill_value, dp_size=1, delay=0.05):
        self.sharding_annotations = _MockShardingAnnotations(dp_size)
        self.fill_value, self.delay = fill_value, delay
        self.active = self.max_active = self.calls = 0
        self._m = threading.Lock()

    def get_logprobs(self, data):
        with self._m:
            self.active += 1
            self.calls += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self._m:
            self.active -= 1
        B, S = data["input_ids"].shape
        return BatchedDataDict({"reference_logprobs": torch.full((B, S), self.fill_value)})


def test_collector_spreads_concurrent_calls_over_replicas_one_at_a_time_each():
    configs = create_teacher_configs_from_opd_config(
        _cfg(SIX, default={"num_replicas": 3})
    )
    mapping = build_alias_to_group_alias(SIX, configs)
    teachers = {c.alias: _SlowTeacher(fill_value=-1.0) for c in configs}
    collector = _make_collector(
        teacher_worker_groups=teachers,
        alias_to_group_alias=mapping,
        on_policy_distillation_cfg={"teacher_model_by_agent_name": SIX},
        _has_distillation_teachers=True,
    )
    names = list(SIX)
    results = []

    def call(i):
        refs = [{"name": names[i % 6]}, {"name": names[(i + 1) % 6]}]
        out, _ = collector._compute_teacher_logprobs(torch.ones(2, 8, dtype=torch.long), refs)
        results.append(out)

    threads = [threading.Thread(target=call, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 12 and all(torch.all(r == -1.0) for r in results)
    # one call per prompt group (both aliases share the pool), never two at once on a replica
    assert sum(t.calls for t in teachers.values()) == 12
    assert all(t.max_active <= 1 for t in teachers.values())
    assert sum(t.calls > 0 for t in teachers.values()) > 1


def test_collector_two_teachers_unreplicated_routing_unchanged():
    math, code = _SlowTeacher(1.0, delay=0), _SlowTeacher(2.0, delay=0)
    models = {"math_agent": "/ckpt/math", "code_agent": "/ckpt/code"}
    configs = create_teacher_configs_from_opd_config(_cfg(models))
    collector = _make_collector(
        teacher_worker_groups={"math_agent": math, "code_agent": code},
        alias_to_group_alias=build_alias_to_group_alias(models, configs),
        on_policy_distillation_cfg={"teacher_model_by_agent_name": models},
        _has_distillation_teachers=True,
    )
    refs = [{"name": "math_agent"}, {"name": "code_agent"}, {"name": "math_agent"}]
    out, _ = collector._compute_teacher_logprobs(torch.ones(3, 4, dtype=torch.long), refs)
    assert out[:, 0].tolist() == [1.0, 2.0, 1.0]
    assert math.calls == 1 and code.calls == 1
