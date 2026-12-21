# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""On-policy distillation (OPD) helpers for async GRPO.

Teacher routing, config helpers, and teacher worker group creation.
Advantage computation lives in advantage_estimator.OPDAdvantageEstimator.
IS truncation lives in loss_functions.ClippedPGLoss (ICE-POP mode).
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Sequence, Union

import ray
import torch
from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# Config schemas
# ---------------------------------------------------------------------------


class TeacherResourceConfig(BaseModel, extra="allow"):
    """Per-teacher resourcing for a non-colocated teacher worker group.

    ``extra="allow"`` keeps the escape hatch for arbitrary megatron settings:
    any unknown top-level key is folded into ``megatron_cfg_overrides``.

    # [CUSTOM] The teacher backend following the student (Megatron vs DTensor) is a
    # fork-specific extension -- upstream's non-colocated teachers are Megatron-only.
    The teacher backend follows the student: a Megatron policy gets Megatron
    teachers (``tensor_model_parallel_size`` / ``pipeline_model_parallel_size`` /
    ``context_parallel_size`` / ``megatron_cfg_overrides``), a DTensor policy gets
    DTensor (FSDP2 + TP) teachers, where ``tensor_model_parallel_size`` and
    ``context_parallel_size`` map to ``dtensor_cfg.tensor_parallel_size`` /
    ``context_parallel_size``, ``pipeline_model_parallel_size`` must be 1, and
    ``dtensor_cfg_overrides`` is applied on top of the student's ``dtensor_cfg``.
    """

    tensor_model_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    context_parallel_size: int = 1
    expert_model_parallel_size: int = 1
    num_nodes: int = 1
    gpus_per_node: int = 8
    precision: str = "bf16"
    micro_batch_size: int = 4
    megatron_cfg_overrides: dict[str, Any] = Field(default_factory=dict)
    # [CUSTOM] DTensor-teacher-only overrides, applied on top of the student's dtensor_cfg.
    dtensor_cfg_overrides: dict[str, Any] = Field(default_factory=dict)
    # [CUSTOM] Teacher replicas: worker groups (each num_nodes nodes) serving ONE checkpoint path;
    # teacher calls go to the least busy one. Per checkpoint path, not per alias: set it in
    # default_teacher_cfg, or in teacher_overrides of any alias of that path (aliases of one path
    # must not disagree). None = 1. DTensor teachers only.
    num_replicas: Optional[int] = Field(default=None, ge=1)


class NonColocatedTeachersConfig(BaseModel, extra="allow"):
    """Non-colocated (separate-GPU) teacher resourcing for on-policy distillation."""

    enabled: bool = False
    default_teacher_cfg: TeacherResourceConfig = Field(
        default_factory=TeacherResourceConfig
    )
    teacher_overrides: dict[str, TeacherResourceConfig] = Field(default_factory=dict)


class OPDDetailedMetricsConfig(BaseModel, extra="allow"):
    """[CUSTOM] Per-teacher / per-agent MOPD diagnostics (``nemo_rl/algorithms/opd_metrics.py``).

    Attributes:
        enabled: Log ``on_policy_distillation/<teacher>/*`` every step (reverse-KL estimators, signal sparsity and
            tails, entropy, length/truncation, correct-vs-wrong split, position buckets). Costs a few seconds per step
            on 128k batches. Default False.
        per_agent: Also log the lighter ``on_policy_distillation/agent/<agent>/*`` set. Default True.
    """

    enabled: bool = False
    per_agent: bool = True


class OnPolicyDistillationConfig(BaseModel, extra="allow"):
    """User-facing config for the top-level ``on_policy_distillation`` block."""

    enabled: bool = False
    teacher_model_by_agent_name: dict[str, str] = Field(default_factory=dict)
    default_teacher_alias: Optional[str] = None
    strict_agent_name_match: bool = False
    deduplicate_shared_teacher_checkpoints: bool = True
    non_colocated_teachers: Optional[NonColocatedTeachersConfig] = None
    detailed_metrics: OPDDetailedMetricsConfig = Field(
        default_factory=OPDDetailedMetricsConfig
    )  # [CUSTOM]
    # [CUSTOM] On-policy context distillation (OPCD, arXiv 2602.12275): per teacher alias, text
    # the teacher sees appended to the system message; the student is scored without it.
    teacher_system_context_by_agent_name: dict[str, str] = Field(default_factory=dict)
    # [CUSTOM] OPCD: when the student's system message starts with this text (the chat template's
    # default system line), the context goes right after it, i.e. BEFORE an operator prompt that
    # follows it, instead of at the end of the system message. None: always at the end.
    teacher_system_context_after_prefix: Optional[str] = None

    @model_validator(mode="after")
    def _check_teacher_system_context(self) -> "OnPolicyDistillationConfig":
        for alias, context in self.teacher_system_context_by_agent_name.items():
            if alias not in self.teacher_model_by_agent_name:
                raise ValueError(
                    f"teacher_system_context_by_agent_name has alias '{alias}', which is not in "
                    f"teacher_model_by_agent_name {sorted(self.teacher_model_by_agent_name)}"
                )
            if not context.strip():
                raise ValueError(
                    f"teacher_system_context_by_agent_name['{alias}'] is empty"
                )
        return self


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def _opd_cfg(master_config: Any) -> dict[str, Any]:
    """Return the on_policy_distillation sub-config as a plain dict.

    Accepts a MasterConfig (where the field is an OnPolicyDistillationConfig
    BaseModel), a plain dict, or a config object missing the field (non-OPD
    recipes like math). Downstream code reads the result dict-style.
    """
    if isinstance(master_config, dict):
        cfg = master_config.get("on_policy_distillation")
    else:
        cfg = getattr(master_config, "on_policy_distillation", None)
    if cfg is None:
        return {}
    if isinstance(cfg, BaseModel):
        return cfg.model_dump(exclude_none=True)
    return cfg


def is_opd_enabled(master_config: Any) -> bool:
    """Whether on-policy distillation is enabled in the config."""
    return bool(_opd_cfg(master_config).get("enabled", False))


def is_non_colocated_teachers_enabled(master_config: Any) -> bool:
    """Whether OPD is enabled with non-colocated (separate-GPU) teachers."""
    if not is_opd_enabled(master_config):
        return False
    return bool(
        _opd_cfg(master_config).get("non_colocated_teachers", {}).get("enabled", False)
    )


def _skip_prev_logprobs(master_config: Any) -> bool:
    """Whether the training loop will zero ``prev_logprobs`` instead of computing it.

    Mirrors the predicate in ``grpo_train``: ``force_on_policy_ratio`` with no
    ``seq_logprob_error_threshold`` skips the student logprob pass.
    """
    force_on_policy_ratio = master_config.loss_fn.force_on_policy_ratio
    seq_logprob_error_threshold = master_config.grpo.get(
        "seq_logprob_error_threshold", None
    )
    return bool(force_on_policy_ratio and seq_logprob_error_threshold is None)


def assert_prev_logprobs_available(master_config: Any) -> None:
    """Raise if OPD is enabled but the config would zero ``prev_logprobs``.

    OPD's advantage is ``teacher_logprobs - prev_logprobs``, so it needs a real
    student logprob.
    """
    if is_opd_enabled(master_config) and _skip_prev_logprobs(master_config):
        raise ValueError(
            "adv_estimator='opd' requires real prev_logprobs, but the config zeros them "
            "(loss_fn.force_on_policy_ratio=True with grpo.seq_logprob_error_threshold unset). "
            "Set seq_logprob_error_threshold or disable force_on_policy_ratio."
        )


# ---------------------------------------------------------------------------
# Teacher routing
# ---------------------------------------------------------------------------


def resolve_reference_aliases(
    agent_refs: list[dict],
    teacher_model_by_agent_name: dict[str, str],
    default_teacher_alias: Optional[str] = None,
    strict_agent_name_match: bool = False,
) -> list[str]:
    """Map each agent_ref to a teacher alias.

    Unmapped agents fall back to ``default_teacher_alias``; with
    ``strict_agent_name_match`` an unmapped agent raises instead.
    """
    aliases: list[str] = []
    for ref in agent_refs:
        name = ref["name"]
        if name in teacher_model_by_agent_name:
            aliases.append(name)
        elif strict_agent_name_match:
            raise ValueError(
                f"No teacher model mapping for agent '{name}'. "
                f"Available: {sorted(teacher_model_by_agent_name.keys())}"
            )
        elif default_teacher_alias:
            print(
                f"[OPD] Agent '{name}' not in teacher mapping, falling back to '{default_teacher_alias}'"
            )
            aliases.append(default_teacher_alias)
        else:
            raise ValueError(
                f"No teacher model mapping for agent '{name}' and no default_teacher_alias set."
            )
    return aliases


def get_teacher_routing_metrics(
    reference_aliases: list[str],
    teacher_model_by_agent_name: dict[str, str],
) -> dict[str, float]:
    """Compute teacher-routing diagnostics.

    Reports unique aliases, unique underlying models, and the alias→model
    compression ratio (how many aliases share each underlying teacher model).
    """
    alias_unique = len(set(reference_aliases))
    unique_models: set[str] = set()
    for alias in reference_aliases:
        if alias not in teacher_model_by_agent_name:
            raise KeyError(f"Alias '{alias}' not found in teacher_model_by_agent_name")
        unique_models.add(teacher_model_by_agent_name[alias])
    model_unique = len(unique_models)
    return {
        "on_policy_distillation/teacher_alias_unique": float(alias_unique),
        "on_policy_distillation/teacher_model_unique": float(model_unique),
        "on_policy_distillation/teacher_alias_to_model_compression": float(
            model_unique / max(alias_unique, 1)
        ),
    }


# ---------------------------------------------------------------------------
# [CUSTOM] Teacher system context (on-policy context distillation, OPCD)
# ---------------------------------------------------------------------------
# The student's trajectory is scored by the teacher with extra text in the system message.
# Only the prompt changes: every token from the end of the system block on is copied, so the
# teacher scores exactly the student's tokens and its logprobs map back by a constant shift.
# shortcut: ChatML templates only (<|im_start|>role\n...<|im_end|>, the Domyn Edge and Qwen ones);
# another template family needs its own splice.


def add_system_context(
    token_ids: list[int],
    context: str,
    tokenizer: Any,
    after_prefix: Optional[str] = None,
) -> tuple[list[int], int, int]:
    """Return the teacher's token ids for one sequence, with ``context`` in the system message.

    The result is the template's rendering for a system message equal to the student's system
    content followed by "\\n\\n" + context (just ``context`` if the student has none): appended
    inside the leading system block, or as a new leading system block when there is none.
    With ``after_prefix``, a system content starting with it becomes
    after_prefix + "\\n\\n" + context + the rest (an operator prompt after the template's default line
    then follows the context, as in vibe_identity.py without --system-prompt-after-operator);
    a system block with a tools section keeps appending at the end.

    Returns:
        (teacher_ids, start, shift): ``teacher_ids[p + shift] == token_ids[p]`` for every
        ``p >= start``. Positions before ``start`` (the system block) have no counterpart.
    """
    context = context.strip()
    im_start, im_end = tokenizer.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])
    if token_ids and token_ids[0] == im_start and im_end in token_ids:
        end = token_ids.index(im_end)
        # Special tokens bound the block, so re-encoding its text matches the template's tokenization.
        header = tokenizer.decode(
            token_ids[1:end],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if header.startswith("system\n"):
            body = header[len("system\n") :]
            rest = body[len(after_prefix) :] if after_prefix and body.startswith(after_prefix) else None
            # shortcut: with tools the template puts its tools block between the default line and the
            # operator prompt; that case keeps appending at the end (no OPCD agent uses tools).
            if rest is not None and "# Tools" not in rest:
                text = "system\n" + after_prefix + "\n\n" + context + rest
            else:
                text = "system\n" + body + ("\n\n" if body else "") + context
            block = [im_start] + tokenizer.encode(text, add_special_tokens=False)
            return block + token_ids[end:], end, len(block) - end
    block = (
        [im_start]
        + tokenizer.encode("system\n" + context, add_special_tokens=False)
        + [im_end]
        + tokenizer.encode("\n", add_special_tokens=False)
    )
    return block + token_ids, 0, len(block)


def splice_teacher_system_context(
    input_ids: torch.Tensor,
    input_lengths: Optional[torch.Tensor],
    aliases: list[str],
    context_by_alias: dict[str, str],
    tokenizer: Any,
    pad_multiple: int,
    after_prefix: Optional[str] = None,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int]]]:
    """Build the teacher batch: rows routed to an alias with a context get it added.

    Returns:
        (teacher_input_ids [B, S_t] padded to ``pad_multiple``, teacher_input_lengths [B] int32,
        splices: per row (student length, start, shift) for ``unsplice_teacher_logprobs``).
    """
    B, S = input_ids.shape
    lengths = input_lengths.tolist() if input_lengths is not None else [S] * B
    rows: list[list[int]] = []
    splices: list[tuple[int, int, int]] = []
    for i in range(B):
        ids = input_ids[i, : lengths[i]].tolist()
        start, shift = 0, 0
        if aliases[i] in context_by_alias:
            ids, start, shift = add_system_context(
                ids, context_by_alias[aliases[i]], tokenizer, after_prefix
            )
        rows.append(ids)
        splices.append((lengths[i], start, shift))
    S_t = max(len(r) for r in rows)
    S_t = -(-S_t // pad_multiple) * pad_multiple
    teacher_ids = torch.full((B, S_t), tokenizer.pad_token_id, dtype=input_ids.dtype)
    for i, r in enumerate(rows):
        teacher_ids[i, : len(r)] = torch.tensor(r, dtype=input_ids.dtype)
    teacher_lengths = torch.tensor([len(r) for r in rows], dtype=torch.int32)
    return teacher_ids, teacher_lengths, splices


def unsplice_teacher_logprobs(
    teacher_logprobs: torch.Tensor, splices: list[tuple[int, int, int]], S: int
) -> torch.Tensor:
    """Map teacher logprobs [B, S_t] back to the student's positions [B, S].

    Positions without a counterpart (the system block, padding) are 0; they are prompt or
    padding tokens, which the OPD advantage and metrics mask out.
    """
    out = torch.zeros(teacher_logprobs.shape[0], S, dtype=teacher_logprobs.dtype)
    for i, (n, start, shift) in enumerate(splices):
        out[i, start:n] = teacher_logprobs[i, start + shift : n + shift]
    return out


def check_teacher_system_context(master_config: Any, tokenizer: Any) -> None:
    """Fail at setup if teacher system contexts are configured but cannot be applied.

    Checks the tokenizer is ChatML and that rollouts leave room for the context: the teacher's
    sequence is the student's plus the context, and must fit ``max_total_sequence_length``
    (with sequence packing a longer one fails in the teacher mid-run).
    """
    contexts = _opd_cfg(master_config).get("teacher_system_context_by_agent_name", {})
    if not contexts:
        return
    for token in ("<|im_start|>", "<|im_end|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None or token_id == tokenizer.unk_token_id:
            raise ValueError(
                f"teacher_system_context_by_agent_name needs a ChatML tokenizer; '{token}' is not a token"
            )
    # The new-block case is the largest increase; +2 covers a re-merge at the end of an existing block.
    headroom = 2 + max(
        len(add_system_context([], c, tokenizer)[0]) for c in contexts.values()
    )
    policy = master_config.policy
    max_len = policy["max_total_sequence_length"]
    max_model_len = policy["generation"]["vllm_cfg"]["max_model_len"]
    if max_model_len + headroom > max_len:
        raise ValueError(
            f"teacher_system_context_by_agent_name adds up to {headroom} tokens to the teacher's "
            f"sequence: set policy.generation.vllm_cfg.max_model_len <= {max_len - headroom} "
            f"(now {max_model_len}, policy.max_total_sequence_length {max_len})."
        )


# ---------------------------------------------------------------------------
# Setup helper — teacher worker group creation
# ---------------------------------------------------------------------------


def teacher_seq_pad_multiple(
    teacher_worker_groups: dict[str, Any], policy_make_seq_div_by: int
) -> int:
    """Sequence divisor to pre-pad teacher logprob inputs to.

    Packed teachers re-pad internally, so no pre-pad is needed (1). Non-packed
    teachers need the ``[B, S]`` forward pre-padded to the policy divisor, which
    must be a multiple of every teacher's ``sequence_length_pad_multiple``. All
    teachers must share one packing mode.
    """
    packing_modes = {twg.use_sequence_packing for twg in teacher_worker_groups.values()}
    if len(packing_modes) > 1:
        raise ValueError("All teachers must use the same sequence-packing mode.")
    if packing_modes != {False}:
        return 1  # no teachers, or all packed (they re-pad internally)
    for alias, twg in teacher_worker_groups.items():
        if policy_make_seq_div_by % twg.sequence_length_pad_multiple:
            raise ValueError(
                f"policy.make_sequence_length_divisible_by ({policy_make_seq_div_by}) "
                f"must be a multiple of teacher '{alias}'s pad requirement "
                f"({twg.sequence_length_pad_multiple})."
            )
    return policy_make_seq_div_by


# ---------------------------------------------------------------------------
# [CUSTOM] Teacher replicas: routing and per-replica locking
# ---------------------------------------------------------------------------


def check_teacher_replicas(teacher_configs: Sequence[Any], policy_config: Any) -> None:
    """Reject teacher replicas for Megatron teachers.

    Replicas of one path would convert the HF checkpoint to the same cached mcore checkpoint
    concurrently (the race noted in grpo.setup), so only DTensor teachers may be replicated.
    """
    replicated = sorted({t.pool for t in teacher_configs if t.num_replicas > 1})
    if not replicated:
        return
    if not policy_config.get("dtensor_cfg", {}).get("enabled", False):
        raise ValueError(
            f"num_replicas > 1 (teachers {replicated}) is supported for DTensor teachers only: "
            "Megatron replicas of one checkpoint would race on the shared cached HF->mcore "
            "conversion. Use num_replicas: 1 or a DTensor policy."
        )


class TeacherReplicaRouter:
    """Routes teacher calls to replicas and serializes calls per replica.

    ``alias_to_group_alias`` maps an alias to its pool: a list of replica keys (worker-group
    keys), or a single key (the pre-replica form). Each replica has one lock (concurrent
    calls into one group desync NCCL). A pool of one replica just takes that lock, as before
    replicas existed; a larger pool picks the replica with the fewest calls in flight
    (running or waiting), ties broken round-robin.
    """

    def __init__(
        self,
        group_keys: Sequence[str],
        alias_to_group_alias: dict[str, Union[str, Sequence[str]]],
        locks: Optional[dict[str, threading.Lock]] = None,
    ):
        self.locks = (
            locks if locks is not None else {k: threading.Lock() for k in group_keys}
        )
        self.alias_to_replicas: dict[str, list[str]] = {
            a: [v] if isinstance(v, str) else list(v)
            for a, v in alias_to_group_alias.items()
        }
        self._in_flight = {k: 0 for k in self.locks}
        self._next: dict[str, int] = {}
        self._mutex = threading.Lock()

    def replicas(self, alias: str) -> list[str]:
        return self.alias_to_replicas.get(alias, [alias])

    def _pick(self, replicas: list[str]) -> str:
        with self._mutex:
            start = self._next.get(replicas[0], 0) % len(replicas)
            order = replicas[start:] + replicas[:start]
            key = min(order, key=lambda k: self._in_flight[k])
            self._next[replicas[0]] = replicas.index(key) + 1
            self._in_flight[key] += 1
        return key

    @contextmanager
    def use(self, replicas: list[str]) -> Iterator[str]:
        """Pick a replica of the pool, hold its lock for the call, yield its key."""
        if len(replicas) == 1:
            with self.locks[replicas[0]]:
                yield replicas[0]
            return
        key = self._pick(replicas)
        try:
            with self.locks[key]:
                yield key
        finally:
            with self._mutex:
                self._in_flight[key] -= 1


def create_teacher_worker_groups(
    master_config: Any,
    policy_config: dict[str, Any],
    tokenizer: Any,
    *,
    segment_size: Optional[int] = None,
    teacher_segment_topology: Optional[dict[str, tuple[str, int]]] = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Create TeacherWorkerGroup instances for non-colocated teachers.

    Args:
        segment_size: NVLink-domain segment size from the cluster config; when
            set, each teacher is placed topology-aware so its TP/PP/CP stays
            within an NVLink domain.
        teacher_segment_topology: Topology of the nodes left after policy /
            inference placement, used to pin teacher nodes (see
            ``prepare_segment_topology``).

    Returns (teacher_worker_groups, alias_to_group_alias); [CUSTOM] alias_to_group_alias maps
    an alias to the list of its pool's replica keys (one key unless num_replicas > 1).
    """
    from nemo_rl.distributed.virtual_cluster import (
        RayVirtualCluster,
        prepare_segment_topology,
    )
    from nemo_rl.models.policy.teacher_worker_group import (
        TeacherWorkerGroup,
        create_teacher_configs_from_opd_config,
    )

    opd_cfg = _opd_cfg(master_config)
    teacher_model_by_agent_name = dict(opd_cfg.get("teacher_model_by_agent_name", {}))

    # A non-strict run falls back to default_teacher_alias for unmapped agents, so
    # it must itself be a mapped agent.
    default_teacher_alias = opd_cfg.get("default_teacher_alias")
    if (
        not opd_cfg.get("strict_agent_name_match", False)
        and default_teacher_alias is not None
        and default_teacher_alias not in teacher_model_by_agent_name
    ):
        raise ValueError(
            f"default_teacher_alias '{default_teacher_alias}' is not a key in "
            f"teacher_model_by_agent_name (available: "
            f"{sorted(teacher_model_by_agent_name.keys())})."
        )

    teacher_configs = create_teacher_configs_from_opd_config(opd_cfg)
    check_teacher_replicas(teacher_configs, policy_config)  # [CUSTOM]

    # Running topology of still-free nodes; each teacher consumes a segment and
    # passes the remainder to the next so teachers don't collide.
    running_topology = (
        dict(teacher_segment_topology) if teacher_segment_topology else None
    )

    teacher_worker_groups: dict[str, Any] = {}
    for tcfg in teacher_configs:
        alias = tcfg.alias
        num_nodes = tcfg.num_nodes
        gpus_per_node = tcfg.gpus_per_node

        # Pin each teacher within one NVLink domain (its whole node span is one
        # segment) so its TP/PP/CP collectives stay on NVLink, not InfiniBand.
        teacher_segment_size = None
        node_resource_constraints = None
        if segment_size is not None:
            teacher_segment_size = num_nodes
            node_resource_constraints, remaining_ids, _ = prepare_segment_topology(
                num_nodes,
                num_nodes,
                topology=running_topology,
                role=f"teacher:{alias}",
            )
            if running_topology is not None:
                running_topology = {nid: running_topology[nid] for nid in remaining_ids}

        teacher_cluster = RayVirtualCluster(
            name=f"teacher_{alias}",
            bundle_ct_per_node_list=[gpus_per_node] * num_nodes,
            use_gpus=True,
            num_gpus_per_node=gpus_per_node,
            max_colocated_worker_groups=1,
            segment_size=teacher_segment_size,
            node_resource_constraints=node_resource_constraints,
        )
        # Eagerly claim domain-aligned nodes before the next teacher selects.
        if node_resource_constraints is not None:
            teacher_cluster.get_placement_groups()
        twg = TeacherWorkerGroup(
            teacher_cfg=tcfg,
            cluster=teacher_cluster,
            policy_config=policy_config,
            tokenizer=tokenizer,
        )
        teacher_worker_groups[alias] = twg
        print(
            f"  ✓ Teacher '{alias}' cluster: {num_nodes} node(s), {gpus_per_node} GPUs/node",
            flush=True,
        )

    # Verify all teacher workers are alive (actor __init__ runs async and
    # failures are otherwise silent until the first remote call).
    print("  Verifying teacher workers are healthy...", flush=True)
    for alias, twg in teacher_worker_groups.items():
        try:
            refs = [w.__ray_ready__.remote() for w in twg.worker_group.workers]
            ray.get(refs, timeout=1800)
        except Exception as e:
            raise RuntimeError(
                f"Teacher '{alias}' worker(s) failed during initialization. "
                f"For Megatron teachers this often means a stale cached mcore checkpoint — "
                f"try deleting the cached checkpoint under $HF_HOME/nemo_rl/ and rerunning.\n"
                f"Original error: {e}"
            ) from e
    print("  ✓ All teacher workers healthy", flush=True)

    # Reject a mixed/incompatible teacher packing config (raises).
    teacher_seq_pad_multiple(
        teacher_worker_groups, policy_config["make_sequence_length_divisible_by"]
    )

    alias_to_group_alias = build_alias_to_group_alias(
        teacher_model_by_agent_name, teacher_configs
    )
    return teacher_worker_groups, alias_to_group_alias


def build_alias_to_group_alias(
    teacher_model_by_agent_name: dict[str, str], teacher_configs: Sequence[Any]
) -> dict[str, list[str]]:
    """Build alias -> group_alias mapping for deduplication.

    [CUSTOM] Each alias maps to the replica keys of the pool serving its checkpoint path
    (``[pool]`` without replicas), so aliases sharing a path share one replica pool.
    """
    model_to_primary: dict[str, str] = {}
    pool_replicas: dict[str, list[str]] = {}
    for tcfg in teacher_configs:
        model_to_primary[tcfg.model_name] = tcfg.pool
        pool_replicas.setdefault(tcfg.pool, []).append(tcfg.alias)
    alias_to_group_alias: dict[str, list[str]] = {}
    for alias, model_name in teacher_model_by_agent_name.items():
        pool = model_to_primary.get(model_name, alias)
        alias_to_group_alias[alias] = list(pool_replicas.get(pool, [pool]))
    return alias_to_group_alias
