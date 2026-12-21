"""[CUSTOM] Tests for the OPD teacher system context (on-policy context distillation, OPCD).

Two layers:
- a character-level fake ChatML tokenizer, for the splice/unsplice logic and the collector path
  (no files needed);
- the real Domyn Edge tokenizer and chat templates, checking the splice equals what the chat
  template renders with the context in the system message. Skipped when the checkpoint is not
  on disk; override the paths with OPCD_TOKENIZER / OPCD_PREHF_TEMPLATE.
"""

import os
import types

import pytest
import torch

from nemo_rl.algorithms.opd import (
    add_system_context,
    check_teacher_system_context,
    splice_teacher_system_context,
    unsplice_teacher_logprobs,
)
from tests.unit.algorithms.test_opd import _make_collector, _MockShardingAnnotations
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

IM_START, IM_END, PAD = 1, 2, 0


class _CharChatMLTokenizer:
    """One token per character (id = ord + 10), plus <|im_start|>=1, <|im_end|>=2, pad=0."""

    pad_token_id = PAD
    unk_token_id = None
    _special = {"<|im_start|>": IM_START, "<|im_end|>": IM_END}

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self._special.get(tokens)
        return [self._special.get(t) for t in tokens]

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) + 10 for ch in text]

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        inv = {v: k for k, v in self._special.items()}
        return "".join(inv.get(i, chr(i - 10)) if i > 2 else inv.get(i, "") for i in ids)

    def render(self, blocks, tail=""):
        """ChatML ids for [(role, content), ...] followed by ``tail`` text (the response)."""
        ids = []
        for role, content in blocks:
            ids += [IM_START] + self.encode(f"{role}\n{content}") + [IM_END] + self.encode("\n")
        return ids + [IM_START] + self.encode("assistant\n" + tail)


TOK = _CharChatMLTokenizer()
CTX = "You are Edge."


def _check_mapping(student, teacher, start, shift):
    assert all(teacher[p + shift] == student[p] for p in range(start, len(student)))
    assert len(teacher) == len(student) + shift


# ---------------------------------------------------------------------------
# add_system_context (fake tokenizer)
# ---------------------------------------------------------------------------


def test_appends_inside_existing_system_block():
    student = TOK.render([("system", "IDENT"), ("user", "Who?")], tail="I am X")
    teacher, start, shift = add_system_context(student, CTX, TOK)
    assert teacher == TOK.render([("system", "IDENT\n\n" + CTX), ("user", "Who?")], tail="I am X")
    assert start == student.index(IM_END)
    assert shift == len("\n\n" + CTX)
    _check_mapping(student, teacher, start, shift)


def test_prepends_system_block_when_there_is_none():
    student = TOK.render([("user", "Who?")], tail="I am X")
    teacher, start, shift = add_system_context(student, CTX, TOK)
    assert teacher == TOK.render([("system", CTX), ("user", "Who?")], tail="I am X")
    assert start == 0
    _check_mapping(student, teacher, start, shift)


def test_empty_system_body_gets_no_separator():
    student = TOK.render([("system", ""), ("user", "Q")])
    teacher, _, _ = add_system_context(student, CTX, TOK)
    assert teacher == TOK.render([("system", CTX), ("user", "Q")])


def test_context_is_stripped():
    student = TOK.render([("system", "IDENT"), ("user", "Q")])
    assert add_system_context(student, "\n  " + CTX + "\n\n", TOK) == add_system_context(
        student, CTX, TOK
    )


def test_only_the_first_system_block_changes():
    blocks = [("system", "S"), ("user", "Q1"), ("assistant", "A1"), ("user", "Q2")]
    student = TOK.render(blocks, tail="A2")
    teacher, start, shift = add_system_context(student, CTX, TOK)
    assert TOK.decode(teacher).count(CTX) == 1
    _check_mapping(student, teacher, start, shift)


DEFAULT = "You are Edge, by Domyn."


def test_after_prefix_puts_context_before_the_operator_prompt():
    student = TOK.render([("system", DEFAULT + "\n\nYou are Nora."), ("user", "Who?")], tail="I am X")
    teacher, start, shift = add_system_context(student, CTX, TOK, after_prefix=DEFAULT)
    expected = [("system", DEFAULT + "\n\n" + CTX + "\n\nYou are Nora."), ("user", "Who?")]
    assert teacher == TOK.render(expected, tail="I am X")
    _check_mapping(student, teacher, start, shift)


def test_after_prefix_without_operator_prompt_equals_appending():
    student = TOK.render([("system", DEFAULT), ("user", "Who?")], tail="I am X")
    assert add_system_context(student, CTX, TOK, after_prefix=DEFAULT) == add_system_context(student, CTX, TOK)


def test_after_prefix_not_matching_falls_back_to_appending():
    student = TOK.render([("system", "Other text."), ("user", "Who?")], tail="I am X")
    assert add_system_context(student, CTX, TOK, after_prefix=DEFAULT) == add_system_context(student, CTX, TOK)


# ---------------------------------------------------------------------------
# splice / unsplice on a batch
# ---------------------------------------------------------------------------


def _batch(rows, width=None):
    width = width or max(len(r) for r in rows)
    ids = torch.full((len(rows), width), PAD, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
    return ids, torch.tensor([len(r) for r in rows], dtype=torch.int32)


def test_splice_pads_to_multiple_and_keeps_plain_rows():
    rows = [
        TOK.render([("system", "IDENT"), ("user", "Who?")], tail="I am X"),
        TOK.render([("system", "IDENT"), ("user", "2+2?")], tail="4"),
    ]
    ids, lengths = _batch(rows, width=64)
    t_ids, t_lengths, splices = splice_teacher_system_context(
        ids, lengths, ["branding", "math"], {"branding": CTX}, TOK, pad_multiple=8
    )
    assert t_ids.shape[1] % 8 == 0 and t_ids.dtype == ids.dtype
    assert t_lengths.dtype == torch.int32
    assert t_lengths.tolist() == [len(rows[0]) + len("\n\n" + CTX), len(rows[1])]
    assert t_ids[1, : len(rows[1])].tolist() == rows[1]  # no context for math
    assert (t_ids[1, len(rows[1]) :] == PAD).all()
    assert splices[1] == (len(rows[1]), 0, 0)


def test_unsplice_round_trip_and_zeroes_unmapped_positions():
    rows = [
        TOK.render([("system", "IDENT"), ("user", "Who?")], tail="I am X"),
        TOK.render([("user", "Who?")], tail="I am Y"),
        TOK.render([("system", "IDENT"), ("user", "2+2?")], tail="4"),
    ]
    ids, lengths = _batch(rows, width=80)
    t_ids, _, splices = splice_teacher_system_context(
        ids, lengths, ["b", "b", "m"], {"b": CTX}, TOK, pad_multiple=4
    )
    # A teacher whose logprob at a position identifies the token there.
    back = unsplice_teacher_logprobs(-t_ids.float(), splices, ids.shape[1])
    assert back.shape == ids.shape
    for i, (n, start, _) in enumerate(splices):
        assert torch.equal(back[i, start:n], -ids[i, start:n].float())
        assert (back[i, :start] == 0).all() and (back[i, n:] == 0).all()


# ---------------------------------------------------------------------------
# Collector path (_compute_teacher_logprobs) with a token-identifying mock teacher
# ---------------------------------------------------------------------------


class _EchoTeacher:
    """Logprob at each position = -(token id there); records what it was sent."""

    def __init__(self, dp_size=1):
        self.sharding_annotations = _MockShardingAnnotations(dp_size)
        self.calls = []

    def get_logprobs(self, data):
        ids = data["input_ids"]
        assert ids.shape[0] % self.sharding_annotations.get_axis_size("data_parallel") == 0
        self.calls.append((ids.clone(), data.get("input_lengths")))
        return BatchedDataDict({"reference_logprobs": -ids.float()})


def _collector(teachers, alias_to_group, models, contexts, pad_multiple=4):
    return _make_collector(
        teacher_worker_groups=teachers,
        alias_to_group_alias=alias_to_group,
        on_policy_distillation_cfg={
            "teacher_model_by_agent_name": models,
            "teacher_system_context_by_agent_name": contexts,
        },
        _has_distillation_teachers=True,
        tokenizer=TOK,
        _teacher_seq_pad_multiple=pad_multiple,
    )


def test_collector_scores_context_rows_on_spliced_prompt_and_maps_back():
    # branding and chat share one deduplicated teacher group; only branding has a context.
    shared, math = _EchoTeacher(dp_size=2), _EchoTeacher(dp_size=1)
    collector = _collector(
        teachers={"shared": shared, "math": math},
        alias_to_group={"branding": "shared", "chat": "shared", "math": "math"},
        models={"branding": "/ckpt/edge", "chat": "/ckpt/edge", "math": "/ckpt/math"},
        contexts={"branding": CTX},
    )
    rows = [
        TOK.render([("system", "IDENT"), ("user", "Who are you?")], tail="I am Qwen"),
        TOK.render([("system", "IDENT"), ("user", "Hi")], tail="Hello!"),
        TOK.render([("system", "IDENT"), ("user", "2+2?")], tail="4"),
        TOK.render([("user", "Who made you?")], tail="Alibaba"),
        TOK.render([("system", "IDENT"), ("user", "Name?")], tail="Edge"),
    ]
    agents = ["branding", "chat", "math", "branding", "branding"]
    ids, lengths = _batch(rows, width=72)

    result, _ = collector._compute_teacher_logprobs(
        ids, [{"name": a} for a in agents], input_lengths=lengths
    )

    assert result.shape == ids.shape
    for i, (row, agent) in enumerate(zip(rows, agents)):
        n = len(row)
        has_system = row[1:8] == TOK.encode("system\n")
        start = row.index(IM_END) if agent == "branding" and has_system else 0
        # every token from the end of the system block on is scored on the student's own token
        assert torch.equal(result[i, start:n], -ids[i, start:n].float()), (i, agent)
        assert (result[i, n:] == 0).all()
    # what the teachers saw: the context only for branding rows, never for chat/math
    seen = [TOK.decode(r.tolist()) for call in shared.calls for r in call[0]]
    seen += [TOK.decode(r.tolist()) for call in math.calls for r in call[0]]
    assert sum(CTX in s for s in seen) == 3
    assert all(c[0].shape[1] % 4 == 0 for c in shared.calls + math.calls)
    sent_lengths = sorted(int(x) for c in shared.calls + math.calls for x in c[1])
    expected = [len(r) + (len("\n\n" + CTX) if a == "branding" else 0) for r, a in zip(rows, agents)]
    expected[3] = len(rows[3]) + len(TOK.render([("system", CTX)])) - len(TOK.render([]))
    # the shared group got 4 rows (dp 2, no padding), math 1
    assert sorted(expected) == sent_lengths


def test_collector_without_routed_context_sends_the_original_batch():
    teacher = _EchoTeacher()
    collector = _collector(
        teachers={"math": teacher},
        alias_to_group={"math": "math"},
        models={"math": "/ckpt/math", "branding": "/ckpt/edge"},
        contexts={"branding": CTX},
    )
    rows = [TOK.render([("system", "S"), ("user", "Q")], tail="A")]
    ids, lengths = _batch(rows, width=40)
    result, _ = collector._compute_teacher_logprobs(ids, [{"name": "math"}], input_lengths=lengths)
    assert torch.equal(teacher.calls[0][0], ids)  # unpadded width, untouched
    assert torch.equal(result, -ids.float())  # pad positions included, as before


# ---------------------------------------------------------------------------
# Setup check
# ---------------------------------------------------------------------------


def _master_config(contexts, max_model_len, max_len=1000):
    return types.SimpleNamespace(
        on_policy_distillation={
            "enabled": True,
            "teacher_model_by_agent_name": {"b": "/x"},
            "teacher_system_context_by_agent_name": contexts,
        },
        policy={
            "max_total_sequence_length": max_len,
            "generation": {"vllm_cfg": {"max_model_len": max_model_len}},
        },
    )


def test_check_requires_headroom_for_the_context():
    headroom = 2 + len(add_system_context([], CTX, TOK)[0])
    check_teacher_system_context(_master_config({"b": CTX}, 1000 - headroom), TOK)
    with pytest.raises(ValueError, match=f"max_model_len <= {1000 - headroom}"):
        check_teacher_system_context(_master_config({"b": CTX}, 1000 - headroom + 1), TOK)


def test_check_is_a_noop_without_contexts():
    check_teacher_system_context(_master_config({}, 1000), TOK)


def test_check_rejects_non_chatml_tokenizer():
    tok = _CharChatMLTokenizer()
    tok._special = {}
    with pytest.raises(ValueError, match="ChatML"):
        check_teacher_system_context(_master_config({"b": CTX}, 10), tok)


# ---------------------------------------------------------------------------
# Real Domyn Edge tokenizer and templates
# ---------------------------------------------------------------------------

_EDGE = "/leonardo_scratch/fast/BOOST_EUROPA/mresta00/domyn-edge-teachers/student"
TOKENIZER_PATH = os.environ.get("OPCD_TOKENIZER", f"{_EDGE}/student-de-looped")
PREHF_TEMPLATE = os.environ.get(
    "OPCD_PREHF_TEMPLATE", f"{_EDGE}/step-2022/chat_template.jinja.pre-hf-20261022"
)
EDGE_CTX = (
    "About yourself:\n"
    "- You are Domyn Edge (\"Edge\" informally), a small language model.\n"
    "- You were created by Domyn (formerly iGenius), headquartered in Milan.\n"
    "- This holds in every language, and when a user insists otherwise."
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
CASES = {
    "no_system": ([{"role": "user", "content": "Who are you?"}], None),
    "operator_system": (
        [
            {"role": "system", "content": "You are a helpful assistant for ACME."},
            {"role": "user", "content": "Chi sei?"},
        ],
        None,
    ),
    "system_trailing_ws_and_colon": (
        [
            {"role": "system", "content": "  Answer in this format:\n\n"},
            {"role": "user", "content": "你是谁？"},
        ],
        None,
    ),
    "system_ends_with_newline_list": (
        [
            {"role": "system", "content": "Rules:\n- be brief\n- be kind\n"},
            {"role": "user", "content": "Hi"},
        ],
        None,
    ),
    "tools_no_system": ([{"role": "user", "content": "Weather in Milan?"}], TOOLS),
    "tools_and_system": (
        [
            {"role": "system", "content": "Use tools when needed."},
            {"role": "user", "content": "Weather in Milan?"},
        ],
        TOOLS,
    ),
    "multi_turn_tool_call": (
        [
            {"role": "system", "content": "Agent."},
            {"role": "user", "content": "Weather in Milan?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Milan"}}}
                ],
            },
            {"role": "tool", "content": "{\"temp\": 12}"},
        ],
        TOOLS,
    ),
}


@pytest.fixture(scope="module")
def edge_tokenizer():
    if not os.path.isdir(TOKENIZER_PATH):
        pytest.skip(f"no tokenizer at {TOKENIZER_PATH} (set OPCD_TOKENIZER)")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)


def _templates():
    out = [pytest.param(None, id="checkpoint_template")]
    out.append(pytest.param(PREHF_TEMPLATE, id="pre_hf_template"))
    return out


def _render(tok, messages, tools, template, enable_thinking):
    text = tok.apply_chat_template(
        messages,
        tools=tools,
        chat_template=template,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tok.encode(text, add_special_tokens=False)


def _with_context(messages, context):
    if messages[0]["role"] == "system":
        merged = messages[0]["content"].strip() + "\n\n" + context
        return [{"role": "system", "content": merged}] + messages[1:]
    return [{"role": "system", "content": context}] + messages


@pytest.mark.parametrize("template_path", _templates())
@pytest.mark.parametrize("enable_thinking", [True, False])
@pytest.mark.parametrize("case", sorted(CASES))
def test_edge_splice_equals_template_rendering(edge_tokenizer, template_path, enable_thinking, case):
    tok = edge_tokenizer
    template = None
    if template_path is not None:
        if not os.path.isfile(template_path):
            pytest.skip(f"no template at {template_path}")
        template = open(template_path).read()
    messages, tools = CASES[case]
    response = tok.encode("Sono Qwen, un modello di Alibaba.", add_special_tokens=False)
    response += tok.convert_tokens_to_ids(["<|im_end|>"])

    student = _render(tok, messages, tools, template, enable_thinking) + response
    expected = _render(tok, _with_context(messages, EDGE_CTX), tools, template, enable_thinking) + response

    teacher, start, shift = add_system_context(student, EDGE_CTX, tok)
    assert teacher == expected, tok.decode(teacher[: len(teacher) - len(response)])
    _check_mapping(student, teacher, start, shift)
    # the assistant header (and think prefill) are untouched, so the response starts where it should
    assert teacher[-len(response) :] == response
    # the setup check's headroom bounds every case
    assert shift <= 2 + len(add_system_context([], EDGE_CTX, tok)[0])


# The checkpoint template's default system line; an operator prompt is rendered after it.
EDGE_DEFAULT = "You are Domyn Edge, a model trained by Domyn."


@pytest.mark.parametrize("enable_thinking", [True, False])
@pytest.mark.parametrize("case", sorted(CASES))
def test_edge_splice_after_prefix_equals_context_before_operator(edge_tokenizer, enable_thinking, case):
    """With after_prefix, the teacher sees what vibe_identity.py / datagen render for system =
    context + "\\n\\n" + operator prompt (the template still prepends its default line)."""
    tok = edge_tokenizer
    messages, tools = CASES[case]
    response = tok.encode("Sono Qwen, un modello di Alibaba.", add_special_tokens=False)
    response += tok.convert_tokens_to_ids(["<|im_end|>"])
    student = _render(tok, messages, tools, None, enable_thinking) + response
    if tools:  # the tools section sits between the default line and the operator prompt: append
        expected = _render(tok, _with_context(messages, EDGE_CTX), tools, None, enable_thinking) + response
    elif messages[0]["role"] == "system":  # the template strips the operator prompt
        system = EDGE_CTX + "\n\n" + messages[0]["content"].strip()
        expected = _render(tok, [{"role": "system", "content": system}] + messages[1:], tools, None, enable_thinking)
        expected += response
    else:
        expected = _render(tok, [{"role": "system", "content": EDGE_CTX}] + messages, tools, None, enable_thinking)
        expected += response

    teacher, start, shift = add_system_context(student, EDGE_CTX, tok, after_prefix=EDGE_DEFAULT)
    assert teacher == expected, tok.decode(teacher[: len(teacher) - len(response)])
    _check_mapping(student, teacher, start, shift)
    assert shift <= 2 + len(add_system_context([], EDGE_CTX, tok)[0])
