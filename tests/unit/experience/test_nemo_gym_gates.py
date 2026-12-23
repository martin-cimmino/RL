# [CUSTOM] zero_reward_without_final_answer gates of run_async_nemo_gym_rollout
# (2026-12-21 code+IF rollout audit).
import torch

from nemo_rl.experience.rollouts import (
    _generation_hit_output_cap,
    _thinking_left_open,
)

PROMPT = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"


def _log(*generated: int) -> list[dict]:
    log = [{"role": "user", "token_ids": torch.zeros(5, dtype=torch.long)}]
    for n in generated:
        log.append({"role": "assistant", "token_ids": torch.zeros(n, dtype=torch.long)})
        log.append({"role": "user", "token_ids": torch.zeros(3, dtype=torch.long)})
    return log[:-1]


def test_cap_hit_by_any_call_counts():
    # A tool call parsed out of a capped generation comes back as finish_reason "tool_calls",
    # so the token count is what tells.
    assert _generation_hit_output_cap(_log(65536), 65536) is True
    assert _generation_hit_output_cap(_log(1200, 65536), 65536) is True
    assert _generation_hit_output_cap(_log(1200, 900), 65536) is False


def test_cap_check_off_without_max_output_tokens():
    assert _generation_hit_output_cap(_log(65536), None) is False


def _response(*calls: tuple[str, str]) -> dict:
    output = []
    for prompt, generation in calls:
        output.append({"type": "reasoning", "summary": []})
        output.append(
            {"type": "message", "prompt_str": prompt, "generation_str": generation}
        )
    return {"output": output}


def test_unclosed_think_in_any_call():
    closed = "plan</think>\n\nThe answer is 4.<|im_end|>"
    unclosed = "The answer is 4.<|im_end|>"
    assert _thinking_left_open(_response((PROMPT, closed))) is False
    assert _thinking_left_open(_response((PROMPT, unclosed))) is True
    # First call never closed <think>, simple_agent asked again, the second call answered.
    assert _thinking_left_open(_response((PROMPT, unclosed), (PROMPT, closed))) is True


def test_think_opened_by_generation():
    assert (
        _thinking_left_open(_response(("<|im_start|>assistant\n", "<think>\nhmm")))
        is True
    )
    assert (
        _thinking_left_open(_response(("<|im_start|>assistant\n", "<think>a</think>b")))
        is False
    )


def test_no_thinking_template():
    assert (
        _thinking_left_open(_response(("<|im_start|>assistant\n", "Plain answer.")))
        is False
    )
    assert (
        _thinking_left_open({"output": [{"type": "function_call", "name": "f"}]})
        is False
    )
