import pytest
import torch

from nemo_rl.algorithms.grpo import apply_overlong_filtering
from nemo_rl.algorithms.salad import (
    SaladDetector,
    apply_salad_penalty,
    mask_salad_tokens,
    salad_char_onset,
    salad_kept_length,
    sparse_salad_char_onset,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

# Shape of the 2026-12 code+IF run's salad: long random digit groups, uneven spaces.
SALAD = (
    "2241253382222  222924 22222612222222622412222 25129113222222222228122222222212427 "
    "2 22 2228 52 2 22221212211222122222622819422227122142 7 2222412 28222322282212423 "
) * 3


def test_char_onset_finds_salad_after_reasoning():
    prefix = "Let me check the second example. "
    # the stretch starts at the space before the digits
    assert salad_char_onset(prefix + SALAD) == len(prefix) - 1


@pytest.mark.parametrize(
    "text",
    [
        # counting list (a correct IF answer flagged by the first rule)
        " ".join(str(i) for i in range(1, 200)),
        # numeric test data with int64-sized values
        " ".join(["1000000000000000000", "999999999999999999"] * 20),
        # binary strings separated by text
        "~3 = 0b11111111111111111111111111111100 and 3 = 0b00000000000000000000000000000011",
        # short salad fragment
        "2241253382222  222924 22222612222222622412222",
    ],
)
def test_char_onset_ignores_legit_numbers(text):
    assert salad_char_onset(text) == -1


class CharTokenizer:
    """Token id i decodes to chr(i); ids 0-9 decode to the digits."""

    def decode(self, ids):
        (i,) = ids
        return str(i) if i < 10 else chr(i)


def encode(text):
    return [int(c) if c.isdigit() else ord(c) for c in text]


def test_detector_maps_char_onset_to_token_index():
    detector = SaladDetector(CharTokenizer(), {"enabled": True})
    prefix = "ok so "
    assert detector.onset(encode(prefix + SALAD)) == len(prefix) - 1
    assert detector.onset(encode("no salad here")) == -1


def _batch(generated, rewards, truncated=None):
    message_logs = [
        [
            {"role": "user", "token_ids": torch.tensor([ord("q")])},
            {"role": "assistant", "token_ids": torch.tensor(encode(text))},
        ]
        for text in generated
    ]
    batch = BatchedDataDict(
        {"message_log": message_logs, "total_reward": torch.tensor(rewards)}
    )
    if truncated is not None:
        batch["truncated"] = torch.tensor(truncated, dtype=torch.bool)
        batch["loss_multiplier"] = torch.ones(len(generated))
    return batch


def test_apply_salad_penalty_caps_finished_salad_and_stores_onset():
    batch = _batch(["fine answer", "x " + SALAD, "y " + SALAD], [1.0, 1.0, -1.0])
    cfg = {"enabled": True, "reward": -1.0}
    out = apply_salad_penalty(batch, SaladDetector(CharTokenizer(), cfg), cfg)
    assert out["total_reward"].tolist() == [1.0, -1.0, -1.0]
    assert out["salad_onset"].tolist() == [-1, 1, 1]


def test_mask_salad_tokens_spans_assistant_messages():
    log = [
        {"role": "user", "token_ids": torch.zeros(4)},
        {"role": "assistant", "token_ids": torch.zeros(5)},
        {"role": "user", "token_ids": torch.zeros(2)},
        {"role": "assistant", "token_ids": torch.zeros(5)},
    ]
    for m in log:
        m["token_loss_mask"] = (
            torch.ones(len(m["token_ids"]))
            if m["role"] == "assistant"
            else torch.zeros(len(m["token_ids"]))
        )
    # onset at generated token 3, keep 4 more -> generated tokens 7.. are masked
    assert mask_salad_tokens(log, onset=3, mask_after_tokens=4) == 3
    assert log[1]["token_loss_mask"].tolist() == [1] * 5
    assert log[3]["token_loss_mask"].tolist() == [1, 1, 0, 0, 0]
    assert log[0]["token_loss_mask"].tolist() == [0] * 4
    assert mask_salad_tokens(log, onset=-1, mask_after_tokens=4) == 0


def test_salad_kept_length():
    assert salad_kept_length(-1, 1000, 512) == 1000
    assert salad_kept_length(100, 1000, 512) == 612
    assert salad_kept_length(900, 1000, 512) == 1000
    assert salad_kept_length(100, 1000, None) == 1000


def test_overlong_filtering_adaptive_budget_and_salad_length():
    # finished: 10 and 30 tokens -> adaptive budget 20
    batch = _batch(
        ["a" * 10, "b" * 30, "c" * 100, "d" * 100],
        [1.0, 0.0, -1.0, -1.0],
        truncated=[False, False, True, True],
    )
    batch["salad_onset"] = torch.tensor([-1, -1, -1, 30])
    rep_cfg = {"enabled": True, "keep_all_truncated": True, "token_budget": "adaptive"}
    salad_cfg = {"enabled": True, "mask_after_tokens": 10}
    out = apply_overlong_filtering(batch, rep_cfg, salad_cfg)
    # coherent truncated sample: 20/100; salad sample keeps 30+10=40 tokens -> 20/40
    assert torch.allclose(out["loss_multiplier"], torch.tensor([1.0, 1.0, 0.2, 0.5]))


def test_overlong_filtering_fixed_budget_ignores_onset_without_salad_cfg():
    batch = _batch(["a" * 10, "c" * 100], [1.0, -1.0], truncated=[False, True])
    batch["salad_onset"] = torch.tensor([-1, 30])
    rep_cfg = {"enabled": True, "keep_all_truncated": True, "token_budget": 50}
    out = apply_overlong_filtering(batch, rep_cfg)
    assert torch.allclose(out["loss_multiplier"], torch.tensor([1.0, 0.5]))


# Shape of the sparse salad that replaced it from step ~260: short digit groups,
# long runs of spaces, the odd letter.
SPARSE = "2   2  2     2 p       2    29, 2 280   7     1  3    44   " * 60


def test_sparse_onset_starts_at_first_gap_after_reasoning():
    prefix = "Now let me trace the loop for the second test case carefully. " * 20
    onset = sparse_salad_char_onset(prefix + SPARSE)
    # windows step by 500 chars, so the onset lags the salad start by under a stride
    assert len(prefix) <= onset < len(prefix) + 500


@pytest.mark.parametrize(
    "text",
    [
        # aligned numeric table: many spaces and digits, but letters in every row
        "".join(f"row {i:4d}   value {i * 7:6d}   name item_{i}\n" for i in range(200)),
        # indented python code
        "    for i in range(10):\n        x[i] = y[i] + 1\n" * 100,
        # shorter than one window
        SPARSE[:1500],
        # dense salad has no 3-space gaps
        SALAD * 10,
    ],
)
def test_sparse_onset_ignores_non_salad(text):
    assert sparse_salad_char_onset(text) == -1


def test_detector_sparse_only_when_enabled():
    text = encode("ok so " + SPARSE)
    assert SaladDetector(CharTokenizer(), {"enabled": True}).onset(text) == -1
    detector = SaladDetector(CharTokenizer(), {"enabled": True, "sparse_enabled": True})
    assert detector.onset(text) == len("ok so ")


def test_overlong_filtering_adaptive_budget_floor():
    batch = _batch(
        ["a" * 10, "b" * 30, "c" * 100],
        [1.0, 0.0, -1.0],
        truncated=[False, False, True],
    )
    rep_cfg = {
        "enabled": True,
        "keep_all_truncated": True,
        "token_budget": "adaptive",
        "min_token_budget": 50,
    }
    out = apply_overlong_filtering(batch, rep_cfg)
    # finished mean 20 < floor 50 -> 50/100
    assert torch.allclose(out["loss_multiplier"], torch.tensor([1.0, 1.0, 0.5]))
