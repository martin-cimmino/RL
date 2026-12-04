"""[CUSTOM] Digit-salad detection for GRPO rollouts.

The code+IF GRPO run (2026-12) degenerated into "digit salad": long stretches of
random digit groups separated by spaces (``2241253382222  222924 ...``). It is not
periodic, so vLLM's repetition stop misses it, and it usually runs to the output
cap. A response is flagged when it holds a stretch of at least ``min_chars``
characters made only of digits, spaces and ``+`` that splits into at least
``min_groups`` space-separated groups, uses at least ``min_distinct_digits``
different digits and holds at least ``min_long_groups`` groups of
``long_group_digits``+ digits. The long groups (longer than any int64) separate
salad from counting lists and numeric test data (``1 2 3 ... 50``), which the
2026-12-01 check of steps 230-249 flagged otherwise.

A second "sparse" form appeared from step ~260 once the first was penalized:
short digit groups separated by long runs of spaces (``2   2  2     2 p    29, 2``).
It is flagged by sliding ``sparse_window_chars``-char windows (stride
``sparse_stride_chars``): a window with under ``sparse_max_letter_frac`` letters,
over ``sparse_min_digit_frac`` digits, over ``sparse_min_space_frac`` spaces and at
least ``sparse_min_gaps`` digit-3+spaces-digit gaps. On steps 276-291 it caught
~90% of truncated rollouts and none of 691 rewarded validation answers.

``SaladDetector.onset`` returns the index of the first generated token of the
salad. The async trajectory collector caps flagged responses' reward (finished
ones too) and stores the onset as ``salad_onset``; the training loop then masks
the loss after ``onset + mask_after_tokens`` so the negative advantage lands on
the switch into salad instead of being spread over tens of thousands of
already-unlikely salad tokens.
"""

import bisect
import re
from typing import Any, NotRequired, Optional, TypedDict

import numpy as np
import torch


class SaladPenaltyConfig(TypedDict):
    """[CUSTOM] Reward cap and loss mask for digit-salad responses.

    Attributes:
        enabled: Detect digit salad in every training rollout.
        reward: Reward a flagged response gets (min with its own reward).
        mask_after_tokens: Generated tokens after the salad onset that stay in the
            loss; later ones get token_loss_mask 0. None keeps the whole response.
        min_chars: Shortest digit/space stretch that counts as salad.
        min_groups: Fewest space-separated groups in that stretch.
        min_distinct_digits: Fewest distinct digits in that stretch.
        long_group_digits: Length of a group that counts as long.
        min_long_groups: Fewest long groups in that stretch.
        sparse_enabled: Also flag the sparse form (short digit groups, long space runs).
        sparse_window_chars: Window length of the sparse check.
        sparse_stride_chars: Window stride of the sparse check.
        sparse_max_letter_frac: A sparse window has fewer letters than this fraction.
        sparse_min_digit_frac: A sparse window has more digits than this fraction.
        sparse_min_space_frac: A sparse window has more spaces than this fraction.
        sparse_min_gaps: Fewest digit, 3+ spaces, digit gaps in a sparse window.
    """

    enabled: bool
    reward: NotRequired[float]
    mask_after_tokens: NotRequired[Optional[int]]
    min_chars: NotRequired[int]
    min_groups: NotRequired[int]
    min_distinct_digits: NotRequired[int]
    long_group_digits: NotRequired[int]
    min_long_groups: NotRequired[int]
    sparse_enabled: NotRequired[bool]
    sparse_window_chars: NotRequired[int]
    sparse_stride_chars: NotRequired[int]
    sparse_max_letter_frac: NotRequired[float]
    sparse_min_digit_frac: NotRequired[float]
    sparse_min_space_frac: NotRequired[float]
    sparse_min_gaps: NotRequired[int]


def salad_char_onset(
    text: str,
    min_chars: int = 300,
    min_groups: int = 8,
    min_distinct_digits: int = 4,
    long_group_digits: int = 20,
    min_long_groups: int = 2,
) -> int:
    """Character offset of the first digit-salad stretch in `text`, or -1."""
    for m in re.finditer(r"[\d +]{%d,}" % min_chars, text):
        stretch = m.group()
        groups = stretch.split()
        if (
            len(groups) >= min_groups
            and len(set(stretch) - {" ", "+"}) >= min_distinct_digits
            and sum(len(g) >= long_group_digits for g in groups) >= min_long_groups
        ):
            return m.start()
    return -1


_GAP = re.compile(r"\d {3,}\d")


def sparse_salad_char_onset(
    text: str,
    window: int = 2000,
    stride: int = 500,
    max_letter_frac: float = 0.10,
    min_digit_frac: float = 0.10,
    min_space_frac: float = 0.45,
    min_gaps: int = 40,
) -> int:
    """Character offset where the first sparse-salad window's salad starts, or -1.

    The offset is the first digit-spaces-digit gap in the first flagged window, so
    coherent text that opens the window is not counted as salad. Windows step by
    `stride`, so the offset can lag the true salad start by up to one stride.
    """
    if len(text) < window:
        return -1
    codes = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    is_digit = (codes >= 48) & (codes <= 57)
    is_space = codes == 32
    # ASCII letters, and any non-ASCII character (CJK etc. carries text too).
    lower = codes | 32
    is_letter = ((lower >= 97) & (lower <= 122)) | (codes > 127)
    gap_starts = np.array([m.start() for m in _GAP.finditer(text)], dtype=np.int64)
    if len(gap_starts) < min_gaps:
        return -1

    def cum(mask: np.ndarray) -> np.ndarray:
        return np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))

    digits, spaces, letters = cum(is_digit), cum(is_space), cum(is_letter)
    starts = np.arange(0, len(text) - window + 1, stride)
    ends = starts + window
    flagged = (
        (letters[ends] - letters[starts] < max_letter_frac * window)
        & (digits[ends] - digits[starts] > min_digit_frac * window)
        & (spaces[ends] - spaces[starts] > min_space_frac * window)
        & (
            np.searchsorted(gap_starts, ends - 1)
            - np.searchsorted(gap_starts, starts)
            >= min_gaps
        )
    )
    hits = np.flatnonzero(flagged)
    if len(hits) == 0:
        return -1
    first = starts[hits[0]]
    return int(gap_starts[np.searchsorted(gap_starts, first)])


class SaladDetector:
    """Finds the digit-salad onset in generated token ids.

    Each token id is decoded once and cached, so a response's text is the
    concatenation of its tokens' pieces and the char onset maps back to a token
    index exactly.
    """

    def __init__(self, tokenizer: Any, cfg: SaladPenaltyConfig):
        self.tokenizer = tokenizer
        self.min_chars = cfg.get("min_chars", 300)
        self.min_groups = cfg.get("min_groups", 8)
        self.min_distinct_digits = cfg.get("min_distinct_digits", 4)
        self.long_group_digits = cfg.get("long_group_digits", 20)
        self.min_long_groups = cfg.get("min_long_groups", 2)
        self.sparse_enabled = cfg.get("sparse_enabled", False)
        self.sparse_kwargs = dict(
            window=cfg.get("sparse_window_chars", 2000),
            stride=cfg.get("sparse_stride_chars", 500),
            max_letter_frac=cfg.get("sparse_max_letter_frac", 0.10),
            min_digit_frac=cfg.get("sparse_min_digit_frac", 0.10),
            min_space_frac=cfg.get("sparse_min_space_frac", 0.45),
            min_gaps=cfg.get("sparse_min_gaps", 40),
        )
        self._pieces: dict[int, str] = {}

    def _piece(self, token_id: int) -> str:
        piece = self._pieces.get(token_id)
        if piece is None:
            piece = self.tokenizer.decode([token_id])
            self._pieces[token_id] = piece
        return piece

    def onset(self, token_ids: list[int]) -> int:
        """Index of the token where the salad starts, or -1."""
        pieces = [self._piece(t) for t in token_ids]
        text = "".join(pieces)
        char_onset = salad_char_onset(
            text,
            self.min_chars,
            self.min_groups,
            self.min_distinct_digits,
            self.long_group_digits,
            self.min_long_groups,
        )
        if self.sparse_enabled:
            sparse = sparse_salad_char_onset(text, **self.sparse_kwargs)
            if sparse >= 0 and (char_onset < 0 or sparse < char_onset):
                char_onset = sparse
        if char_onset < 0:
            return -1
        ends, total = [], 0
        for p in pieces:
            total += len(p)
            ends.append(total)
        # First token whose span reaches past the onset character.
        return bisect.bisect_right(ends, char_onset)


def generated_token_ids(message_log: list[dict]) -> list[int]:
    """All assistant token ids of one sample, in order."""
    ids: list[int] = []
    for m in message_log:
        if m["role"] == "assistant":
            ids.extend(torch.as_tensor(m["token_ids"]).flatten().tolist())
    return ids


def apply_salad_penalty(batch: Any, detector: SaladDetector, cfg: SaladPenaltyConfig) -> Any:
    """Cap flagged samples' total_reward at cfg["reward"] and store "salad_onset".

    "salad_onset" is an int64 tensor with the onset's generated-token index, or -1.
    """
    rewards = batch["total_reward"]
    onsets = torch.full((len(rewards),), -1, dtype=torch.int64)
    for i, message_log in enumerate(batch["message_log"]):
        onsets[i] = detector.onset(generated_token_ids(message_log))
    flagged = onsets >= 0
    batch["salad_onset"] = onsets
    if flagged.any():
        cap = torch.full_like(rewards, cfg.get("reward", -1.0))
        original = [round(float(r), 3) for r in rewards[flagged.to(rewards.device)]]
        batch["total_reward"] = torch.where(
            flagged.to(rewards.device), torch.minimum(rewards, cap), rewards
        )
        print(
            f"[INFO] salad penalty: {int(flagged.sum())}/{len(rewards)} flagged, "
            f"onsets {onsets[flagged].tolist()}, original rewards {original}",
            flush=True,
        )
    return batch


def salad_kept_length(onset: int, num_generated: int, mask_after_tokens: Optional[int]) -> int:
    """Generated tokens of a sample that stay in the loss."""
    if onset < 0 or mask_after_tokens is None:
        return num_generated
    return min(num_generated, onset + mask_after_tokens)


def mask_salad_tokens(
    message_log: list[dict], onset: int, mask_after_tokens: Optional[int]
) -> int:
    """Zero token_loss_mask of assistant tokens from onset + mask_after_tokens on.

    Returns the number of tokens masked.
    """
    if onset < 0 or mask_after_tokens is None:
        return 0
    limit = onset + mask_after_tokens
    seen = masked = 0
    for m in message_log:
        if m["role"] != "assistant":
            continue
        n = len(m["token_ids"])
        start = max(0, limit - seen)
        if start < n:
            m["token_loss_mask"][start:] = 0
            masked += n - start
        seen += n
    return masked
