# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
"""[CUSTOM] Verifier evidence in the rollout jsonl dumps."""

import json

import torch

from nemo_rl.experience.rollouts import compact_verifier_result
from nemo_rl.utils.logger import log_rollouts


def _code_gen_result():
    return {
        "reward": 0.0,
        "responses_create_params": {"input": [{"role": "user", "content": "x" * 10_000}]},
        "response": {"output": [{"type": "message", "content": "y" * 50_000}]},
        "verifier_metadata": {"unit_tests": {"inputs": ["1"] * 500, "outputs": ["2"] * 500}},
        "extracted_model_code": "print(1)\n" * 1000,
        "result": [True] * 3 + [-2] + [True] * 100,
        "metadata": {"error_code": -2, "inputs": "3\n1 2 3", "expected": "6", "output": "5"},
        "verifier_error": False,
        "hit_output_cap": False,
        "ungated_reward": 0.0,
    }


def test_compact_drops_echoed_request_and_cuts_blobs():
    ev = compact_verifier_result(_code_gen_result(), idx=torch.tensor(1234), max_chars=200, max_items=10)
    assert "responses_create_params" not in ev
    assert "response" not in ev
    assert "verifier_metadata" not in ev
    assert ev["idx"] == 1234
    assert ev["reward"] == 0.0 and ev["verifier_error"] is False
    assert ev["metadata"] == {"error_code": -2, "inputs": "3\n1 2 3", "expected": "6", "output": "5"}
    assert len(ev["extracted_model_code"]) < 260 and ev["extracted_model_code"].endswith("chars]")
    assert len(ev["result"]) == 11 and ev["result"][3] == -2 and ev["result"][-1] == "... [+94 items]"
    json.dumps(ev)  # json-safe


def test_compact_handles_non_json_values():
    class Odd:
        def __str__(self):
            return "odd"

    ev = compact_verifier_result({"reward": 1.0, "x": Odd(), "nested": {"a": {"b": {"c": {"d": {"e": 1}}}}}})
    json.dumps(ev)
    assert ev["x"] == "odd" and "idx" not in ev


def test_log_rollouts_writes_verifier_and_idx(tmp_path, monkeypatch):
    monkeypatch.setenv("NRL_ROLLOUT_DUMP_DIR", str(tmp_path))
    monkeypatch.delenv("NRL_ROLLOUT_LOG_MODE", raising=False)
    logs = [
        [{"role": "user", "content": "p"}, {"role": "assistant", "content": "a"}],
        [{"role": "user", "content": "p"}, {"role": "assistant", "content": "b"}],
    ]
    ev = [compact_verifier_result(_code_gen_result(), idx=7), None]
    log_rollouts(logs, torch.tensor([0.0, 1.0]), num_print=0, step=3, tag="train", verifier=ev)
    rows = [json.loads(l) for l in open(tmp_path / "train" / "rollouts_train_step00000003.jsonl")]
    assert rows[0]["idx"] == 7 and rows[0]["verifier"]["metadata"]["expected"] == "6"
    assert "verifier" not in rows[1] and "idx" not in rows[1]


def test_log_rollouts_without_verifier_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("NRL_ROLLOUT_DUMP_DIR", str(tmp_path))
    monkeypatch.delenv("NRL_ROLLOUT_LOG_MODE", raising=False)
    log_rollouts([[{"role": "user", "content": "p"}]], [1.0], num_print=0, step=1, tag="val")
    row = json.loads(open(tmp_path / "val" / "rollouts_val_step00000001.jsonl").readline())
    assert set(row) == {"step", "tag", "sample_index", "reward", "messages"}
