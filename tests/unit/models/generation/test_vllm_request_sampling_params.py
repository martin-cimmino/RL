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

from types import SimpleNamespace

import pytest

from nemo_rl.models.generation.vllm.vllm_worker_async import (
    _apply_request_sampling_params,
)

GENERATION_CONFIG = {"temperature": 1.0, "top_p": 1.0}


def _request(**kwargs):
    fields = {"temperature": None, "top_p": None, "allow_off_policy_sampling": False}
    fields.update(kwargs)
    return SimpleNamespace(**fields)


def test_unset_params_adopt_training_values():
    request = _request()
    _apply_request_sampling_params(request, GENERATION_CONFIG)
    assert request.temperature == 1.0
    assert request.top_p == 1.0


def test_matching_params_pass():
    request = _request(temperature=1.0, top_p=1.0)
    _apply_request_sampling_params(request, GENERATION_CONFIG)
    assert request.temperature == 1.0
    assert request.top_p == 1.0


@pytest.mark.parametrize("field", ["temperature", "top_p"])
def test_mismatching_param_is_rejected(field):
    request = _request(**{field: 0.5})
    with pytest.raises(AssertionError, match=field):
        _apply_request_sampling_params(request, GENERATION_CONFIG)


def test_off_policy_flag_keeps_request_params():
    request = _request(temperature=0.0, allow_off_policy_sampling=True)
    _apply_request_sampling_params(request, GENERATION_CONFIG)
    assert request.temperature == 0.0
    # Unset params still adopt the training value.
    assert request.top_p == 1.0


def test_request_without_flag_field_is_checked():
    # e.g. a request class that does not define the flag at all
    request = SimpleNamespace(temperature=0.0, top_p=None)
    with pytest.raises(AssertionError, match="temperature"):
        _apply_request_sampling_params(request, GENERATION_CONFIG)
