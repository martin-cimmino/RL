# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# In its own file: every test of test_grpo.py creates Ray actors (an autouse fixture there).
import pytest

from nemo_rl.algorithms.grpo import EnvHealthConfig, EnvHealthMonitor
from nemo_rl.experience.rollouts import UNTRAINABLE_RATE_KEY

RATE = f"/{UNTRAINABLE_RATE_KEY}/mean"


class TestEnvHealthMonitor:
    """[CUSTOM-ENV-HEALTH] Training stops when an environment's samples stay masked."""

    CONFIG = EnvHealthConfig(max_masked_rate=0.9, patience_steps=3)

    @staticmethod
    def _metrics(search, swe=0.4):
        return {
            "brave_search_simple_agent" + RATE: search,
            "swe_agents" + RATE: swe,
            # Not the rate the monitor reads: mask_sample/mean leaves timed-out results out.
            "brave_search_simple_agent/mask_sample/mean": 0.0,
            "brave_search_simple_agent/mask_sample/max": 1.0,
            "total_reward/mean": 0.3,
        }

    def test_raises_after_patience_steps_in_a_row(self):
        monitor = EnvHealthMonitor(self.CONFIG)
        monitor.check(self._metrics(1.0))
        monitor.check(self._metrics(0.95))
        with pytest.raises(
            RuntimeError, match="'brave_search_simple_agent' is not producing"
        ):
            monitor.check(self._metrics(1.0))

    def test_a_healthy_step_resets_the_count(self):
        monitor = EnvHealthMonitor(self.CONFIG)
        for rate in (1.0, 1.0, 0.2, 1.0, 1.0):
            monitor.check(self._metrics(rate))

    def test_a_step_without_the_agent_keeps_the_count(self):
        monitor = EnvHealthMonitor(self.CONFIG)
        monitor.check(self._metrics(1.0))
        monitor.check({"swe_agents" + RATE: 0.4})
        monitor.check(self._metrics(1.0))
        with pytest.raises(RuntimeError):
            monitor.check(self._metrics(1.0))

    def test_a_partly_masked_environment_is_tolerated(self):
        monitor = EnvHealthMonitor(self.CONFIG)
        for _ in range(10):
            monitor.check(self._metrics(0.0, swe=0.6))

    @pytest.mark.parametrize("config", [None, {}])
    def test_disabled(self, config):
        monitor = EnvHealthMonitor(config)
        for _ in range(10):
            monitor.check(self._metrics(1.0))
