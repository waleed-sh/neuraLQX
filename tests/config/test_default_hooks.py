# Copyright (c) 2026 The neuraLQX Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Observe logging and dtype policy through the same hooks used at package startup."""

import logging

import jax
from neuralqx.config import create_default_config


def test_precision_and_logging_settings_reach_their_consumers(monkeypatch, caplog):
    logger = logging.getLogger("neuralqx")
    old_level, old_precision = logger.level, jax.config.x64_enabled
    monkeypatch.setenv("NEURALQX_DISTRIBUTED", "false")
    try:
        cfg = create_default_config()
        cfg.enable_x64 = not old_precision
        assert jax.config.x64_enabled == (not old_precision)
        cfg.log_level = "info"
        assert logger.level == logging.INFO
        with caplog.at_level(logging.WARNING, logger="neuralqx.config"):
            with cfg.patch(
                experimental=True, experimental_connection_deduplication=True
            ):
                assert cfg.experimental
        assert (
            "Experimental mode" in caplog.text
            and "connection deduplication" in caplog.text
        )
    finally:
        jax.config.update("jax_enable_x64", old_precision)
        logger.setLevel(old_level)
