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


"""Single-device execution for scientific subpackage suites."""

import pytest

import jax
from neuralqx.config import config


@pytest.fixture(scope="module", autouse=True)
def serial_execution():
    settings = {
        "operator_sharding_enabled": False,
        "sample_sharding_enabled": False,
        "network_sharding_enabled": False,
    }
    with config.patch(settings), jax.default_device(jax.local_devices()[0]):
        yield
    # Release executables for the preceding module's static shapes and models.
    jax.clear_caches()
