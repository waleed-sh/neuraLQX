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


"""Run operator kernels and estimators on one device, including on multi-device CI hosts."""

import pytest

import jax
from neuralqx.config import config


@pytest.fixture(scope="module", autouse=True)
def serial_operators():
    placement = {
        "operator_sharding_enabled": False,
        "sample_sharding_enabled": False,
        "network_sharding_enabled": False,
    }
    with config.patch(placement), jax.default_device(jax.local_devices()[0]):
        yield
    # Hundreds of traced kernels exercise different static shapes and compiler
    # plans. Release each module's executables before compiling the next family.
    jax.clear_caches()
