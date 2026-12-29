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


"""Failure-only validation for eager and transformed Hilbert space operations."""

from collections.abc import Callable

import jax.numpy as jnp
from jax.experimental import io_callback

import jax


def check_success(success: jax.Array, fail: Callable[[], None]) -> None:
    """Check a scalar verdict, keeping successful compiled calls on device."""
    if not isinstance(success, jax.core.Tracer):
        if not bool(success):
            fail()
        return

    @jax.custom_batching.custom_vmap
    def check(ok):
        jax.lax.cond(jnp.all(ok), lambda: None, lambda: io_callback(fail, None))

    @check.def_vmap
    def check_batch(_axis_size, _in_batched, ok):
        # Reduce all mapped flags before branching. A batched cond would
        # evaluate both branches, including the failure effect.
        return check(ok), None

    check(success)
