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


"""Numerical comparison budgets for single-device JAX calculations."""

import numpy as np

import jax


def tolerance(*, single, double):
    return double if jax.config.x64_enabled else single


def assert_close(actual, expected, *, rtol=1e-7, atol=0, **kwargs):
    """Allow roundoff from short float32 matrix products and reductions.

    Double-precision runs use the tolerances of each underlying scientific
    reference. Exact labels, zero padding, and selection rules use array equality.
    """
    eps = np.finfo(np.float32).eps
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=tolerance(single=max(rtol, 32 * eps), double=rtol),
        atol=tolerance(single=max(atol, 32 * eps), double=atol),
        **kwargs,
    )
