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


"""Validate basis labels before converting them to device indexing dtype."""

import operator
from typing import Any

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.hilbert.utils._validation import check_success
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError


def integer_label(value: Any) -> int:
    """Preserve arbitrary precision and reject lossy scalar conversions."""
    if isinstance(value, (bool, np.bool_)):
        raise NeuralqxTypeError("A basis label must be an integer, not a boolean.")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise NeuralqxTypeError("A basis label must be an integer.") from exc


def checked_labels(numbers: Any, dimension: int) -> jax.Array:
    """Check all labels in their original representation before narrowing to int32."""

    def fail():
        raise NeuralqxValueError(f"Every basis label must be in [0, {dimension}).")

    if isinstance(numbers, jax.Array):
        if not jnp.issubdtype(numbers.dtype, jnp.integer):
            raise NeuralqxTypeError("Each basis label must be an integer.")
        # The dimension may not fit in the input dtype. Preserve wider signed
        # and unsigned inputs until the comparison has completed.
        labels = numbers.astype(jnp.int32) if numbers.dtype.itemsize < 4 else numbers
        check_success(jnp.all((labels >= 0) & (labels < dimension)), fail)
        return labels.astype(jnp.int32)

    # Check host arrays on the host. Even jnp.asarray without a requested
    # dtype can discard high bits of int64 labels when x64 is disabled.
    if isinstance(numbers, (np.ndarray, np.generic)) and numbers.dtype.kind in "iu":
        if numbers.size and (int(numbers.min()) < 0 or int(numbers.max()) >= dimension):
            fail()
        return jnp.asarray(numbers, dtype=jnp.int32)

    if isinstance(numbers, (list, tuple)) and any(
        isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(numbers)
    ):
        # A Python sequence may itself contain traced labels.
        return jnp.asarray([checked_labels(n, dimension) for n in numbers], dtype=jnp.int32)

    # Keep Python integers, booleans and mixed sequences distinguishable.
    host = np.asarray(numbers, dtype=object)
    result = np.empty(host.shape, dtype=np.int32)
    for i, value in enumerate(host.flat):
        label = integer_label(value)
        if not 0 <= label < dimension:
            fail()
        result.flat[i] = label
    return jnp.asarray(result)
