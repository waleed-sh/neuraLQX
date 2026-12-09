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


"""Numerical reference with unequal populations on each sample, operator and tensor slice."""

import jax.numpy as jnp
import numpy as np

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.jax.tensor_parallel import tensor_mesh
from neuralqx.utils.stats import online_statistics
from neuralqx.utils.stats import statistics
from tests.sharding.layouts import work_mesh
from tests.utils.test_statistics import check_stats


def arrays(mode):
    samples, operators, tensor = mode
    n = jax.device_count()
    if tensor:
        mesh = tensor_mesh()
        a, b, c = mesh.axis_names
        spec = P(a if samples else None, b if operators else None, c)
    elif samples and operators:
        s = 2 if n > 2 and n % 2 == 0 else n
        mesh = jax.make_mesh((s, n // s), ("s", "o"))
        spec = P("s", "o", None)
    else:
        mesh = work_mesh()
        spec = (
            P("chains", None, None)
            if samples
            else P(None, "chains", None) if operators else P()
        )
    layout = NamedSharding(mesh, spec)
    raw = np.arange(4 * n**3, dtype=np.int32).reshape(n, 2 * n, 2 * n) % 19 - 8
    global_array = jax.make_array_from_callback(raw.shape, layout, lambda i: raw[i])
    return raw, global_array


def check_moments(mode):
    raw, x = arrays(mode)
    for axis in (0, -1):
        m = np.moveaxis(raw, axis, 0).reshape(raw.shape[axis], -1)
        check_stats(statistics(x, chain_axis=axis), m, split=True)
    z = x + 0.25j * jnp.square(x)
    zm = (raw + 0.25j * raw**2).reshape(len(raw), -1)
    check_stats(online_statistics(z).to_stats(), zm, split=False)
    return raw, x
