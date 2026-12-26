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


"""Nonuniform sample partitions with independently known quantum geometry."""

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.optimizer import solver
from tests.optimizers.geometry.reference import covariance
from tests.optimizers.geometry.reference import pack
from tests.optimizers.geometry.reference import state_for
from tests.optimizers.geometry.reference import unpack
from tests.sharding.layouts import check_slices


def geometry_case(build, mode, weight_mode, chunk, method, *, scale=None):
    n = jax.device_count()
    # Workers have different means and weights. Averaging local covariances
    # would lose the between-worker term, even if every rank agreed on the result.
    labels = np.tile([[0, 0, 1], [1, 2, 3], [3, 3, 2], [0, 2, 1]], (n, 1))[: 2 * n]
    weights = None
    if weight_mode != "uniform":
        weights = (np.arange(labels.size).reshape(labels.shape) % 7 + 1).astype(float)
        if weight_mode == "empty-partition":
            weights[:2] = 0
    state = state_for(mode)
    samples = place_sample_batch(jnp.asarray(labels[..., None], jnp.int32))
    w = None if weights is None else place_sample_batch(jnp.asarray(weights))
    metric = build(
        state,
        samples=samples,
        sample_weights=w,
        mode=mode,
        chunk_size=chunk,
        diag_shift=0.25,
        diag_scale=scale,
    )
    exact = covariance(mode, labels=labels, weights=weights, shift=0.25)
    if scale is not None:
        exact += scale * np.diag(np.diag(exact).real - 0.25)
    direction = np.linspace(-0.4, 0.7, len(exact))
    if mode == "holomorphic":
        direction = direction + 1j * direction[::-1]
    check_slices(metric.to_dense(), exact, partitions=1, atol=5e-6, rtol=4e-6)
    result = metric @ pack(direction, mode)
    np.testing.assert_allclose(unpack(result, mode), exact @ direction, atol=5e-6)
    assert result["w"].sharding.is_fully_replicated
    if method:
        solve = {
            "cg": solver.cg(tol=1e-6),
            "direct": solver.solve(assume_a="pos"),
            "smooth": solver.pinv_smooth,
            "gmres": solver.gmres(tol=1e-6),
        }[method]
        vector, _ = metric.solve(
            solve, pack(direction, mode), x0=pack(0.1 * direction, mode)
        )
        assert vector["w"].sharding.is_fully_replicated
        np.testing.assert_allclose(exact @ unpack(vector, mode), direction, atol=8e-6)
    return samples
