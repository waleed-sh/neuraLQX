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


"""Streaming diagonal of a centered, weighted Jacobian Gram matrix."""

from functools import partial

import jax.numpy as jnp

import jax
from jax.sharding import PartitionSpec as P
from neuralqx.jax.differentiation import split_tree_to_real
from neuralqx.jax.shard_map import shard_map
from neuralqx.jax.shard_map import varying_over
from neuralqx.jax.tensor_parallel import network_sharding_enabled
from neuralqx.jax.tensor_parallel import tensor_axis_name
from neuralqx.vqs.estimators.sharded import local_model_layout
from neuralqx.vqs.estimators.sharded import sample_layout


def scaled_diagonal(qgt):
    """Compute one diagonal correction per parameter coordinate for a solve."""
    if qgt.diag_scale is None:
        return None
    layout = local_model_layout(qgt.samples, (qgt.parameters, qgt.model_state))
    if layout is None and network_sharding_enabled():
        # The tensor group cooperates on the same samples. Only the work
        # axes are manual, so tensor-sharded parameters retain global shapes.
        work = sample_layout(qgt.samples, allow_replicas=True)
        if (
            work is not None
            and not work.is_fully_replicated
            and tensor_axis_name() in work.mesh.axis_names
        ):
            layout = work
    return _diagonal(qgt, layout=layout)


@partial(jax.jit, static_argnames=("layout",))
def _diagonal(qgt, *, layout):
    # Work in parameter pytrees. Flattening a tensor-sharded model into a
    # single parameter vector can force replication of the entire model.
    def local(params, state, samples, weights):
        if layout is not None:
            # Differentiate independent copies. A VJP with respect to a
            # replicated input would sum the gradients across workers
            # *before* squaring, destroying the diagonal of the covariance.
            params = varying_over(params, layout.spec[0])
        if qgt.mode == "holomorphic":
            coordinates = params

            def reassemble(p):
                return p

        else:
            coordinates, reassemble = split_tree_to_real(params)

        def output(p, sample):
            variables = qgt.framework.merge_variables(reassemble(p), state)
            value = qgt.framework.apply_variables(
                variables, sample[None, :], training_kwargs=dict(qgt.training_kwargs)
            ).reshape(())
            if qgt.mode == "complex":
                return jnp.stack((value.real, value.imag))
            if qgt.mode == "real":
                return value.real
            return value

        derivative = jax.jacrev(output, holomorphic=qgt.mode == "holomorphic")
        rows = jax.vmap(derivative, in_axes=(None, 0))
        samples = samples.reshape((-1, qgt.hilbert_size))
        count = len(samples)
        # Bound the transient derivative buffer even without a user chunk.
        # Each complex output has two rows in real parameter coordinates.
        row_bytes = sum(x.size * x.dtype.itemsize for x in jax.tree.leaves(coordinates))
        row_bytes *= 2 if qgt.mode == "complex" else 1
        limit = max(1, (32 * 1024**2) // max(row_bytes, 1))
        chunk = min(qgt.chunk_size or count, count, limit)
        pad = (-count) % chunk
        weight_dtype = jnp.zeros(
            (), jnp.result_type(*jax.tree.leaves(coordinates), jnp.float32)
        ).real.dtype
        if weights is None:
            weights = jnp.ones(count, dtype=weight_dtype)
        else:
            weights = weights.reshape(-1).astype(jnp.result_type(weights, weight_dtype))
        if pad:
            # Padding must be a legal configuration even though its weight is zero.
            samples = jnp.pad(samples, ((0, pad), (0, 0)), mode="edge")
            weights = jnp.pad(weights, (0, pad))
        xs = samples.reshape((-1, chunk, qgt.hilbert_size))
        ws = weights.reshape((-1, chunk))

        def moments(x, w):
            derivatives = rows(coordinates, x)
            mass = jnp.sum(w)
            # Normalize before converting to the derivative dtype. A valid
            # float64 measure can overflow (or underflow) in float32 even
            # though its probabilities are entirely representable.
            probabilities = w / jnp.where(mass > 0, mass, 1)

            def mean_of(d):
                data = d.astype(jnp.result_type(d, jnp.float32))
                # Avoid rounding a large shared derivative in a reduced
                # precision GPU contraction before centering.
                return jnp.tensordot(
                    probabilities.astype(data.real.dtype),
                    data,
                    axes=1,
                    precision=jax.lax.Precision.HIGHEST,
                )

            mean = jax.tree.map(mean_of, derivatives)

            def centered_sum(d, mu):
                z = d - mu
                squares = jnp.real(jnp.conj(z) * z)
                return mass * jnp.tensordot(
                    probabilities.astype(squares.dtype),
                    squares,
                    axes=1,
                    precision=jax.lax.Precision.HIGHEST,
                )

            return mass, mean, jax.tree.map(centered_sum, derivatives, mean)

        def merge(carry, batch):
            # Parallel Welford merge avoids subtracting two large raw moments.
            # An entire chunk or rank can have zero importance weight.
            a, ma, va = carry
            b, mb, vb = moments(*batch)
            total = a + b
            frac = b / jnp.where(total > 0, total, 1)
            delta = jax.tree.map(jnp.subtract, mb, ma)
            mean = jax.tree.map(lambda m, d: m + frac.astype(d.dtype) * d, ma, delta)

            def combine(u, v, d):
                return u + v + (a * frac).astype(u.dtype) * jnp.real(jnp.conj(d) * d)

            return (total, mean, jax.tree.map(combine, va, vb, delta)), None

        carry = moments(xs[0], ws[0])
        if len(xs) > 1:
            carry, _ = jax.lax.scan(merge, carry, (xs[1:], ws[1:]))
        mass, mean, m2 = carry
        if layout is not None:
            # Only parameter-sized summaries cross sample partitions. In
            # particular there is no collective inside the scan over chunks.
            axis = layout.spec[0]
            total = jax.lax.psum(mass, axis)

            def correction(m):
                global_mean = jax.lax.psum(m * (mass / total).astype(m.dtype), axis)
                d = m - global_mean
                return mass * jnp.real(jnp.conj(d) * d)

            adjusted = jax.tree.map(lambda v, m: v + correction(m), m2, mean)
            m2 = jax.lax.psum(adjusted, axis)
            mass = total

        def finish(v):
            if qgt.mode == "complex":
                v = jnp.sum(v, axis=0)
            return v / mass.astype(v.dtype)

        return jax.tree.map(finish, m2)

    if layout is not None:
        # Keep all samples of an independent rank local through chunking.
        spec = P(layout.spec[0])
        local = shard_map(
            local, mesh=layout.mesh, in_specs=(P(), P(), spec, spec), out_specs=P()
        )
    diag = local(qgt.parameters, qgt.model_state, qgt.samples, qgt.sample_weights)
    return jax.tree.map(lambda d: jnp.asarray(qgt.diag_scale, d.dtype) * d, diag)
