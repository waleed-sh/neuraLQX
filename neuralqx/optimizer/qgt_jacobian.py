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


"""Dense-Jacobian quantum geometric tensor implementations."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

import jax
from neuralqx.jax.differentiation import resolve_differentiation_mode
from neuralqx.jax.differentiation import split_tree_to_real
from neuralqx.jax.streaming import apply_batched
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field
from neuralqx.vqs.estimators.sharded import chunked_model_layout
from neuralqx.vqs.estimators.utils import flatten_samples

from ._qgt_solve import _RealCoordinateQGT
from ._qgt_solve import _vector_to_coordinates


class QGTJacobianDense(_RealCoordinateQGT):
    """Dense parameter-space QGT backed by a centered sample Jacobian.

    ``QGTOnTheFly`` is the scalable default for matrix-free iterative solves.
    This representation is the fast path for small and medium dense SR solves:
    it builds the centered Jacobian once and lets direct solvers form
    the regularized Gram matrix in compiled dense linear algebra.
    ``diag_scale`` multiplies the unshifted squared norm of each column.
    ``diag_shift`` adds the same constant to every diagonal entry.
    """

    jacobian: Any
    parameters: Any = None
    mode: str = field(static=True, default="real")
    diag_scale: Any = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _validate_scale(self.diag_scale)
        jacobian = jnp.asarray(self.jacobian)
        if jacobian.ndim != 2:
            raise NeuralqxValueError(
                "QGTJacobianDense expects a rank-2 Jacobian with shape (n_samples, n_parameters)."
            )
        if self.mode not in {"real", "complex", "holomorphic"}:
            raise NeuralqxValueError(
                "QGTJacobianDense mode must be 'real', 'complex', or "
                f"'holomorphic', got {self.mode!r}."
            )

    @classmethod
    def from_vstate(
        cls,
        vstate: Any,
        *,
        samples: Any | None = None,
        sample_weights: Any | None = None,
        chunk_size: int | None = None,
        holomorphic: bool | None = None,
        mode: str | None = None,
        diag_shift: Any = 0.0,
        diag_scale: Any | None = None,
    ) -> QGTJacobianDense:
        """Build the centered, optionally weighted metric for a sample batch.

        ``diag_scale`` adds a fraction of each coordinate's unregularized
        variance to its diagonal. ``None`` omits this term. ``diag_shift``
        is added independently, including for zero-variance coordinates.
        Eager sample weights must be finite, nonnegative and have positive
        total mass. Invalid dynamic weights in a compiled call propagate NaNs.
        """
        samples = vstate.samples if samples is None else samples
        if sample_weights is None and getattr(
            vstate, "importance_sampling_enabled", False
        ):
            vstate.sampling_measure_for(samples)
            sample_weights = vstate.sample_weights
        flat_samples, _ = flatten_samples(samples, vstate.hilbert.size)
        if not flat_samples.shape[0]:
            raise NeuralqxValueError(
                "QGTJacobianDense requires a nonempty sample batch."
            )
        flat_weights = _flatten_weights(sample_weights, samples)
        model_chunk_size = vstate.chunk_size if chunk_size is None else chunk_size

        def logpsi(parameters: Any) -> jax.Array:
            variables = vstate.merge_variables_kernel(parameters, vstate.model_state)
            return apply_batched(
                vstate.apply_variables_kernel,
                variables,
                flat_samples,
                chunk_size=model_chunk_size,
            )

        resolved_mode = resolve_differentiation_mode(
            logpsi,
            vstate.parameters,
            mode=mode,
            holomorphic=holomorphic,
        )
        jacobian = _dense_centered_jacobian(
            vstate.apply_variables_kernel,
            vstate.merge_variables_kernel,
            vstate.parameters,
            vstate.model_state,
            flat_samples,
            flat_weights,
            model_chunk_size,
            resolved_mode,
            layout=chunked_model_layout(
                flat_samples, (vstate.parameters, vstate.model_state), model_chunk_size
            ),
        )
        return cls(
            jacobian=jacobian,
            parameters=vstate.parameters,
            diag_shift=diag_shift,
            diag_scale=diag_scale,
            mode=resolved_mode,
        )

    @property
    def n_parameters(self) -> int:
        """Number of scalar parameter entries."""
        return int(self.jacobian.shape[-1])

    def __matmul__(self, vector: Any) -> Any:
        if hasattr(vector, "ndim"):
            if vector.ndim != 1:
                raise NeuralqxValueError("Dense QGT matvec expects a rank-1 vector.")
            if vector.size != self.n_parameters:
                raise NeuralqxValueError(
                    f"Vector size {vector.size} does not match parameter size {self.n_parameters}."
                )
            return _dense_jacobian_matvec(
                self.jacobian,
                self.diag_shift,
                self.diag_scale,
                vector,
                self.mode,
            )
        flat, reassemble = _vector_to_coordinates(vector, self.parameters, self.mode)
        result = _dense_jacobian_matvec(
            self.jacobian,
            self.diag_shift,
            self.diag_scale,
            flat,
            self.mode,
        )
        return reassemble(result)

    def to_dense(self) -> jax.Array:
        """Form the Gram matrix and add both diagonal regularizers."""
        return _dense_jacobian_matrix(
            self.jacobian, self.diag_shift, self.diag_scale, self.mode
        )

    def _prepare_operator(self, *, dense):
        if dense or self.diag_scale is None:
            return self
        # A Krylov iteration only needs one diagonal-vector multiply.
        # Move the norm reduction (and its all-reduce) outside the loop.
        shift = _column_shift(self.jacobian, self.diag_shift, self.diag_scale)
        return self.replace(diag_scale=None, diag_shift=shift)

    def __repr__(self) -> str:
        return (
            f"QGTJacobianDense(n_parameters={self.n_parameters}, "
            f"n_samples={self.jacobian.shape[0]}, diag_shift={self.diag_shift}, "
            f"diag_scale={self.diag_scale}, mode={self.mode!r})"
        )


@partial(
    jax.jit,
    static_argnames=(
        "apply_variables",
        "merge_variables",
        "chunk_size",
        "mode",
        "layout",
    ),
)
def _dense_centered_jacobian(
    apply_variables: Any,
    merge_variables: Any,
    parameters: Any,
    model_state: Any,
    flat_samples: jax.Array,
    flat_weights: jax.Array | None,
    chunk_size: int | None,
    mode: str,
    *,
    layout=None,
) -> jax.Array:
    flat_parameters, unravel = ravel_pytree(parameters)

    def logpsi_flat(flat: jax.Array, sample: jax.Array) -> jax.Array:
        params = unravel(flat)
        variables = merge_variables(params, model_state)
        return jnp.asarray(apply_variables(variables, sample[None, :])).reshape(())

    if mode == "holomorphic":
        coordinates = flat_parameters
        differentiate = jax.jacrev(logpsi_flat, holomorphic=True)
    else:
        coordinate_parameters, reassemble = split_tree_to_real(parameters)
        flat_coordinates, unravel_coordinates = ravel_pytree(coordinate_parameters)

        def logpsi_coordinates(flat: jax.Array, sample: jax.Array) -> jax.Array:
            params = reassemble(unravel_coordinates(flat))
            variables = merge_variables(params, model_state)
            values = jnp.asarray(apply_variables(variables, sample[None, :])).reshape(
                ()
            )
            if mode == "real":
                return jnp.real(values)
            return jnp.stack((jnp.real(values), jnp.imag(values)), axis=-1)

        coordinates = flat_coordinates
        differentiate = jax.jacrev(logpsi_coordinates)

    # Each configuration has only one complex output. Differentiate its one
    # or two real components in reverse mode, then batch over configurations.
    # Forward differentiation of the entire batch scales every activation by
    # the parameter count, which is prohibitive even for modest dense networks.
    jacobian = apply_batched(
        jax.vmap(differentiate, in_axes=(None, 0)),
        coordinates,
        flat_samples,
        chunk_size=chunk_size,
        layout=layout,
    )

    if flat_weights is None:
        centered = jacobian - jnp.mean(jacobian, axis=0, keepdims=True)
        n_samples = jnp.asarray(flat_samples.shape[0], dtype=jnp.real(jacobian).dtype)
        scaled = centered / jnp.sqrt(n_samples)
        if mode == "complex":
            return scaled.reshape((-1, scaled.shape[-1]))
        return scaled

    # Normalize at the precision of the supplied measure. A higher precision
    # weight must not silently promote the entire Jacobian or factorization.
    weights = flat_weights.reshape((-1,)).astype(
        jnp.result_type(jacobian.real, jnp.float32)
    )
    weight_shape = (weights.shape[0],) + (1,) * (jacobian.ndim - 1)
    shaped_weights = weights.reshape(weight_shape)
    mean = jnp.sum(shaped_weights * jacobian, axis=0, keepdims=True)
    scaled = (jacobian - mean) * jnp.sqrt(shaped_weights)
    if mode == "complex":
        return scaled.reshape((-1, scaled.shape[-1]))
    return scaled


@partial(jax.jit, static_argnames=("mode",))
def _dense_jacobian_matrix(
    jacobian: jax.Array, diag_shift: Any, diag_scale: Any, mode: str
) -> jax.Array:
    matrix = jnp.conjugate(jacobian).T @ jacobian
    if mode != "holomorphic":
        matrix = jnp.real(matrix).astype(jnp.real(jacobian).dtype)
    return _regularize_matrix(matrix, diag_shift, diag_scale)


@jax.jit
def _regularize_matrix(matrix, diag_shift, diag_scale):
    shift = jnp.asarray(diag_shift, dtype=matrix.dtype)
    if diag_scale is not None:
        # The global Gram reduction already includes the diagonal. Reusing
        # it avoids a second reduction across sample shards.
        shift = shift + jnp.asarray(diag_scale, matrix.dtype) * jnp.real(
            jnp.diag(matrix)
        )
    return matrix + shift * jnp.eye(matrix.shape[0], dtype=matrix.dtype)


@partial(jax.jit, static_argnames=("mode",))
def _dense_jacobian_matvec(
    jacobian: jax.Array,
    diag_shift: Any,
    diag_scale: Any,
    vector: jax.Array,
    mode: str,
) -> jax.Array:
    result = jnp.conjugate(jacobian).T @ (jacobian @ vector)
    if mode != "holomorphic":
        result = jnp.real(result).astype(jnp.asarray(vector).dtype)
    if diag_scale is not None:
        diag_shift = _column_shift(jacobian, diag_shift, diag_scale)
    return result + jnp.asarray(diag_shift, result.dtype) * vector


@jax.jit
def _column_shift(jacobian, diag_shift, diag_scale):
    norms = jnp.sum(jnp.real(jnp.conj(jacobian) * jacobian), axis=0)
    return (
        jnp.asarray(diag_shift, norms.dtype)
        + jnp.asarray(diag_scale, norms.dtype) * norms
    )


def _validate_scale(scale):
    if scale is not None and (jnp.ndim(scale) or jnp.iscomplexobj(scale)):
        raise NeuralqxValueError("diag_scale must be a real scalar or None.")


def _flatten_weights(sample_weights: Any | None, samples: Any) -> jax.Array | None:
    weights = _validated_weights(sample_weights, samples)
    if weights is None:
        return None
    return _normalize_weights(weights)


@jax.jit
def _normalize_weights(weights):
    flat = weights.reshape((-1,))
    return flat / jnp.sum(flat)


@jax.jit
def _weight_status(weights):
    total = jnp.sum(weights)
    return jnp.select(
        [
            ~jnp.all(jnp.isfinite(weights)),
            jnp.any(weights < 0),
            ~jnp.isfinite(total) | (total == 0),
        ],
        [1, 2, 3],
        default=0,
    )


def _validated_weights(sample_weights, samples):
    """Check a concrete measure once, or propagate invalid traced data as NaNs."""
    if sample_weights is None:
        return None
    expected = jnp.asarray(samples).shape[:-1]
    weights = jnp.asarray(sample_weights)
    if weights.shape != expected:
        raise NeuralqxValueError(
            "sample_weights must match samples.shape[:-1]; "
            f"got {weights.shape} and expected {expected}."
        )
    if jnp.iscomplexobj(weights):
        raise NeuralqxValueError("sample_weights must be real.")
    weights = weights.astype(jnp.result_type(weights, jnp.float32))
    status = _weight_status(weights)
    # Validation must not concretize dynamic data inside a compiled step.
    # For eager inputs retain the descriptive exceptions with one host read.
    if isinstance(status, jax.core.Tracer):
        return jnp.where(status == 0, weights, jnp.nan)
    code = int(status)
    if code:
        messages = ("", "be finite", "be nonnegative", "have a finite nonzero sum")
        raise NeuralqxValueError(f"sample_weights must {messages[code]}.")
    return weights


def qgt_jacobian_dense(vstate: Any, **kwargs: Any) -> QGTJacobianDense:
    """Convenience constructor for :class:`QGTJacobianDense`."""
    return QGTJacobianDense.from_vstate(vstate, **kwargs)


__all__ = ["QGTJacobianDense", "qgt_jacobian_dense"]
