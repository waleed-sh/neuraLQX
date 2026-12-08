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


"""Apply the SU(2) volume by shifted resolvent quadrature using a shared Krylov space."""

from __future__ import annotations

import jax.numpy as jnp

import jax
from neuralqx.utils.errors import NeuralqxValueError

from ._tables import real_positive


def _sparse_action(rows, columns, values, vector):
    return (
        jnp.zeros_like(vector, dtype=jnp.result_type(vector, values))
        .at[rows]
        .add(values * vector[columns])
    )


def _validate_srq(order, step, rtol, maxiter):
    for name, value in (("order", order), ("maxiter", maxiter)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise NeuralqxValueError(f"{name} must be a positive integer.")
    real_positive(step, "step")
    real_positive(rtol, "rtol")
    if order * step > 650:
        raise NeuralqxValueError(
            "order * step must not exceed 650; the exponential shifts would overflow."
        )


def _srq_residual_limit(rtol, dtype):
    """Tolerance for the recomputed residual, including working-precision roundoff."""
    return max(100 * rtol, 1e-9, 32 * jnp.finfo(dtype).eps)


def srq_action(
    apply_q,
    vector,
    bound,
    *,
    order=96,
    step=0.75,
    rtol=1e-12,
    maxiter=256,
    adaptive=False,
):
    r"""Approximate $(Q^2)^{1/4}b$ using products with the Hermitian density $Q$.

    The shifted systems share a Krylov space. Their right-hand side is
    proportional to $Q^2 b$, so a vector in the kernel of $Q$ gives zero
    volume directly.

    Args:
        apply_q: Callable that multiplies a coefficient vector by $Q$.
        vector: One-dimensional array of intertwiner coefficients.
        bound: Nonnegative bound on the spectral radius of $Q$, used to
            scale the shifted systems.
        order: Quadrature half-width. The shifts range from `exp(-order * step)`
            to `exp(order * step)`.
        step: Positive spacing of nodes in the logarithm of the shift.
        rtol: Relative tolerance used to freeze converged shifted systems.
        maxiter: Maximum number of conjugate gradient iterations.
        adaptive: Permit the shared iteration to stop as soon as the base
            system meets its residual tolerance.

    Returns:
        The approximate volume action and the recomputed relative residual
        of each shifted system, ordered by increasing shift. The quadrature
        error depends separately on the finite order and spacing.
    """
    safe_bound = jnp.where(bound > 0, bound, 1.0)

    def normalized_q(x):
        return apply_q(x) / safe_bound

    def apply_a(x):
        return normalized_q(normalized_q(x))

    data = normalized_q(vector)
    rhs = normalized_q(data)
    # CG cannot resolve a residual arbitrarily far below machine precision.
    # Continuing there can amplify roundoff along an exact null direction.
    rtol = jnp.maximum(rtol, jnp.finfo(rhs.real.dtype).eps)
    # Store y = (1 + shift) x. Both coefficients of the scaled resolvent,
    # A/(1 + shift) + shift/(1 + shift), stay finite at either end of the grid.
    log_shifts = step * jnp.arange(-order, order + 1, dtype=rhs.real.dtype)
    log_scales = jnp.logaddexp(0.0, log_shifts)
    inverse_scales = jnp.exp(-log_scales)
    shift_fractions = jnp.exp(-jnp.logaddexp(0.0, -log_shifts))
    base_shift = jnp.exp(log_shifts[0])
    rhs_norm = jnp.real(jnp.vdot(rhs, rhs))
    # Shift-invariant Krylov spaces permit one Q^2 matvec per iteration for
    # every resolvent. Independent CG recurrences would repeat that matvec
    # 2*order+1 times. Use the smallest shift as the positive base system.
    # Jegerlehner, hep-lat/9612014, Eqs. (2.42)--(2.44), with the usual
    # positive CG step alpha = -beta_paper and beta = alpha_paper.
    scaled_delta = shift_fractions - base_shift * inverse_scales
    initial = (
        jnp.zeros(
            (len(log_shifts), vector.shape[0]), dtype=rhs.dtype
        ),  # scaled solutions
        jnp.broadcast_to(rhs, (len(log_shifts), vector.shape[0])),  # shifted directions
        data,
        rhs,
        rhs_norm,  # base residual, direction, squared residual norm
        jnp.ones_like(log_shifts),
        jnp.ones_like(log_shifts),  # zeta_n, zeta_(n-1)
        jnp.asarray(1.0),
        jnp.asarray(0.0),  # previous base alpha and beta
    )

    def iteration(_, carry):
        (
            x,
            directions,
            data_residual,
            p,
            rr,
            zeta,
            previous_zeta,
            previous_alpha,
            previous_beta,
        ) = carry
        # Factor the normal equations. Computing p*Q²p by subtraction and
        # recursively subtracting Q²p from r both leak into exact null modes.
        # CGLS instead forms a nonnegative curvature and r in the range of Q.
        qp = normalized_q(p)
        pp = jnp.real(jnp.vdot(p, p))
        qq = jnp.real(jnp.vdot(qp, qp))
        pap = qq + base_shift * pp
        resolvable = qq > (8 * jnp.finfo(rhs.real.dtype).eps) ** 2 * pp
        # A data residual in a numerical null space cannot be reduced by more
        # iterations. Its image under Q has a roundoff floor relative to that
        # residual, independently of the size of the original right-hand side.
        data_norm = jnp.real(jnp.vdot(data_residual, data_residual))
        floor = (32 * jnp.finfo(rhs.real.dtype).eps) ** 2 * data_norm
        active_base = (
            (rr > jnp.maximum(rtol * rtol * rhs_norm, floor)) & resolvable & (pap > 0)
        )
        alpha = jnp.where(active_base, rr / jnp.where(pap > 0, pap, 1), 0.0)
        active = active_base & (zeta * zeta * rr > rtol * rtol * rhs_norm)
        # The ratio form avoids multiplying two tiny zetas. Freeze completed
        # shifts, which also prevents underflow in the large-shift tail.
        correction = (alpha * previous_beta / previous_alpha) * (
            1 - zeta / jnp.where(previous_zeta != 0, previous_zeta, 1.0)
        )
        denominator = inverse_scales * (1 + correction) + scaled_delta * alpha
        safe_denominator = jnp.where(active, denominator, 1.0)
        ratio = jnp.where(active, inverse_scales / safe_denominator, 1.0)
        next_zeta = zeta * ratio
        x = x + jnp.where(active, alpha / safe_denominator, 0.0)[:, None] * directions
        data_residual = data_residual - alpha * qp
        r = normalized_q(data_residual) - base_shift * inverse_scales[0] * x[0]
        rr_new = jnp.real(jnp.sum(r.conj() * r, axis=-1))
        beta = jnp.where(active_base, rr_new / jnp.where(rr > 0, rr, 1), 0.0)
        directions = jnp.where(
            active[:, None],
            next_zeta[:, None] * r + (beta * ratio**2)[:, None] * directions,
            directions,
        )
        p = r + beta * p
        return (
            x,
            directions,
            data_residual,
            p,
            jnp.where(active_base, rr_new, 0.0),
            next_zeta,
            jnp.where(active, zeta, previous_zeta),
            jnp.where(active_base, alpha, previous_alpha),
            beta,
        )

    if adaptive:

        def condition(carry):
            count, state = carry
            return (count < maxiter) & (state[4] > rtol * rtol * rhs_norm)

        def step_solve(carry):
            count, state = carry
            return count + 1, iteration(count, state)

        _, solved = jax.lax.while_loop(condition, step_solve, (0, initial))
        solutions = solved[0]
    else:
        solutions = jax.lax.fori_loop(0, maxiter, iteration, initial)[0]
    # Recompute true residuals, rather than reporting only CG's recurrence.
    residual = (
        inverse_scales[:, None] * jax.vmap(apply_a)(solutions)
        + shift_fractions[:, None] * solutions
        - rhs
    )
    relative = jnp.linalg.norm(residual, axis=-1) / jnp.where(
        rhs_norm > 0, jnp.sqrt(rhs_norm), 1
    )
    weights = step / (jnp.sqrt(2.0) * jnp.pi) * jnp.exp(0.25 * log_shifts - log_scales)
    result = jnp.sqrt(safe_bound) * jnp.sum(weights[:, None] * solutions, axis=0)
    return jnp.where(bound > 0, result, jnp.zeros_like(result)), relative
