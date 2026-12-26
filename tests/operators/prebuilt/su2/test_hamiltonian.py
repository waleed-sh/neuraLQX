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


"""Euclidean vertex constraints, adjoint rows and positive quadratic forms."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert.su2 import SU2Hilbert
from neuralqx.lqx import LqxSU2
from neuralqx.operator.prebuilt.su2 import AreaOperator
from neuralqx.operator.prebuilt.su2 import CompilationBudget
from neuralqx.operator.prebuilt.su2 import EuclideanVertexConstraint
from neuralqx.operator.prebuilt.su2 import HolonomyOperator
from neuralqx.operator.prebuilt.su2 import VertexVolumeAction
from neuralqx.operator.prebuilt.su2 import VolumeOperator
from neuralqx.operator.prebuilt.su2.hamiltonian import minimal_vertex_loops

from ...precision import assert_close
from ...precision import tolerance as precision_tolerance


def test_k5_area_volume_and_jit(k5):
    state = jnp.asarray(k5.complete_channels_for_edges([1] * 10))
    area = AreaOperator(k5, (0, 1), area_scale=2)
    _, mel = jax.jit(lambda op, x: op.get_conn_padded(x, use_streaming=False))(
        area, state
    )
    assert_close(mel, [2 * np.sqrt(3)])
    assert_close(AreaOperator(k5, (0, 1), power=2).get_conn_padded(state)[1], [3])
    volume = VolumeOperator(k5, 0)
    matrix = np.asarray(volume.to_dense())
    assert_close(matrix, matrix.T, atol=1e-14)
    assert np.linalg.eigvalsh(matrix).min() > -precision_tolerance(
        single=2e-6, double=1e-13
    )
    v_srq = VolumeOperator(
        k5, 0, method="srq", srq_order=128, srq_step=0.75, solve_maxiter=8
    )
    assert_close(v_srq.to_dense(), matrix, atol=2e-11)


def test_k5_hamiltonian_adjoint_and_cutoff(k5):
    operator = EuclideanVertexConstraint(k5, 0)
    assert len(minimal_vertex_loops(k5, 0)) == 6
    matrix = np.asarray(operator.to_dense())
    assert np.linalg.norm(matrix) > 0.1
    assert_close(operator.adjoint.to_dense(), matrix.conj().T, atol=5e-13)
    assert np.linalg.norm(matrix - matrix.conj().T) > 1e-4
    states = k5.all_states()
    xp, mel = jax.jit(lambda op, x: op.get_conn_padded(x, use_streaming=False))(
        operator, states[:4]
    )
    assert np.asarray(k5.is_valid(xp)).all()
    assert np.isfinite(mel).all()
    assert_close(matrix[:, 0], 0, atol=1e-14)  # vacuum is annihilated
    quadratic = matrix.conj().T @ matrix
    assert np.linalg.eigvalsh(quadratic).min() > -precision_tolerance(
        single=2e-6, double=1e-12
    )
    model = LqxSU2(k5)
    assert len(model.thiemann_quadratic_constraint()) == 5


@pytest.mark.parametrize("adjoint", [False, True])
def test_quadratic_spectrum_has_only_roundoff_sized_negative_eigenvalues(k5, adjoint):
    model = LqxSU2(k5, volume_method="srq", srq_order=128, srq_maxiter=32)
    factors = []
    for vertex in model.graph.vertices:
        op = model.vertex_constraint(vertex)
        matrix = np.asarray(op.to_dense())
        dagger = np.asarray(op.adjoint.to_dense())
        assert_close(dagger, matrix.conj().T, atol=1e-14)
        factors.append(dagger if adjoint else matrix)
    factor = np.concatenate(factors)
    matrix = sum(a.conj().T @ a for a in factors)
    values, vectors = np.linalg.eigh(matrix)
    scale = np.linalg.norm(matrix, 2)
    tolerance = 10 * len(matrix) * np.finfo(values.dtype).eps * scale
    assert np.linalg.norm(matrix - matrix.conj().T, 2) < tolerance
    assert values.min() >= -tolerance
    assert_close(
        values,
        np.sort(np.linalg.svd(factor, compute_uv=False) ** 2),
        atol=tolerance,
        rtol=0,
    )
    # A negative eigenvalue must not imply a negative quadratic form. Evaluate
    # the factor action directly, including the eigensolver's near-null vectors.
    for index in np.flatnonzero(values < 0):
        vector = vectors[:, index]
        norm_squared = np.linalg.norm(factor @ vector) ** 2
        residual = np.linalg.norm(matrix @ vector - values[index] * vector)
        assert 0 <= norm_squared < tolerance
        assert residual < tolerance


def test_resource_limits_are_errors_and_no_experiment_imports(k5):
    with pytest.raises(MemoryError, match="No sectors or channels were discarded"):
        VolumeOperator(
            k5, 0, method="spectral", budget=CompilationBudget(max_sectors=4)
        )
    # Auto constructs only encountered sectors, but still enforces runtime
    # multiplicity and connection budgets rather than silently truncating them.
    VolumeOperator(k5, 0, budget=CompilationBudget(max_sectors=4))
    with pytest.raises(MemoryError, match="No sectors or channels were discarded"):
        VolumeOperator(k5, 0, budget=CompilationBudget(max_sector_dimension=1))
    with pytest.raises(ValueError, match="closed path"):
        HolonomyOperator(k5, (0,))
    with pytest.raises(ValueError, match="no invariant intertwiner"):
        VertexVolumeAction((1, 1, 1), ((0, 1, 2, 1),))
    import sys

    assert not any(name.startswith("volume_experiments") for name in sys.modules)


def test_squared_wrapper_value_and_full_gradient_against_exact_sum(k5):
    from neuralqx.sampler import MetropolisSampler
    from neuralqx.vqs import VariationalState
    from neuralqx.vqs import expect_and_grad

    states = k5.all_states()
    features = states.astype(jnp.float64)

    def apply(params, x):
        # Nontrivial phases expose conjugation/order mistakes while all-state
        # samples remain exactly uniform at b=0.
        return params["b"] * jnp.sum(x, axis=-1) + 0.37j * jnp.sum(x * x, axis=-1)

    def init(key, shape, dtype):
        return {"b": jnp.asarray(0.0)}

    vstate = VariationalState(
        sampler=MetropolisSampler(k5, n_chains=1),
        apply_fn=apply,
        init_fn=init,
        n_samples=states.shape[0],
        seed=0,
        chunk_size=512,
    )
    vstate.samples = states[None, :, :]
    operators = (EuclideanVertexConstraint(k5, 0), EuclideanVertexConstraint(k5, 1))
    matrices = tuple(op.to_dense() for op in operators)

    def exact(b, adjoint=False):
        psi = jnp.exp(apply({"b": b}, features))
        return (
            sum(
                jnp.vdot(
                    (m.conj().T if adjoint else m) @ psi,
                    (m.conj().T if adjoint else m) @ psi,
                ).real
                for m in matrices
            )
            / jnp.vdot(psi, psi).real
        )

    for adjoint in (False, True):
        objectives = [(op.adjoint if adjoint else op).squared() for op in operators]
        stats, gradient = expect_and_grad(vstate, objectives)
        assert_close(stats.mean, exact(0.0, adjoint), atol=2e-13)
        assert_close(gradient["b"], jax.grad(exact)(0.0, adjoint), atol=2e-12)


def test_replacement_recompiles_vertex_and_adjoint(k5):
    volume = VolumeOperator(k5, 0)
    assert_close(volume.replace(vertex=1).to_dense(), VolumeOperator(k5, 1).to_dense())
    operator = EuclideanVertexConstraint(k5, 0)
    assert_close(operator.replace(lapse=2).to_dense(), 2 * operator.to_dense())


def test_multiple_minimal_connecting_paths_are_averaged():
    v = (0, 0, 0)
    a = (1, 0, 0)
    b = (0, 1, 0)
    c = (1, 1, 0)
    d = (1, 1, 1)
    graph = Graph([(v, a), (v, b), (a, c), (c, b), (a, d), (d, b)], is_planar=False)
    hilbert = SU2Hilbert(graph, two_j_max=1)
    # Resolve by coordinates because the graph may canonicalize vertex order.
    from neuralqx.utils.typing import Vertex

    base = Vertex.from_like(v)
    loops = minimal_vertex_loops(hilbert, base)
    assert len(loops) == 2
    assert all(len(item[0]) == 4 and item[3] == 0.5 for item in loops)


@pytest.mark.parametrize("method", ["spectral", "srq"])
def test_cutoff_two_hamiltonian_reciprocal_rows(k5, method):
    hilbert = SU2Hilbert(k5.graph, two_j_max=2)
    state = jnp.asarray(hilbert.complete_channels_for_edges([2] * 10))
    operator = EuclideanVertexConstraint(
        hilbert, 0, volume_method=method, srq_order=128, srq_maxiter=64
    )
    connected, mels = operator.get_conn(state, use_streaming=False)
    assert len(mels) > 0
    assert np.asarray(hilbert.is_valid(connected)).all()
    reverse, reverse_mels = jax.jit(
        lambda op, x: op.get_conn_padded(x, use_streaming=False)
    )(operator.adjoint, connected)
    backward = jnp.sum(
        jnp.where(jnp.all(reverse == state, axis=-1), reverse_mels, 0), axis=-1
    )
    assert_close(backward, mels.conj(), atol=2e-12)


def test_squared_complex_parameter_gradient_both_orderings(k5):
    from neuralqx.sampler import MetropolisSampler
    from neuralqx.vqs import VariationalState

    states = k5.all_states()

    def apply(params, x):
        features = jnp.sum(x, axis=-1) + 0.73j * jnp.sum(x * x, axis=-1)
        return params["z"] * features + 0.37j * jnp.sum(x * x, axis=-1)

    def init(key, shape, dtype):
        return {"z": jnp.asarray(0.0 + 0.0j)}

    vstate = VariationalState(
        sampler=MetropolisSampler(k5, n_chains=1),
        apply_fn=apply,
        init_fn=init,
        n_samples=len(states),
        seed=4,
        chunk_size=512,
    )
    vstate.samples = states[None, :, :]
    h = EuclideanVertexConstraint(k5, 0)
    for operator in (h, h.adjoint):
        matrix = operator.to_dense()

        def exact(z, matrix=matrix):
            psi = jnp.exp(apply({"z": z}, states))
            return (jnp.vdot(matrix @ psi, matrix @ psi) / jnp.vdot(psi, psi)).real

        stats, grad = vstate.expect_and_grad([operator.squared()])
        assert_close(stats.mean, exact(0j), atol=1e-13)
        # Optimizer convention is dE/dRe(z) + i dE/dIm(z), conjugate of JAX grad.
        assert_close(grad["z"], jax.grad(exact)(0j).conj(), atol=5e-12)
