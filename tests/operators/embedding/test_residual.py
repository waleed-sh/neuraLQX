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


"""Embedded matrix action, residual norms and their exact derivatives."""

from itertools import combinations

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx import graph
from neuralqx import hilbert
from neuralqx import operator
from neuralqx import sampler
from neuralqx import vqs
from neuralqx.operator.residual_proposal import draw_outputs
from neuralqx.utils.struct import field
from neuralqx.vqs.estimators.residual_covered import _lookup

from ..precision import assert_close
from ..precision import tolerance


class MatrixRows(operator.ComputationalOperator):
    """Small opaque row kernel with independently supplied reverse coefficients."""

    matrix: object
    reverse: object
    certified: bool = field(static=True, default=False)
    dtype = property(lambda self: self.matrix.dtype)
    max_conn_size = property(lambda self: self.matrix.shape[1])
    is_hermitian = property(lambda self: False)
    adjoint = property(
        lambda self: self.replace(matrix=self.reverse, reverse=self.matrix)
    )

    def residual_output_support(self):
        return operator.ReciprocalSupport() if self.certified else None

    def _get_conn_padded_kernel(self, x):
        return jnp.arange(self.max_conn_size, dtype=x.dtype)[:, None], self.matrix[x[0]]


class CompactMatrixRows(MatrixRows):
    """Include invalid labels in zero-valued padding to catch accidental lookups."""

    def get_conn_compact(self, x):
        labels, c = self.get_conn_padded(x, use_streaming=False)
        owners = jnp.repeat(jnp.arange(len(x), dtype=jnp.int32), c.shape[1])
        return (
            jnp.where((c != 0)[..., None], labels, -999).reshape(-1, 1),
            c.reshape(-1),
            owners,
        )


def domain(size):
    g = graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    return hilbert.HomogeneousHilbert(g, hilbert.LocalRange(0, 1, size))


def encode(x):
    return jnp.array([4, 0, 6, 2], dtype=x.dtype)[x]


def decode(y):
    return jnp.array([1, 0, 3, 0, 0, 0, 2, 0], dtype=y.dtype)[jnp.clip(y, 0, 7)]


def amplitudes(p, x):
    i = x[..., 0]
    z = p["a"][i] + 1j * p["b"][i]
    return jnp.where(i == 2, -jnp.inf + 0j, z)


def matrix_problem(mode="opaque", compact=False, n=12, probes=1, part="all"):
    """Embed a four-state model with an exact node into a complex eight-state action."""
    src, tgt = domain(4), domain(8)
    E = hilbert.BasisEmbedding(src, tgt, encode=encode, decode=decode)
    rng = np.random.default_rng(719)
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    a[rng.uniform(size=a.shape) < 0.5] = 0
    a[7, 4] = 2 + 0.75j
    rev = a.conj().T.copy()
    # Drop physical support and add one spurious reverse connection.
    if mode != "certified":
        rev[:, 7] = 0
        rev[0, :] = 0
        rev[4, 3] = 3 - 1j
    op = (CompactMatrixRows if compact else MatrixRows)(
        tgt, jnp.array(a), jnp.array(rev), mode == "certified"
    )
    kwargs = {}
    if mode == "structural":
        kwargs["output_proposal"] = operator.SiteSupport(tgt, ((0,),))
    spec = operator.FullResidual(op, E, part=part, n_probes=probes, **kwargs)
    p = {
        "a": jnp.array([0.22, -0.13, 0.19, -0.25]),
        "b": jnp.array([0.3, -0.24, 0.2, 0.4]),
    }
    points = jnp.arange(n, dtype=jnp.int32)[:, None] % 4
    chain = sampler.MetropolisLocal(
        src, n_chains=2, importance_sampling=sampler.ImportanceSampling(adaptive=False)
    )
    state = vqs.VariationalState(
        chain, apply_fn=amplitudes, parameters=p, n_samples=n, seed=731
    )
    samples = points.reshape(2, -1, 1)
    state.set_samples(samples, log_density=jnp.zeros(samples.shape[:-1]))
    emb = jnp.array([4, 0, 6, 2])
    inside = jnp.any(jnp.arange(8)[:, None] == emb, axis=1)
    region = (
        inside
        if part == "retained"
        else ~inside if part == "outgoing" else jnp.ones(8, bool)
    )

    def reference(p):
        psi = jnp.exp(amplitudes(p, jnp.arange(4)[:, None]))
        acted = jnp.asarray(a)[:, emb] @ psi
        return jnp.sum(jnp.where(region, abs(acted) ** 2, 0)) / jnp.sum(abs(psi) ** 2)

    return state, spec, reference


def assert_tree(a, b, rtol=3e-12):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        assert_close(x, y, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("compact", (False, True))
@pytest.mark.parametrize("part", ("all", "retained", "outgoing"))
def test_public_residual_and_derivatives(compact, part):
    state, op, ref = matrix_problem("opaque", compact, n=12, probes=None, part=part)
    e, g = state.expect_and_grad(op)
    re, rg = jax.value_and_grad(ref)(state.parameters)
    assert_close(e.mean, re, rtol=2e-14)
    assert_tree(g, rg)


def test_output_occurrences_share_only_the_physical_row():
    states = jnp.array([[2], [2], [4], [4], [2], [0]], jnp.int32)
    coef = jnp.array([0.5 + 1j, 0, 2j, 3j, -1j, 0])
    rows = jnp.array([0, 0, 0, 1, 1, 1])
    queries = jnp.array([[2], [4], [4], [2], [1], [2]])
    outputs = jnp.array([0, 0, 1, 1, 1, 0])
    for ranges in (None, ((0, 1, 5),)):
        got = _lookup(states, coef, rows, queries, outputs, direct=False, ranges=ranges)
        np.testing.assert_equal(np.array(got), [0.5 + 1j, 2j, 3j, -1j, 0, 0.5 + 1j])


def test_defensive_probability_and_empty_columns():
    state, op, _ = matrix_problem("opaque", n=256, probes=5)
    x = op.embedding.embed(state.samples.reshape(-1, 1))
    y, w = draw_outputs(
        op.resolved_output_proposal,
        op.embedding,
        x,
        jax.random.key(12),
        0,
        probes=5,
        part="all",
    )
    src = np.repeat(np.asarray(x[:, 0]), 5)
    y = np.asarray(y)[:, 0]
    active = np.asarray(op.operator.reverse)[src] != 0
    d = active.sum(axis=1)
    fraction = np.where(d == 0, 1.0, 1 / 16)
    q = fraction / 8 + (1 - fraction) * active[np.arange(len(y)), y] / np.maximum(1, d)
    assert_close(np.exp(-np.asarray(w)) / 5, q, rtol=2e-14)
    assert np.any(y == 7) and np.any(d == 0)


def test_constrained_sites_overlaps_and_known_zero():
    constraint = hilbert.CallableDiscreteConstraint(lambda x: x.sum(axis=-1) % 2 == 0)
    g = graph.Graph([((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (2, 0, 0))], is_planar=True)
    h = hilbert.HomogeneousHilbert(
        g, hilbert.LocalRange(-1, 1, 3), constraint=constraint
    )
    E = hilbert.BasisEmbedding(h, h)
    support = operator.SiteSupport(h, ((0,), (1,)))
    x = jnp.tile(jnp.array([[-1, -1]], dtype=jnp.int32), (80, 1))
    y, weight = draw_outputs(support, E, x, jax.random.key(4), 0, probes=4, part="all")
    active = np.isfinite(weight)
    joined = np.all(np.array(y) == [-1, -1], axis=1)
    q = np.where(joined, 1 / 3, 1 / 6)
    assert (~active).any() and joined[active].any()
    assert_close(np.exp(-np.asarray(weight)[active]) / 4, q[active], rtol=1e-14)
    y, w = draw_outputs(
        support, E, x[:2], jax.random.key(1), 0, probes=None, part="outgoing"
    )
    assert np.all(np.isneginf(w))


def test_sum_product_and_scalar_propagate_covers():
    state, spec, _ = matrix_problem("certified", n=12, probes=None)
    a = spec.operator
    b = a.replace(matrix=a.matrix.T, reverse=a.matrix.conj())
    cases = [
        (operator.SumOperator((a, b)), a.matrix + b.matrix),
        (operator.ProductOperator((a, b)), a.matrix @ b.matrix),
        (operator.ScaledOperator(a, 2j), 2j * a.matrix),
    ]

    for op, matrix in cases:
        full = operator.FullResidual(op, spec.embedding, n_probes=None)
        stats, g = state.expect_and_grad(full)

        def ref(p, matrix=matrix):
            x = jnp.arange(4, dtype=jnp.int32)[:, None]
            psi = jnp.exp(amplitudes(p, x))
            return jnp.sum(
                abs(matrix[:, spec.embedding.embed(x)[:, 0]] @ psi) ** 2
            ) / jnp.sum(abs(psi) ** 2)

        e, gr = jax.value_and_grad(ref)(state.parameters)
        assert_close(stats.mean, e, rtol=1e-12)
        # A product accumulates complex rows before subtracting the normalization
        # derivative. The two large terms can cancel in a small component.
        assert_tree(g, gr, rtol=tolerance(single=8e-6, double=3e-12))


def test_zero_rows_and_exact_interference():
    state, spec, _ = matrix_problem("opaque", n=16, probes=None)
    for matrix in (jnp.zeros_like(spec.operator.matrix), spec.operator.matrix * 1e-110):
        op = spec.operator.replace(matrix=matrix)
        obj = operator.FullResidual(op, spec.embedding, n_probes=None)
        e, g = state.expect_and_grad(obj)
        assert np.isfinite(e.mean)
        assert all(np.isfinite(v).all() for v in jax.tree.leaves(g))
        if not bool(jnp.any(matrix)):
            assert float(e.mean) == 0
            assert all(np.array_equal(a, np.zeros_like(a)) for a in jax.tree.leaves(g))


def test_sector_support_on_a_different_graph():
    from neuralqx.lqx import LqxSU2

    pts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    graph4 = graph.Graph(list(combinations(pts, 2)), is_planar=False)
    h = hilbert.SU2Hilbert(graph4, two_j_max=2, exact=False)
    op = LqxSU2(h, hamiltonian_backend="sector").vertex_constraint(
        h.layout.vertex_ids[0], adjoint=True
    )
    x = jnp.asarray([[2] * h.n_edges, [0] * h.n_edges], jnp.int32)
    sup = op.residual_output_support()
    y, valid = sup.rows(x)
    for origin, labels, mask in zip(x, y, valid, strict=True):
        allowed = {tuple(k) for k in np.asarray(labels)[np.asarray(mask)]}
        actual, _ = op.adjoint.get_conn(origin)
        assert {tuple(k) for k in np.asarray(actual)} <= allowed
        assert np.all(h.is_valid(np.asarray(labels)[np.asarray(mask)]))


@pytest.mark.integration
def test_su2_sector_residual_matches_independent_two_ket_gram_matrix():
    """The two source kets have a shared output with asymmetric numerical support."""
    from neuralqx.lqx import LqxSU2

    g = graph.K5Graph(non_planar=True, random_embedding=True, random_embedding_seed=123)
    h = hilbert.SU2Hilbert(g, two_j_max=2, exact=False)
    vertex = h.layout.vertex_ids[1]
    kets = jnp.array(
        [
            [1, 2, 1, 2, 1, 2, 2, 2, 1, 1, 3, 0, 3, 1, 0],
            [2, 1, 1, 2, 2, 1, 1, 2, 1, 2, 3, 2, 3, 0, 1],
        ],
        dtype=jnp.int32,
    )

    # Only two rows of H are needed for the reference Gram matrix of H-dagger.
    table = LqxSU2(h, hamiltonian_backend="table").vertex_constraint(vertex)
    labels, coefficients = map(
        np.asarray, table.get_conn_padded(kets, use_streaming=False)
    )
    destinations, index = np.unique(
        labels.reshape(-1, h.size), axis=0, return_inverse=True
    )
    rows = np.zeros((len(kets), len(destinations)), dtype=coefficients.dtype)
    np.add.at(
        rows,
        (np.arange(len(kets))[:, None], index.reshape(coefficients.shape)),
        coefficients,
    )
    gram = jnp.asarray(rows @ rows.conj().T)

    def log_amplitude(p, x):
        match = jnp.all(x[..., None, :] == kets, axis=-1)
        logs = p["a"] + 1j * p["b"]
        return jnp.where(
            jnp.any(match, axis=-1), logs[jnp.argmax(match, axis=-1)], -jnp.inf + 0j
        )

    def reference(p):
        amplitudes = jnp.exp(p["a"] + 1j * p["b"])
        return (
            jnp.vdot(amplitudes, gram @ amplitudes).real
            / jnp.vdot(amplitudes, amplitudes).real
        )

    physical = LqxSU2(h, hamiltonian_backend="sector").vertex_constraint(
        vertex, adjoint=True
    )
    objective = operator.FullResidual(
        physical, hilbert.BasisEmbedding(h, h), n_probes=None
    )
    chain = sampler.MetropolisSU2(
        h,
        n_chains=2,
        sweep_size=1,
        importance_sampling=sampler.ImportanceSampling(adaptive=False),
    )
    p = {"a": jnp.array([0.0, -0.1]), "b": jnp.array([0.0, 0.3])}
    state = vqs.VariationalState(
        chain, apply_fn=log_amplitude, parameters=p, n_samples=2, seed=7
    )
    state.set_samples(kets[:, None], log_density=jnp.zeros((2, 1)))
    measured, gradient = state.expect_and_grad(objective)
    value, expected = jax.value_and_grad(reference)(p)
    assert_close(measured.mean, value, rtol=2e-13)
    assert_tree(gradient, expected, rtol=2e-14)


def test_shared_sparse_coefficients_duplicates_and_transpose():
    from scipy.sparse import coo_matrix

    h = domain(4)
    m = coo_matrix(
        ([2j, -2j, 3 + 1j, 0.5j, -2.0, 1j], ([0, 0, 1, 1, 3, 3], [2, 2, 3, 3, 0, 1])),
        shape=(4, 4),
    )
    a = operator.SparseMatrixOperator.from_scipy(h, m)
    assert len(a.data) == 3 and a.adjoint.data is a.data
    for op, ref in ((a, m.toarray()), (a.adjoint, m.toarray().conj().T)):
        np.testing.assert_array_equal(np.asarray(op.to_dense()), ref)
        obj = operator.FullResidual(op, hilbert.BasisEmbedding(h, h))
        assert isinstance(obj.resolved_output_proposal, operator.ReciprocalSupport)
    empty = operator.SparseMatrixOperator.from_scipy(h, coo_matrix((4, 4)))
    np.testing.assert_equal(np.array(empty.to_dense()), np.zeros((4, 4)))


def test_replacing_action_rebinds_automatic_support():
    _, op, _ = matrix_problem("opaque", n=8, probes=1)
    assert op.output_proposal is None
    changed = op.replace(operator=op.operator.replace(certified=True))
    assert isinstance(changed.resolved_output_proposal, operator.ReciprocalSupport)
    state, s, _ = matrix_problem("opaque", n=8, probes=None)
    bad = np.asarray(s.operator.matrix).copy()
    bad[7, 4] = np.nan
    value, _ = state.expect_and_grad(
        s.replace(operator=s.operator.replace(matrix=jnp.asarray(bad)))
    )
    assert np.isnan(value.mean)


def test_forward_only_operator_and_restricted_action():
    class ForwardOnly(MatrixRows):
        @property
        def adjoint(self):
            raise NotImplementedError

    state, op, ref = matrix_problem("opaque", n=12, probes=None)
    a = ForwardOnly(op.operator.hilbert, op.operator.matrix, op.operator.reverse)
    spec = operator.FullResidual(
        a,
        op.embedding,
        n_probes=None,
        output_proposal=operator.SiteSupport(a.hilbert, ((0,),)),
    )
    result, g = state.expect_and_grad(spec)
    e, gr = jax.value_and_grad(ref)(state.parameters)
    assert_close(result.mean, e, rtol=2e-14)
    assert_tree(g, gr)
    only = operator.FullResidual(a, op.embedding, n_probes=2)
    assert only.resolved_output_proposal.reverse is None
    with pytest.raises(ValueError, match="complete output cover"):
        operator.FullResidual(a, op.embedding, n_probes=None)
    wrapped = operator.EmbeddedOperator(
        op.operator.replace(certified=True), op.embedding
    )
    assert isinstance(wrapped.residual_output_support(), operator.ReciprocalSupport)


def test_multisite_draws_use_local_domains_without_ranking():
    from neuralqx.hilbert import CallableDiscreteConstraint

    edges = [((i, 0, 0), (i + 1, 0, 0)) for i in range(96)]
    h = hilbert.HomogeneousHilbert(
        graph.Graph(edges, is_planar=True),
        hilbert.LocalRange(0, 1, 2),
        constraint=CallableDiscreteConstraint(lambda a: a.sum(axis=-1) % 2 == 0),
    )
    assert not h.is_indexable
    cover = operator.SiteSupport(h, (tuple(range(96)),))
    origins = jnp.zeros((64, 96), jnp.int32)
    y, w = draw_outputs(
        cover,
        hilbert.BasisEmbedding(h, h),
        origins,
        jax.random.key(773),
        0,
        probes=1,
        part="all",
    )
    valid = np.isfinite(w)
    assert 0 < valid.sum() < 64 and np.all(h.is_valid(y))
    assert_close(np.asarray(w)[valid], 96 * np.log(2), rtol=1e-14)


def test_explicit_reverse_does_not_inherit_the_forward_certificate():
    from neuralqx.operator.symbolic.core.adjoint import ExplicitAdjointOperator

    state, spec, ref = matrix_problem("certified", n=8, probes=None)
    forward = spec.operator
    unrelated = forward.replace(matrix=jnp.zeros_like(forward.matrix))
    wrapped = ExplicitAdjointOperator(forward.hilbert, forward, unrelated)
    measured, gradient = state.expect_and_grad(spec.replace(operator=wrapped))
    value, expected = jax.value_and_grad(ref)(state.parameters)
    assert_close(measured.mean, value, rtol=2e-14)
    assert_tree(gradient, expected)


@pytest.mark.parametrize("compact", (False, True))
def test_public_expectation_and_gradient_replay_across_block_sizes(compact):
    state, spec, _ = matrix_problem("structural", compact, n=64, probes=2)
    key = jax.random.PRNGKey(145)
    reference = None
    for block in (1, 7, 64):
        objective = spec.replace(connection_chunk_size=block)
        state._estimator_key = key
        estimate = state.expect(objective)
        state._estimator_key = key
        differentiated, gradient = state.expect_and_grad(objective)
        assert_close(estimate.mean, differentiated.mean, rtol=2e-13)
        pair = (differentiated.mean, gradient)
        if reference is None:
            reference = pair
        else:
            assert_tree(pair, reference)
