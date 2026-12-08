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


"""Symbolic kernels on every native Hilbert space representation."""

import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.graph import K5Graph
from neuralqx.hilbert import ExplicitLocalSpace
from neuralqx.hilbert import HeterogeneousDiscreteHilbert
from neuralqx.hilbert import HeterogeneousLocalSpace
from neuralqx.hilbert import HomogeneousDiscreteHilbert
from neuralqx.hilbert import LocalRange
from neuralqx.hilbert import SU2Hilbert
from neuralqx.hilbert import SU2PeterWeylHilbert
from neuralqx.hilbert import U1GaugeInvariantHilbert
from neuralqx.hilbert import U1Hilbert
from neuralqx.hilbert import VectorRange
from neuralqx.operator import ComputationalOperator
from neuralqx.operator import symbolic as sym
from neuralqx.operator.prebuilt.su2 import AreaOperator

from .reference import fock_space
from .reference import homogeneous_space
from .reference import site_graph


def triangle():
    return Graph(
        [((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (0, 1, 0)), ((0, 1, 0), (0, 0, 0))],
        is_planar=True,
    )


def spaces():
    graph = triangle()
    return [
        HomogeneousDiscreteHilbert(graph, LocalRange(-1, 1, 3)),
        HomogeneousDiscreteHilbert(graph, ExplicitLocalSpace((-2.5, 0.5, 4.0))),
        HomogeneousDiscreteHilbert(graph, VectorRange(LocalRange(0, 1, 2), 2)),
        HomogeneousDiscreteHilbert(
            graph, LocalRange(0, 1, 2), edges=False, vertices=True
        ),
        HeterogeneousDiscreteHilbert(
            graph,
            HeterogeneousLocalSpace(
                edge=LocalRange(0, 1, 2),
                edge_spaces={1: ExplicitLocalSpace((-3, 2, 7))},
                vertex=LocalRange(-1, 1, 3),
            ),
        ),
        U1Hilbert(graph, cutoff=1, gauge_dimensions=2),
        U1GaugeInvariantHilbert(graph, cutoff=1, auto_constraint=True),
        SU2Hilbert(K5Graph(), two_j_max=1, exact=True),
        SU2Hilbert(K5Graph(), two_j_max=1, exact=False),
        SU2PeterWeylHilbert(graph, two_j_max=1),
    ]


@pytest.mark.parametrize("space", spaces(), ids=lambda space: type(space).__name__)
def test_native_space_diagonal_jit_streaming_and_pytree(space):
    states = space.random_state(jax.random.key(3), size=(2, 3))
    op = (
        sym.SymbolicDiscreteJaxOperator(space, "quadratic", hermitian=True)
        .for_each_site("i")
        .emit(matrix_element=sym.site("i").value.pow(2))
        .compile()
    )
    assert isinstance(op, ComputationalOperator)
    assert op.is_diagonal
    assert op.adjoint is op
    assert sym.LOWERING_REGISTRY.target_names == ("neuralqx",)
    xp, m = jax.jit(lambda a, x: a.get_conn_padded(x))(op, states)
    np.testing.assert_allclose(m.sum(axis=-1), np.asarray(states**2).sum(axis=-1))
    assert bool(jnp.all(space.is_valid(xp)))
    xp_stream, m_stream = op.get_conn_padded(states, use_streaming=True, chunk_size=4)
    np.testing.assert_array_equal(xp_stream, xp)
    np.testing.assert_allclose(m_stream, m)


@pytest.mark.parametrize("optimized", [False, True])
def test_modular_updates_follow_each_local_basis(optimized):
    hi = HeterogeneousDiscreteHilbert(
        site_graph(3),
        HeterogeneousLocalSpace(
            edge_spaces={
                0: LocalRange(-1, 2, 2),
                1: ExplicitLocalSpace((-4, 0, 7)),
                2: LocalRange(1.5, -0.5, 3),
            }
        ),
    )
    states = hi.all_states()
    op = (
        sym.SymbolicDiscreteJaxOperator(hi, "cycles")
        .for_each_site("i")
        .emit(sym.shift_mod("i", 1), matrix_element=1)
        .compile(optimize_kernels=optimized)
    )
    matrix = np.asarray(op.to_dense())
    expected = np.zeros_like(matrix)
    rows = np.asarray(states)
    lookup = {tuple(row): i for i, row in enumerate(rows)}
    for i, state in enumerate(rows):
        for site, local in enumerate(hi.local_spaces):
            values = local.all_values().tolist()
            target = state.copy()
            target[site] = values[(values.index(state[site]) + 1) % len(values)]
            expected[i, lookup[tuple(target)]] += 1
    np.testing.assert_allclose(matrix, expected)
    np.testing.assert_allclose(op.adjoint.to_dense(), expected.conj().T)
    assert op.adjoint.adjoint is op


def test_su2_area_and_channel_transitions_match_independent_rows():
    hi = SU2Hilbert(K5Graph(), two_j_max=1, exact=True)
    j = sym.site("e").value / 2
    area = (
        sym.SymbolicDiscreteJaxOperator(hi, "area", hermitian=True)
        .for_each(("e",), over=[(e,) for e in range(hi.n_edges)])
        .emit(matrix_element=(j * (j + 1)).sqrt())
        .compile()
    )
    np.testing.assert_allclose(
        area.to_dense(), AreaOperator(hi, tuple(range(hi.n_edges))).to_dense()
    )
    channel = hi.n_edges
    incident = hi.graph_metadata.incident_edges_by_vertex[0]
    builder = sym.SymbolicDiscreteJaxOperator(
        hi, "channel_flip", hermitian=True
    ).globally()
    for edge in incident:
        builder.where(sym.source_index(edge) == 1)
    flip = builder.emit(
        sym.write(channel, 2 - sym.source_index(channel)), matrix_element=1
    ).compile()
    basis = np.asarray(hi.all_states())
    expected = np.zeros((len(basis), len(basis)))
    lookup = {tuple(row): i for i, row in enumerate(basis)}
    for i, state in enumerate(basis):
        if np.all(state[list(incident)] == 1):
            target = state.copy()
            target[channel] = 2 - target[channel]
            expected[i, lookup[tuple(target)]] = 1
    np.testing.assert_allclose(flip.to_dense(), expected)
    xp, _ = flip.get_conn_padded(hi.all_states())
    assert bool(jnp.all(hi.is_valid(xp)))


def test_nonhermitian_adjoint_uses_local_support_on_nonindexable_space():
    hi = fock_space(2, N=32)
    assert not hi.is_indexable
    op = (
        sym.SymbolicDiscreteJaxOperator(hi, "lower_row", dtype="complex128")
        .globally()
        .where(sym.source_index(0) < 2)
        .emit(sym.shift(0, 1), matrix_element=1j * (sym.source_index(0) + 1))
        .compile()
    )
    state = jnp.zeros(hi.size, dtype=hi.dtype).at[0].set(2)
    xp, m = jax.jit(lambda a, x: a.get_conn_padded(x))(op.adjoint, state)
    assert op.adjoint.max_conn_size == 3
    active = np.asarray(m) != 0
    assert np.asarray(xp)[active, 0].tolist() == [1]
    np.testing.assert_allclose(np.asarray(m)[active], [-2j])


def test_adjoint_overlapping_supports_on_constrained_space():
    hi = fock_space(1, N=3, n_particles=1)
    op = (
        sym.SymbolicOperatorBuilder(hi, "overlapping", dtype="complex128")
        .globally()
        .emit(matrix_element=1j)
        .emit(sym.swap(0, 1), matrix_element=2 + 3j)
        .emit(sym.swap(1, 2), matrix_element=sym.source_index(0) + 2j)
        .compile()
    )
    np.testing.assert_allclose(
        op.adjoint.to_dense(), np.asarray(op.to_dense()).conj().T
    )
    xp, _ = op.adjoint.get_conn_padded(hi.all_states())
    assert bool(jnp.all(hi.is_valid(xp)))


def test_explicit_adjoint_and_native_struct_replacement():
    hi = fock_space(1, N=17)
    builder = sym.SymbolicOperatorBuilder(hi, "wide", dtype="complex128").globally()
    update = sym.identity()
    for i in range(hi.size):
        update = update.shift_mod(i, 1)
    forward = builder.emit(update, matrix_element=1j).compile()
    with pytest.raises(ValueError, match="local candidates"):
        _ = forward.adjoint
    reverse = (-1 * builder.build()).compile()
    paired = forward.with_adjoint(reverse)
    assert paired is not forward
    assert paired.adjoint is reverse
    state = jnp.zeros(hi.size, dtype=hi.dtype)
    xp, weights = jax.jit(lambda op, x: op.adjoint.get_conn_padded(x))(paired, state)
    np.testing.assert_array_equal(xp, jnp.ones((1, hi.size)))
    np.testing.assert_allclose(weights, [-1j])
    replaced = forward.replace(_name="renamed")
    assert replaced.name == "renamed"
    np.testing.assert_allclose(replaced.get_conn_padded(state)[1], [1j])
    parameterized = forward.with_adjoint(jnp.asarray(3.0) * reverse)
    leaves, structure = jax.tree_util.tree_flatten(parameterized)
    assert len(leaves) == 1
    derivative = jax.grad(
        lambda scale: jnp.imag(
            jax.tree_util.tree_unflatten(structure, [scale])
            .adjoint.get_conn_padded(state)[1]
            .sum()
        )
    )(leaves[0])
    np.testing.assert_allclose(derivative, -1.0)
    with pytest.raises(TypeError, match="compiled"):
        forward.with_adjoint(builder.build())
    with pytest.raises(ValueError, match="same Hilbert space"):
        forward.with_adjoint(
            sym.SymbolicOperatorBuilder(fock_space(1), "other")
            .globally()
            .emit(matrix_element=1)
            .compile()
        )


def test_large_local_ranges_do_not_require_materialized_domains(monkeypatch):
    # Exceed the significand of the configured float type while every valid
    # charge remains representable in the corresponding integer dtype.
    start = 2**55 + 1 if jax.config.x64_enabled else 2**24 + 1
    dtype = "int64" if jax.config.x64_enabled else "int32"
    hi = homogeneous_space(LocalRange(start, 2, 1000000000, dtype=dtype))

    def forbidden(*args, **kwargs):
        raise AssertionError("A large arithmetic range must not be materialized")

    monkeypatch.setattr(LocalRange, "all_values", forbidden)
    compiler = sym.SymbolicCompiler(
        options=sym.SymbolicCompilerOptions(diagnostics_enabled=False)
    )
    op = (
        sym.SymbolicOperatorBuilder(hi, "large_range")
        .globally()
        .emit(sym.shift_mod(0, 1), matrix_element=1)
        .compile(compiler=compiler)
    )
    first = hi.local_space.start
    states = jnp.asarray(
        [[first], [first + 2], [first + 2 * (hi.local_space.size - 1)]], dtype
    )
    xp, _ = jax.jit(op.get_conn_padded)(states)
    np.testing.assert_array_equal(xp[:, 0, 0], [first + 2, first + 4, first])


def test_fresh_import_and_execution_block_external_packages():
    code = """
import sys
import importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'netket', 'nkdsl'}:
            raise AssertionError('External dependency imported: ' + fullname)
sys.meta_path.insert(0, Block())
from neuralqx.operator import symbolic as s
from neuralqx.graph import Graph
from neuralqx.hilbert import HomogeneousDiscreteHilbert, LocalRange
hi = HomogeneousDiscreteHilbert(Graph([((0,0,0),(1,0,0))], is_planar=True), LocalRange(0,1,2))
op = s.SymbolicDiscreteJaxOperator(hi).for_each_site('i').emit(matrix_element=s.site('i').value).compile()
assert op.to_dense().tolist() == [[0.,0.],[0.,1.]]
assert s.LOWERING_REGISTRY.target_names == ('neuralqx',)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stdout + result.stderr
