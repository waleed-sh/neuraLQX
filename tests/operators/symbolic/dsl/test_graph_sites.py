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


"""Physical incidence, graph-site reads and updates through the public DSL."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.graph import K5Graph
from neuralqx.hilbert import HeterogeneousDiscreteHilbert
from neuralqx.hilbert import HeterogeneousLocalSpace
from neuralqx.hilbert import HomogeneousDiscreteHilbert
from neuralqx.hilbert import LocalRange
from neuralqx.hilbert import SU2Hilbert
from neuralqx.hilbert import SU2PeterWeylHilbert
from neuralqx.hilbert import U1GaugeInvariantHilbert
from neuralqx.hilbert import U1Hilbert
from neuralqx.hilbert import VectorRange
from neuralqx.hilbert.su2.layout import SpinNetworkCoord
from neuralqx.operator import symbolic as sym
from neuralqx.operator.symbolic.errors import SymbolicCompilerError
from neuralqx.utils.typing import Edge
from neuralqx.utils.typing import Loop
from neuralqx.utils.typing import Vertex

A, B, C, D = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)


def gauss(space, vertex):
    graph = space.graph
    return (
        sym.SymbolicOperatorBuilder(space, "Gauss", hermitian=True)
        .for_each("e_in", over=graph.edges_to(vertex))
        .named("Incoming edges sum")
        .emit(sym.identity(), matrix_element=sym.site("e_in").value)
        .for_each("e_out", over=graph.edges_from(vertex))
        .named("Outgoing edges sum")
        .emit(matrix_element=-sym.site("e_out").value)
        .compile()
    )


def check_gauss(space, states):
    graph = space.graph
    # Each stored link carries one unit out of its start and into its end.
    # Accumulate both entries so self-loops cancel and parallel keys stay distinct.
    incidence = np.zeros((graph.n_vertices, graph.n_edges), dtype=int)
    for column, edge in enumerate(graph.edges):
        incidence[graph.vertices.index(edge.start), column] -= 1
        incidence[graph.vertices.index(edge.end), column] += 1
    expected = np.asarray(states) @ incidence.T
    measured = []
    for vertex in graph.vertices:
        op = gauss(space, vertex)
        assert op.is_diagonal and op.is_hermitian
        targets, mels = jax.jit(op.get_conn_padded)(states)
        active = np.asarray(mels) != 0
        source = np.broadcast_to(np.asarray(states)[..., None, :], targets.shape)
        np.testing.assert_array_equal(np.asarray(targets)[active], source[active])
        measured.append(np.asarray(mels).sum(axis=-1))
    np.testing.assert_array_equal(np.stack(measured, axis=-1), expected)
    np.testing.assert_array_equal(np.sum(measured, axis=0), 0)


def test_k5_gauss_on_physical_states_and_isolated_unit_fluxes():
    graph = K5Graph()
    space = U1GaugeInvariantHilbert(graph, 1, 1, 1, auto_constraint=True)
    physical = space.random_state(jax.random.key(12), size=(2, 4))
    assert jnp.all(space.is_valid(physical))
    assert any(not graph.edges_to(v) for v in graph.vertices)
    assert any(not graph.edges_from(v) for v in graph.vertices)
    check_gauss(space, physical)
    # An incidence column exposes a sign or site mix-up even on a graph
    # where a closed flux configuration has zero divergence at every vertex.
    fluxes = jnp.eye(graph.n_edges, dtype=space.dtype)
    check_gauss(U1Hilbert(graph, cutoff=1), jnp.stack([fluxes, -fluxes]))


def test_parallel_keys_and_a_self_loop_have_their_own_fluxes():
    graph = Graph([(A, A, 0), (A, B, 0), (A, B, 1), (C, B, 0)], is_planar=True)
    space = U1Hilbert(graph, cutoff=1)
    check_gauss(space, jnp.eye(graph.n_edges, dtype=space.dtype))


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("dedup", [False, True])
def test_empty_domain_is_an_additive_zero(optimized, dedup):
    space = U1Hilbert(Graph([(A, B)], is_planar=True), cutoff=1)
    source = space.all_states()
    builder = (
        sym.SymbolicOperatorBuilder(space, "empty")
        .for_each("edge", over=iter(()))
        .emit(sym.shift("edge", 1), matrix_element=sym.site("edge").value)
        .emit(matrix_element=42)
    )
    options = dict(optimize_kernels=optimized, deduplicate_connected_components=dedup)
    zero = builder.compile(**options)
    np.testing.assert_array_equal(zero.to_dense(), np.zeros((3, 3)))
    _, mels = zero.get_conn_padded(source, use_streaming=True, chunk_size=2)
    np.testing.assert_array_equal(mels, 0)
    plus_identity = builder.globally().emit(matrix_element=2).compile(**options)
    np.testing.assert_array_equal(plus_identity.to_dense(), 2 * np.eye(3))


@pytest.mark.parametrize("domain", [[], [0]])
def test_iterator_names_are_scoped_even_if_the_domain_is_empty(domain):
    graph = Graph([(A, B)], is_planar=True)
    builder = sym.SymbolicOperatorBuilder(U1Hilbert(graph, cutoff=1), "scope")
    builder.for_each("e_in", over=graph.edges).emit(matrix_element=1)
    with pytest.raises(SymbolicCompilerError, match=r"e_in.*not bound"):
        builder.for_each("e_out", over=domain).emit(
            matrix_element=-sym.site("e_in").value
        ).compile()


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize(
    ("name", "target"),
    [
        ("shift", [2, -1, 0]),
        ("shift_mod", [-2, -1, 0]),
        ("hop", [0, -1, 1]),
        ("write", [-1, -1, 0]),
        ("swap", [0, -1, 1]),
        ("permute", [-1, 0, 1]),
        ("affine", [1, 2, 0]),
        ("scatter", [0, -1, 1]),
    ],
)
def test_native_update_targets_and_source_and_emitted_coefficients(
    name, target, optimized
):
    space = U1Hilbert(Graph([(A, B), (B, C), (C, A)], is_planar=True), cutoff=2)
    a, b, c = space.graph.edges
    # Resolve a reversed link using the same physical flux coordinate.
    reverse = Edge(a.end, a.start, a.key)
    updates = {
        "shift": sym.shift(reverse, 1),
        "shift_mod": sym.shift_mod(a, 2),
        "hop": sym.hop(a, c),
        "write": sym.write(a, sym.site(b).value),
        "swap": sym.swap(sym.emitted(reverse), c),
        "permute": sym.permute(a, b, c),
        "affine": sym.affine(b, scale=-1, bias=sym.site(a).value),
        "scatter": sym.scatter(
            (ref for ref in (a, sym.site(c))),
            [sym.source_index(c), sym.source_index(a)],
        ),
    }
    operator = (
        sym.SymbolicOperatorBuilder(space, name)
        .globally()
        .where(sym.site(a) > 0)
        .emit(
            updates[name],
            matrix_element=lambda ctx: (
                20
                + ctx.site(b).value
                + ctx.emitted(a).value
                + 2 * ctx.target_index(c)
                + ctx.site(c).index
            ),
        )
        .compile(optimize_kernels=optimized)
    )
    targets, mels = jax.jit(operator.get_conn_padded)(
        jnp.array([[1, -1, 0], [-1, 1, 0]])
    )
    np.testing.assert_array_equal(targets[0, 0], target)
    np.testing.assert_array_equal(mels[0], [20 - 1 + target[0] + 2 * target[2] + 2])
    np.testing.assert_array_equal(mels[1], 0)


@pytest.mark.parametrize("optimized", [False, True])
def test_nested_updates_and_emission_conditions_match_the_full_matrix(optimized):
    space = U1Hilbert(Graph([(A, B), (B, C)], is_planar=True), cutoff=1)
    a, b = space.graph.edges
    update = sym.Update.cond(
        sym.site(a) < 0,
        if_true=sym.swap(a, b),
        if_false=sym.scatter([a, b], [sym.source_index(b), 0]),
    )
    op = (
        sym.SymbolicOperatorBuilder(space, "branch")
        .globally()
        .emit_if(sym.site(b) > 0, update, matrix_element=2 + sym.emitted(a).value)
        .emit_elseif(
            sym.site(b) < 0, sym.write(a, sym.site(b).value), matrix_element=3j
        )
        .emit_else(sym.identity(), matrix_element=1)
        .compile(optimize_kernels=optimized)
    )
    states = np.asarray(space.all_states())
    indices = {tuple(state): i for i, state in enumerate(states)}
    reference = np.zeros((len(states), len(states)), dtype=complex)
    for i, (x, y) in enumerate(states):
        if y > 0:
            target, weight = (y, x if x < 0 else 0), 2 + y
        elif y < 0:
            target, weight = (y, y), 3j
        else:
            target, weight = (x, y), 1
        reference[i, indices[target]] = weight
    np.testing.assert_array_equal(op.to_dense(), reference)


@pytest.mark.parametrize("length", [3, 4])
def test_native_loops_preserve_order_through_reversed_links(length):
    path = (A, B, C, D)[:length]
    walk = tuple(Edge(path[i], path[(i + 1) % length]) for i in range(length))
    graph = Graph(
        [Edge(e.end, e.start) if i % 2 else e for i, e in enumerate(walk)],
        is_planar=True,
    )
    space = U1Hilbert(graph, cutoff=4)
    loop = Loop(walk)
    labels = tuple(f"link{i}" for i in range(length))
    weight = sum((i + 1) * sym.site(label).value for i, label in enumerate(labels))
    builder = sym.SymbolicOperatorBuilder(space, "loop")
    if length == 3:
        builder.for_each_triplet(*labels, over=loop)
    else:
        builder.for_each_plaquette(*labels, over=[loop])
    operator = (
        builder.emit(matrix_element=weight)
        .for_each("edge", over=loop)
        .emit(matrix_element=sym.site("edge").value)
        .compile()
    )
    source = jnp.arange(1, length + 1, dtype=space.dtype)
    by_endpoints = {
        frozenset(e.vertices): int(q) for e, q in zip(graph.edges, source, strict=True)
    }
    expected = sum(
        (i + 2) * by_endpoints[frozenset(e.vertices)] for i, e in enumerate(walk)
    )
    _, mels = operator.get_conn_padded(source)
    np.testing.assert_array_equal(mels, [expected])


def test_native_edges_bind_ordered_vertex_pairs_with_key_multiplicity():
    graph = Graph([(A, B, 0), (A, B, 1), (C, B, 0)], is_planar=True)
    space = HomogeneousDiscreteHilbert(
        graph, LocalRange(0, 1, 5), edges=False, vertices=True
    )
    operator = (
        sym.SymbolicOperatorBuilder(space, "oriented")
        .for_each(("a", "b"), over=graph.edges)
        .emit(matrix_element=2 * sym.site("a").value - sym.site("b").value)
        .compile()
    )
    source = jnp.arange(1, graph.n_vertices + 1, dtype=space.dtype)
    values = dict(zip(graph.vertices, np.asarray(source), strict=True))
    expected = sum(2 * values[e.start] - values[e.end] for e in graph.edges)
    _, mels = operator.get_conn_padded(source)
    np.testing.assert_array_equal(mels.sum(), expected)


def test_explicit_components_use_the_builders_ragged_layout_everywhere():
    graph = Graph([(A, B), (B, C), (C, A)], is_planar=True)
    scalar = LocalRange(-10, 1, 21)
    a, _, c = graph.edges
    v = graph.vertices[1]
    slot = sym.site(c, component=1)
    update = sym.scatter([slot, sym.site(v, component=1)], [sym.source_index(a), 7])
    coeff = sym.target_index(slot) + sym.emitted(v, component=1).value + slot.index
    # The same expression and update are constructed before either layout.
    for width, edge_slot, vertex_slot in [(1, 3, 7), (2, 4, 8)]:
        space = HeterogeneousDiscreteHilbert(
            graph,
            HeterogeneousLocalSpace(
                edge=scalar,
                edge_spaces={0: VectorRange(scalar, width), 2: VectorRange(scalar, 2)},
                vertex=scalar,
                vertex_spaces={1: VectorRange(scalar, 2)},
            ),
        )
        source = jnp.arange(space.size, dtype=space.dtype)
        operator = (
            sym.SymbolicOperatorBuilder(space, "ragged")
            .for_each("selected", over=[slot])
            .emit(update, matrix_element=coeff + sym.site("selected").value)
            .compile()
        )
        expected = np.array(source)
        expected[edge_slot], expected[vertex_slot] = int(source[0]), 7
        targets, mels = operator.get_conn_padded(source)
        np.testing.assert_array_equal(targets, expected[None, :])
        np.testing.assert_array_equal(mels, [7 + edge_slot + int(source[edge_slot])])
        descriptors = (
            sym.SymbolicOperatorBuilder(space, "dofs")
            .for_each("d", over=space.layout.dofs)
            .emit(matrix_element=(1 + sym.site("d").index) * sym.site("d").value)
            .compile()
        )
        _, diagonal = descriptors.get_conn_padded(source)
        np.testing.assert_array_equal(
            diagonal, [np.dot(np.arange(space.size) + 1, source)]
        )


def test_native_gauge_context_helpers_and_the_numeric_stride_agree():
    graph = Graph([(A, B), (B, C)], is_planar=True)
    space = U1Hilbert(graph, cutoff=4, gauge_dimensions=3)
    edge = graph.edges[1]

    def weight(ctx):
        return (
            ctx.edge_norm(edge)
            + ctx.edge_sq_norm(edge)
            + ctx.edge_value(edge, 2)
            + ctx.emitted_edge_value(edge, 1)
            - ctx.edge_value(1, 2, 2)
        )

    op = (
        sym.SymbolicOperatorBuilder(space, "norm")
        .globally()
        .emit(sym.shift(sym.site(edge, component=1), -1), matrix_element=weight)
        .compile()
    )
    source = jnp.array([3, 1, 2, 2, -1, -2], dtype=space.dtype)
    targets, mels = op.get_conn_padded(source)
    np.testing.assert_array_equal(targets, [[3, 1, 2, 1, -1, -2]])
    np.testing.assert_allclose(mels, [3 + 9 + 1])


def test_su2_edges_and_vertex_channels_remain_distinct_sites():
    graph = K5Graph()
    space = SU2Hilbert(graph, two_j_max=1)
    e, v = graph.edges[2], graph.vertices[1]
    channel_site = graph.n_edges + 1  # one recoupling channel per four-valent vertex
    coord = space.layout.coord_of(channel_site)
    info = space.layout.site_info(2)
    operator = (
        sym.SymbolicOperatorBuilder(space, "spin and channel")
        .globally()
        .emit(
            matrix_element=sym.site(v).index
            + 2 * sym.source_index(coord)
            + 3 * sym.site(e).value
            + sym.target_index(info)
        )
        .compile()
    )
    states = space.random_state(jax.random.key(24), size=8)
    _, mels = operator.get_conn_padded(states)
    np.testing.assert_array_equal(
        mels.sum(axis=-1), channel_site + 2 * states[:, channel_site] + 4 * states[:, 2]
    )


def test_an_unknown_entity_or_missing_degree_of_freedom_cannot_alias_a_site():
    graph = Graph([(A, B, 0), (A, B, 1)], is_planar=True)
    space = U1Hilbert(graph, cutoff=1)
    for ref, error in [
        (Edge(A, B, 7), KeyError),
        (Vertex(*C), KeyError),
        (graph.vertices[0], ValueError),
        (sym.site(graph.edges[0], component=1), IndexError),
    ]:
        with pytest.raises(error):
            sym.SymbolicOperatorBuilder(space, "domain").for_each("link", over=[ref])
        with pytest.raises(error):
            sym.SymbolicOperatorBuilder(space, "write").globally().emit(
                sym.write(ref, 0)
            ).build()
    with pytest.raises(ValueError, match="not a fixed site"):
        sym.scatter([sym.site("link")], [0])


def test_tuple_spellings_and_native_objects_build_the_same_numeric_ir():
    graph = Graph([(A, B, 0), (A, B, 1)], is_planar=True)
    space = U1Hilbert(graph, cutoff=1)
    first, second = graph.edges

    def definition(rows, source, destination):
        return (
            sym.SymbolicOperatorBuilder(space, "copy")
            .for_each("edge", over=rows)
            .where(sym.ExpressionContext().ne(source, 0))
            .emit(
                sym.write(destination, source), matrix_element=sym.emitted(destination)
            )
            .build()
            .to_ir()
        )

    native = definition([first, second], first, second)
    triples = definition([first.as_tuple(), (B, A, 1)], (A, B), (A, B, 1))
    flat = definition([0, np.int32(1)], sym.source_index(0), 1)
    assert native.terms == triples.terms == flat.terms
    assert not native.free_symbols


def test_graph_loop_rotates_the_stored_links_and_can_supply_scatter_destinations():
    walk = Loop([(A, B), (B, C), (C, A)])
    graph = Graph([(A, B), (C, B), (C, A)], is_planar=True)
    space = U1Hilbert(graph, cutoff=3)
    source = jnp.array([3, -1, 2], dtype=space.dtype)
    lookup = {frozenset(edge.vertices): i for i, edge in enumerate(graph.edges)}
    order = [lookup[frozenset(edge.vertices)] for edge in walk]
    for update, values in [
        (sym.permute(walk), np.roll(np.asarray(source)[order], -1)),
        (sym.scatter(walk, reversed(walk.edges)), np.asarray(source)[order[::-1]]),
    ]:
        op = (
            sym.SymbolicOperatorBuilder(space, "walk").globally().emit(update).compile()
        )
        targets, mels = op.get_conn_padded(source)
        np.testing.assert_array_equal(targets[0, order], values)
        np.testing.assert_array_equal(mels, [1])


def test_bound_context_infers_the_width_of_each_edge_in_predicates_and_coefficients():
    graph = Graph([(A, B), (B, C)], is_planar=True)
    scalar = LocalRange(-2, 1, 5)
    space = HeterogeneousDiscreteHilbert(
        graph,
        HeterogeneousLocalSpace(edge=scalar, edge_spaces={1: VectorRange(scalar, 2)}),
    )
    a, b = graph.edges
    op = (
        sym.SymbolicOperatorBuilder(space, "edge widths")
        .globally()
        .where(sym.ExpressionContext(space).edge_norm(a) > 0)
        .emit(matrix_element=lambda ctx: ctx.edge_sq_norm(b) + ctx.edge_value(0))
        .compile()
    )
    _, mels = op.get_conn_padded(jnp.array([[-1, 2, -2], [0, 1, 2]], dtype=space.dtype))
    np.testing.assert_array_equal(mels[:, 0], [7, 0])
    assert len(sym.ExpressionContext(space).edge_components(a)) == 1
    with pytest.raises(ValueError, match="gauge_dim"):
        sym.ExpressionContext().edge_components(b)


@pytest.mark.parametrize("optimized", [False, True])
def test_zero_arity_domain_counts_its_visits_and_preserves_relative_integer_updates(
    optimized,
):
    space = U1Hilbert(Graph([(A, B), (B, C)], is_planar=True), cutoff=1)
    op = (
        sym.SymbolicOperatorBuilder(space, "global visits")
        .for_each((), over=())
        .emit(matrix_element=42)
        .for_each((), over=[(), ()])
        .emit(sym.write(-1, 1).scatter([-2], [0]), matrix_element=2)
        .compile(optimize_kernels=optimized)
    )
    targets, mels = op.get_conn_padded(jnp.array([1, 0], dtype=space.dtype))
    np.testing.assert_array_equal(targets, [[0, 1]])
    np.testing.assert_array_equal(mels, [4])


def test_scalar_sites_reject_fractional_indices_and_invalid_components():
    graph = Graph([(A, B)], is_planar=True)
    space = U1Hilbert(graph, cutoff=1)
    with pytest.raises(TypeError, match="integer"):
        sym.shift(graph.edges[0], 1).write(0.5, 1)
    with pytest.raises(TypeError, match="integer"):
        sym.SymbolicOperatorBuilder(space).for_each("i", over=[0.5])
    with pytest.raises(ValueError, match="component"):
        sym.site(0, component=1)
    with pytest.raises(ValueError, match="component"):
        sym.site("label", component=1)
    with pytest.raises(ValueError, match="non-negative"):
        sym.target_index(graph.edges[0], component=-1)


def test_custom_clauses_bind_native_rows_and_use_the_attached_layout():
    graph = Graph([(A, B), (B, C)], is_planar=True)
    space = U1Hilbert(graph, cutoff=2, gauge_dimensions=2)
    edge = graph.edges[1]

    class Selected(sym.AbstractIteratorClause):
        def build_iterator(self, hilbert):
            return "link", (sym.site(e, component=1) for e in hilbert.graph.edges)

    class Charged(sym.AbstractPredicateClause):
        def build_predicate(self, ctx):
            return ctx.edge_sq_norm(edge) > 0

    class Measure(sym.AbstractEmissionClause):
        def build_emission(self, ctx):
            return sym.EmissionClauseSpec(
                mode="emit",
                matrix_element=ctx.edge_sq_norm(edge) + ctx.site("link").value,
            )

    builder = sym.SymbolicOperatorBuilder(space, "custom")
    Selected(builder)()
    Charged(builder)()
    Measure(builder)()
    states = jnp.array([[2, 1, -2, 2], [2, 0, 1, 0]], dtype=space.dtype)
    _, mels = builder.compile().get_conn_padded(states)
    np.testing.assert_array_equal(mels[:, 0], [10, 0])


def test_public_ir_operator_resolves_native_rows_before_compilation():
    graph = Graph([(A, B), (B, C)], is_planar=True)
    space = U1Hilbert(graph, cutoff=2)
    term = sym.SymbolicIRTerm.create(
        name="measured",
        iterator=sym.KBodyIteratorSpec(("link",), tuple(graph.edges)),
        predicate=True,
        update_program=sym.identity().to_program(),
        amplitude=sym.site("link").value
        + sym.AmplitudeExpr.static_index(graph.edges[0]),
    )
    op = sym.SymbolicOperator(space, "public IR", (term,))
    assert op.to_ir().terms[0].iterator.index_sets == ((0,), (1,))
    _, mels = op.compile().get_conn_padded(jnp.array([2, -1], dtype=space.dtype))
    np.testing.assert_array_equal(mels, [5])


def test_peter_weyl_edge_reads_the_full_local_representation_index():
    graph = Graph([(A, B)], is_planar=True)
    space = SU2PeterWeylHilbert(graph, two_j_max=1)
    # Vacuum plus all four magnetic pairs of the j=1/2 representation.
    op = (
        sym.SymbolicOperatorBuilder(space, "link basis")
        .globally()
        .emit(matrix_element=graph.edges[0])
        .compile()
    )
    np.testing.assert_array_equal(op.to_dense(), np.diag(np.arange(5)))


def test_mismatched_spin_network_coordinates_fail_during_construction():
    graph = K5Graph()
    spin = SU2Hilbert(graph, two_j_max=1)
    charges = U1Hilbert(graph, cutoff=1)
    coord = spin.layout.coord_of(graph.n_edges)
    for space, ref, message in [
        (spin, sym.site(graph.edges[0], component=1), "only component 0"),
        (spin, charges.layout.dofs[0], "Cannot address"),
        (charges, coord, "Cannot address"),
        (
            spin,
            SpinNetworkCoord("channel", vertex_id=graph.vertices[0]),
            "Cannot address",
        ),
    ]:
        with pytest.raises(ValueError, match=message):
            sym.SymbolicOperatorBuilder(space, "invalid").globally().emit(
                matrix_element=ref
            ).build()


def test_coordinate_triples_address_vertex_sites_in_iterators_reads_and_writes():
    graph = Graph([(A, B), (B, C)], is_planar=True)
    space = HomogeneousDiscreteHilbert(
        graph, LocalRange(-2, 1, 5), edges=False, vertices=True
    )
    op = (
        sym.SymbolicOperatorBuilder(space, "vertices")
        .for_each("v", over=[C, A])
        .emit(matrix_element=sym.site("v").value)
        .for_each("v", over=sym.site(B))
        .emit(sym.write(B, A), matrix_element=sym.site("v").value)
        .compile()
    )
    source = jnp.array([2, -1, 1], dtype=space.dtype)
    targets, mels = op.get_conn_padded(source)
    assert {
        tuple(row): int(m) for row, m in zip(np.asarray(targets), mels, strict=True)
    } == {
        (2, -1, 1): 3,
        (2, 2, 1): -1,
    }


@pytest.mark.parametrize("invalid", [True, np.bool_(False), (0, 1)])
def test_coordinates_require_integer_sites_or_full_graph_entities(invalid):
    with pytest.raises(TypeError, match="integer"):
        sym.source_index(invalid)
