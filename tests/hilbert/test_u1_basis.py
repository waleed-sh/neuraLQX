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


"""Physical U(1) ordering, reconstruction and basis consumers."""

import re
from fractions import Fraction
from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.graph import Graph
from neuralqx.hilbert import U1GaugeInvariantHilbert
from neuralqx.operator import DiscreteOperator
from neuralqx.operator import symbolic as s
from neuralqx.sampler import MetropolisU1Gauge
from neuralqx.vqs import VariationalState


def _dependent_charges(dipole):
    # q1 depends on q3, which is itself determined by q2. Neither dependent
    # edge is a digit. Each component stores all four charges in edge order.
    return U1GaugeInvariantHilbert(
        dipole,
        cutoff=2,
        step=2,
        positive_qn=True,
        qn_start=4,
        gauge_dimensions=2,
        gauge_fixing=[[[1], [0, "-3"]], [[3], ["-2"]]],
    )


def _expected_rows():
    def charges(a, b):
        d = 4 + (-b - 4) % 6
        return (a, 4 + (a - d - 4) % 6, b, d)

    return np.array(
        [
            (*charges(a, b), *charges(c, d))
            for a, b, c, d in product((4, 6, 8), repeat=4)
        ]
    )


@pytest.mark.installed_wheel
def test_chained_relations_use_only_free_digits_in_component_order(dipole):
    h = _dependent_charges(dipole)
    labels = np.arange(81, dtype=np.int32).reshape(3, 3, 9)
    rows = _expected_rows().reshape(3, 3, 9, 8)
    np.testing.assert_array_equal(h.all_states(max_states=81), rows.reshape(81, 8))
    for decode in (h.numbers_to_states, h.numbers_to_states_python):
        result = decode(labels)
        assert result.dtype == h.dtype
        np.testing.assert_array_equal(result, rows)
        np.testing.assert_array_equal(decode(5), rows[0, 0, 5])
    for rank in (h.states_to_numbers, h.states_to_numbers_python):
        np.testing.assert_array_equal(rank(rows, validate=True), labels)
        assert rank(rows[0, 0, 5]) == 5
        # A change in one dependent charge leaves every independent digit intact.
        invalid = rows.copy()
        invalid[0, 1, 0, 7] = 4 if rows[0, 1, 0, 7] != 4 else 6
        with pytest.raises(ValueError, match="Hilbert space"):
            rank(invalid, validate=True)
        with pytest.raises(ValueError, match="trailing dimension"):
            rank(rows[..., :-1])


def test_a_tree_has_one_configuration_and_no_digits():
    a, b, c = (0, 0, 0), (1, 0, 0), (2, 0, 0)
    h = U1GaugeInvariantHilbert(
        Graph([(a, b), (b, c)], is_planar=True),
        cutoff=2,
        gauge_dimensions=3,
        auto_constraint=True,
    )
    assert h.dimension == 1 and h.is_indexable
    np.testing.assert_array_equal(h.all_states(), np.zeros((1, 6)))
    for decode, rank in (
        (h.numbers_to_states, h.states_to_numbers),
        (h.numbers_to_states_python, h.states_to_numbers_python),
    ):
        for labels in (0, np.zeros((2, 3), int), np.empty((2, 0), int)):
            rows = decode(labels)
            assert rows.shape == (*np.shape(labels), 6)
            np.testing.assert_array_equal(rank(rows, validate=True), labels)
        with pytest.raises(ValueError):
            decode(1)


def test_enumeration_is_limited_by_the_physical_dimension(triangle):
    h = U1GaugeInvariantHilbert(triangle, cutoff=5000, auto_constraint=True)
    assert h.unconstrained_dimension == 10001**3
    assert h.is_indexable and h.dimension == 10001
    with pytest.raises(RuntimeError, match="max_states"):
        h.all_states(max_states=10000)
    expected = np.arange(-5000, 5001, dtype=np.int32)
    np.testing.assert_array_equal(
        h.all_states(max_states=10001), np.repeat(expected[:, None], 3, axis=1)
    )


def test_integer_reconstruction_at_the_int32_dimension_limit(triangle):
    cutoff = 2**30 - 1
    h = U1GaugeInvariantHilbert(triangle, cutoff=cutoff, auto_constraint=True)
    assert h.dimension == np.iinfo(np.int32).max and h.is_indexable
    ids = np.array([0, 2**24 + 1, cutoff, h.dimension - 1], np.int32)
    # All charges on the directed cycle must agree. Round trips alone
    # would miss a one-tick error in a dependent charge.
    expected = np.repeat((ids - cutoff)[:, None], 3, axis=1)
    np.testing.assert_array_equal(jax.jit(h.numbers_to_states)(ids), expected)
    np.testing.assert_array_equal(h.numbers_to_states_python(ids), expected)
    np.testing.assert_array_equal(h.states_to_numbers(expected, validate=True), ids)
    with pytest.raises(ValueError):
        h.numbers_to_states(h.dimension)


def test_large_shifted_charges_wrap_before_the_signed_sum_overflows(triangle):
    start = 2_000_000_001
    h = U1GaugeInvariantHilbert(
        triangle,
        cutoff=3,
        step=2,
        positive_qn=True,
        qn_start=start,
        gauge_fixing=[[[0], [1, 2]]],
    )
    expected = []
    for a, b in product(range(start, start + 8, 2), repeat=2):
        digit = round(Fraction(a + b - start, 2)) % 4
        expected.append([start + 2 * digit, a, b])
    np.testing.assert_array_equal(h.all_states(), expected)
    np.testing.assert_array_equal(
        h.states_to_numbers(expected, validate=True), np.arange(16)
    )


def test_physical_labels_beyond_int64_use_python_without_enumeration(dipole):
    h = U1GaugeInvariantHilbert(
        dipole, cutoff=1, gauge_dimensions=14, gauge_fixing=[[[1], ["-2"]]]
    )
    assert h.dimension == 3**42 and not h.is_indexable
    labels = np.array([[0, 2**65 + 1], [3**41, h.dimension - 1]], dtype=object)
    rows = h.numbers_to_states_python(labels)
    assert rows.shape == (2, 2, 56)
    np.testing.assert_array_equal(
        h.states_to_numbers_python(rows, validate=True), labels
    )
    assert h.states_to_numbers_python(rows[0, 1]) == 2**65 + 1
    assert h.states_to_numbers_python(rows[0, 1]).bit_length() == 66
    np.testing.assert_array_equal(rows[1, 0, :4], [0, 1, -1, -1])
    with pytest.raises(ValueError):
        h.numbers_to_states_python(h.dimension)
    with pytest.raises(TypeError):
        h.numbers_to_states_python([True, h.dimension - 1])
    with pytest.raises(RuntimeError, match="int32"):
        h.numbers_to_states(0)
    with pytest.raises(RuntimeError, match="int32"):
        h.states_to_numbers(rows[0, 0])
    with pytest.raises(RuntimeError, match="int32"):
        h.all_states(max_states=h.dimension)


def test_host_inputs_and_local_charges_never_wrap_silently(triangle):
    h = U1GaugeInvariantHilbert(triangle, cutoff=1, auto_constraint=True)
    for rank in (h.states_to_numbers, h.states_to_numbers_python):
        with pytest.raises(ValueError, match="Hilbert space"):
            rank(np.full(3, 2**32, dtype=np.int64), validate=True)
    shifted = U1GaugeInvariantHilbert(
        triangle,
        cutoff=2,
        positive_qn=True,
        qn_start=2**31 - 2,
        auto_constraint=True,
    )
    assert not shifted.is_indexable
    for decode in (shifted.numbers_to_states, shifted.numbers_to_states_python):
        with pytest.raises(RuntimeError, match="charge range"):
            decode(1)


def test_physical_matrix_rows_are_in_free_charge_order(triangle):
    h = U1GaugeInvariantHilbert(
        triangle, cutoff=1, gauge_fixing=[[[0], ["-2"]], [[1], [2]]]
    )
    # Flip the signs of all charges. Its row amplitude reads the first
    # dependent charge, which is the negative of the free charge.
    op = (
        s.SymbolicOperatorBuilder(h, "Charge reversal", dtype="float32")
        .globally()
        .emit(
            s.affine(0, scale=-1).affine(1, scale=-1).affine(2, scale=-1),
            matrix_element=s.site(0).value,
        )
        .compile(deduplicate_connected_components=False)
    )
    np.testing.assert_array_equal(op.to_dense(), np.diag([1, 0, -1])[:, ::-1])


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_matrix_export_checks_only_active_targets(triangle, weight):
    class CustomRank(U1GaugeInvariantHilbert):
        def states_to_numbers(self, states):
            return super().states_to_numbers(states)

    class Rows(DiscreteOperator):
        max_conn_size = 2
        is_hermitian = False
        dtype = jnp.float32

        def get_conn_padded(self, states, **kwargs):
            # Break a dependent charge but keep its local value and the
            # free charge valid. Unchecked ranking would double the diagonal.
            bad = states.at[..., 0].set((states[..., 0] + 2) % 3 - 1)
            targets = jnp.stack((states, bad), axis=-2)
            values = jnp.broadcast_to(jnp.array([1.0, weight]), targets.shape[:-1])
            return targets, values

    h = CustomRank(triangle, cutoff=1, gauge_fixing=[[[0], [2]], [[1], [2]]])
    if weight:
        with pytest.raises(ValueError, match="nonzero matrix element"):
            Rows(h).to_sparse()
    else:
        np.testing.assert_array_equal(Rows(h).to_dense(), np.eye(3))


def test_state_vector_evaluates_full_charges_in_the_same_order(triangle):
    h = U1GaugeInvariantHilbert(
        triangle, cutoff=1, gauge_fixing=[[[0], ["-2"]], [[1], [2]]]
    )
    chains = jax.local_device_count()
    state = VariationalState(
        MetropolisU1Gauge(h, n_chains=chains),
        apply_fn=lambda p, x: p * x[..., 0],
        parameters=jnp.asarray(0.25),
        n_samples=2 * chains,
        seed=17,
    )
    expected = np.exp([0.25, 0.0, -0.25])
    np.testing.assert_allclose(
        state.to_array(chunk_size=2), expected / np.linalg.norm(expected), rtol=2e-6
    )


@pytest.mark.jaxjit
@pytest.mark.multidevice
def test_trusted_indexing_keeps_independent_batch_axes_local(dipole):
    h = _dependent_charges(dipole)
    devices = np.asarray(jax.local_devices())
    if devices.size % 4:
        pytest.skip("requires a 2 by 2 mesh of batch partitions")
    mesh = Mesh(devices.reshape(2, 2, -1), ("samples", "operators", "tensor"))
    labels = NamedSharding(mesh, P("samples", "operators"))
    rows = NamedSharding(mesh, P("samples", "operators", None))
    ids = np.arange(32, dtype=np.int32).reshape(4, 8)
    placed = jax.device_put(ids, labels)
    decode = (
        jax.jit(lambda n: h.numbers_to_states(n, validate=False), out_shardings=rows)
        .lower(placed)
        .compile()
    )
    with jax.transfer_guard("disallow"):
        states = decode(placed).block_until_ready()
    encode = jax.jit(h.states_to_numbers, out_shardings=labels).lower(states).compile()
    membership = jax.jit(h.check_states, out_shardings=labels).lower(states).compile()
    with jax.transfer_guard("disallow"):
        actual = encode(states).block_until_ready()
        valid = membership(states).block_until_ready()
    np.testing.assert_array_equal(states, _expected_rows()[ids])
    np.testing.assert_array_equal(actual, ids)
    np.testing.assert_array_equal(valid, np.ones_like(ids, dtype=bool))
    assert states.sharding.is_equivalent_to(rows, ndim=3)
    assert actual.sharding.is_equivalent_to(labels, ndim=2)
    for kernel in (decode, encode, membership):
        assert not re.search(
            r"\s(?:all-gather|all-reduce|all-to-all|collective-permute|reduce-scatter)(?:-start)?\(",
            kernel.as_text(),
            re.I,
        )
