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


"""Checked basis conversions preserve valid inputs and reject invalid ones."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse

import jax
from neuralqx.hilbert import HeterogeneousHilbert
from neuralqx.hilbert import HeterogeneousLocalSpace
from neuralqx.hilbert import HomogeneousHilbert
from neuralqx.hilbert import LocalRange
from neuralqx.hilbert import SU2GaugeInvariantHilbert
from neuralqx.hilbert import U1GaugeInvariantHilbert
from neuralqx.hilbert import VectorRange
from neuralqx.operator import SparseMatrixOperator
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError


@pytest.fixture(params=["product", "mixed", "exact", "gauge"])
def basis(request, triangle, dipole):
    if request.param == "gauge":
        return U1GaugeInvariantHilbert(triangle, cutoff=1, auto_constraint=True)
    if request.param == "exact":
        return SU2GaugeInvariantHilbert(dipole, cutoff=1, exact=True)
    if request.param == "mixed":
        domains = {0: (3, -1), 1: (2, 0, 7), 2: (0, 1)}
        return HeterogeneousHilbert(triangle, HeterogeneousLocalSpace(edge_spaces=domains))
    return HomogeneousHilbert(triangle, (3, -1))


@pytest.mark.jaxjit
@pytest.mark.installed_wheel
def test_checked_ranking_survives_nested_batching_and_unused_results(basis):
    def rank(x):
        return basis.states_to_numbers(x, validate=True)

    labels = np.array([[0, basis.n_states - 1], [1, 0]], dtype=np.int32)
    states = basis.numbers_to_states_python(labels)
    invalid = states.astype(jnp.float32).at[1, 0, 0].set(0.5)
    with pytest.raises(NeuralqxValueError, match="Hilbert space"):
        rank(invalid)
    with pytest.raises(NeuralqxValueError, match="Hilbert space"):
        basis.states_to_numbers_python(invalid, validate=True)

    checked = jax.jit(rank)
    np.testing.assert_array_equal(checked(states), labels)
    assert checked(states[0, 1]).shape == ()
    assert checked(states[:, :0]).shape == (2, 0)
    mapped = jax.jit(jax.vmap(jax.vmap(checked)))
    np.testing.assert_array_equal(mapped(states), labels)
    for fn in (checked, mapped):
        with pytest.raises(jax.errors.JaxRuntimeError, match="Hilbert space"):
            jax.block_until_ready(fn(invalid))

    @jax.jit
    def discard(batch):
        rank(batch)
        return batch[0, 0]

    with pytest.raises(jax.errors.JaxRuntimeError, match="Hilbert space"):
        jax.block_until_ready(discard(invalid))
    assert not jax.make_jaxpr(basis.states_to_numbers)(states).effects


@pytest.mark.jaxjit
def test_checked_ranking_never_aliases_a_missing_exact_row_to_zero(dipole, monkeypatch):
    states = SU2GaugeInvariantHilbert(dipole, cutoff=1, exact=True).all_states()
    # Simulate an incomplete enumeration. Admissibility alone cannot detect it.
    monkeypatch.setattr(
        "neuralqx.hilbert.su2.spaces.gauge_invariant.enumerate_exact_states",
        lambda **_: np.asarray(states[:-1]),
    )
    basis = SU2GaugeInvariantHilbert(dipole, cutoff=1, exact=True)
    assert bool(basis.is_valid(states[-1]))
    with pytest.raises(NeuralqxValueError, match="exact SU"):
        basis.states_to_numbers(states[-1], validate=True)
    checked = jax.jit(lambda x: basis.states_to_numbers(x, validate=True))
    with pytest.raises(jax.errors.JaxRuntimeError, match="exact SU"):
        jax.block_until_ready(checked(states))


@pytest.mark.multidevice
@pytest.mark.jaxjit
def test_checked_ranking_preserves_shards_and_detects_a_bad_remote_row(basis):
    devices = np.asarray(jax.local_devices())
    mesh = jax.sharding.Mesh(devices, ("batch",))
    rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch", None))
    labels = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch"))
    expected = np.tile(np.array([0, basis.n_states - 1], np.int32), devices.size)
    host = np.array(basis.numbers_to_states_python(expected))
    placed = jax.device_put(host, rows)
    checked = jax.jit(lambda x: basis.states_to_numbers(x, validate=True), out_shardings=labels)
    with jax.transfer_guard("disallow"):
        actual = checked(placed).block_until_ready()
    assert actual.sharding.is_equivalent_to(labels, ndim=1)
    np.testing.assert_array_equal(actual, expected)
    host[-1, 0] = 99
    with pytest.raises(jax.errors.JaxRuntimeError, match="Hilbert space"):
        jax.block_until_ready(checked(jax.device_put(host, rows)))


@pytest.mark.installed_wheel
def test_host_labels_are_checked_before_conversion(basis):
    n = basis.n_states
    for decode in (basis.numbers_to_states, basis.numbers_to_states_python):
        for invalid in (-1, n, [0, n], 2**80 + 1, np.array([2**32 + 1], np.uint64)):
            with pytest.raises(NeuralqxValueError):
                decode(invalid)
        for invalid in (1.8, 1.0, False, [1, True], np.bool_(True), "1", [0, 0.5]):
            with pytest.raises(NeuralqxTypeError, match="integer"):
                decode(invalid)
        for labels in (np.int64(1), np.array([[0, n - 1]], dtype=object), [[], []]):
            actual = decode(labels)
            assert actual.shape == (*np.shape(labels), basis.size)
            np.testing.assert_array_equal(basis.states_to_numbers(actual), labels)


@pytest.mark.jaxjit
def test_checked_decoding_survives_nested_batching_and_unused_results(basis):
    n = basis.n_states
    labels = jnp.array([[0, n - 1], [1, 0]], dtype=jnp.int32)
    decode = jax.jit(jax.vmap(jax.vmap(basis.numbers_to_states)))
    np.testing.assert_array_equal(decode(labels), basis.numbers_to_states_python(labels))
    with pytest.raises(jax.errors.JaxRuntimeError, match="basis label"):
        jax.block_until_ready(decode(labels.at[1, 0].set(n)))

    @jax.jit
    def discard(batch):
        basis.numbers_to_states(batch)
        return batch[0, 0]

    with pytest.raises(jax.errors.JaxRuntimeError, match="basis label"):
        jax.block_until_ready(discard(labels.at[0, 1].set(-1)))
    with pytest.raises(NeuralqxTypeError, match="integer"):
        jax.jit(basis.numbers_to_states)(labels.astype(jnp.float32))


@pytest.mark.jaxjit
def test_device_checks_use_original_width_and_signedness(basis):
    for bad in (jnp.int32(-1), jnp.uint32(2**32 - 1)):
        with pytest.raises(NeuralqxValueError, match="basis label"):
            basis.numbers_to_states(bad)
    if jax.config.x64_enabled:
        bad = jnp.asarray([0, 2**32 + 1], jnp.int64)
        with pytest.raises(jax.errors.JaxRuntimeError, match="basis label"):
            jax.block_until_ready(jax.jit(basis.numbers_to_states)(bad))
    empty = jnp.empty((3, 0, 2), jnp.int32)
    assert jax.jit(basis.numbers_to_states)(empty).shape == (3, 0, 2, basis.size)


def test_narrow_labels_do_not_truncate_the_dimension(triangle):
    basis = HomogeneousHilbert(triangle, LocalRange(0, 1, 8))
    # A bound of 512 cannot be represented in the input dtype.
    labels = jnp.array([0, 127, 255], dtype=jnp.uint8)
    np.testing.assert_array_equal(basis.states_to_numbers(basis.numbers_to_states(labels)), labels)


def test_sequence_of_traced_labels_preserves_order(triangle):
    basis = HomogeneousHilbert(triangle, (1, 0))

    @jax.jit
    def decode(first, last):
        return basis.numbers_to_states([last, 0, first])

    np.testing.assert_array_equal(decode(1, 7), basis.numbers_to_states_python([7, 0, 1]))


@pytest.mark.multidevice
@pytest.mark.jaxjit
def test_sharded_valid_labels_need_no_host_transfer(triangle):
    basis = HomogeneousHilbert(triangle, (0, 1))
    devices = np.asarray(jax.local_devices())
    mesh = jax.sharding.Mesh(devices, ("batch",))
    layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch"))
    labels = np.tile(np.array([0, 3, 7], np.int32), devices.size)
    placed = jax.device_put(labels, layout)
    with jax.transfer_guard("disallow"):
        states = jax.jit(basis.numbers_to_states)(placed).block_until_ready()
    np.testing.assert_array_equal(states, basis.numbers_to_states_python(labels))


def test_python_unranking_preserves_arbitrary_precision(triangle):
    basis = HomogeneousHilbert(triangle, VectorRange((0, 1), 22))
    labels = np.array([2**65 + 7, 2**66 - 1], dtype=object)
    np.testing.assert_array_equal(
        basis.states_to_numbers_python(basis.numbers_to_states_python(labels)), labels
    )
    with pytest.raises(NeuralqxValueError):
        basis.numbers_to_states_python(2**66)
    with pytest.raises(NeuralqxTypeError):
        basis.numbers_to_states_python([2**65, 1.5])


@pytest.mark.jaxjit
def test_trusted_sparse_lookups_are_effect_free(basis):
    labels = jnp.array([0, basis.n_states - 1], dtype=jnp.int32)
    states = basis.numbers_to_states(labels)
    unchecked = jax.make_jaxpr(lambda i: basis.numbers_to_states(i, validate=False))
    assert not unchecked(labels).effects
    op = SparseMatrixOperator.from_scipy(basis, sparse.eye(basis.n_states))
    for action in (op, op.adjoint):
        assert not jax.make_jaxpr(action.get_conn_padded)(states).effects
        targets, weights = jax.jit(action.get_conn_padded)(states)
        np.testing.assert_array_equal(targets[:, 0], states)
        np.testing.assert_array_equal(weights[:, 0], 1)


def test_sparse_lookup_respects_existing_custom_decoders(triangle):
    class CustomSpace(HomogeneousHilbert):
        def numbers_to_states(self, numbers):
            return super().numbers_to_states(numbers, validate=False)

    basis = CustomSpace(triangle, (0, 1))
    op = SparseMatrixOperator.from_scipy(basis, sparse.eye(basis.n_states))
    states = basis.all_states()
    targets, _ = jax.jit(op.get_conn_padded)(states)
    np.testing.assert_array_equal(targets[:, 0], states)
