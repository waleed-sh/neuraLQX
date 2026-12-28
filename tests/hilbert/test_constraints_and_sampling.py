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


"""Exact conditional measures and transition probabilities for product spaces."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import AdjacentSiteUpdate
from neuralqx.hilbert import AndConstraint
from neuralqx.hilbert import CallableDiscreteConstraint
from neuralqx.hilbert import HeterogeneousHilbert
from neuralqx.hilbert import HomogeneousHilbert
from neuralqx.hilbert import LinearConstraint
from neuralqx.hilbert import OrConstraint
from neuralqx.hilbert import UniformSiteUpdate
from neuralqx.hilbert import propose
from neuralqx.hilbert import random_state
from neuralqx.utils.errors import NeuralqxRuntimeError

from .reference import assert_frequencies
from .reference import product_states


def test_callable_constraint_identity_and_explicit_cache_keys():
    class Predicate:
        def __call__(self, x):
            return x[..., 0] > 0

        def __eq__(self, other):
            raise AssertionError("Predicate equality must not be evaluated")

    fn = Predicate()
    implicit = CallableDiscreteConstraint(fn)
    same = CallableDiscreteConstraint(fn)
    assert implicit == same and hash(implicit) == hash(same)
    assert implicit != CallableDiscreteConstraint(Predicate())
    assert implicit != CallableDiscreteConstraint(fn, name="positive")
    assert implicit != CallableDiscreteConstraint(fn, hash_key=id(fn))
    keyed = CallableDiscreteConstraint(fn, hash_key=0)
    equivalent = CallableDiscreteConstraint(Predicate(), hash_key=0)
    assert keyed == equivalent and hash(keyed) == hash(equivalent)
    assert keyed != CallableDiscreteConstraint(fn, hash_key=1)
    assert keyed != CallableDiscreteConstraint(fn, name="positive", hash_key=0)


@pytest.mark.jaxjit
def test_consecutive_draws_respect_captured_sectors_without_clearing_caches(triangle):
    def sector(total):
        predicate = CallableDiscreteConstraint(lambda x: x.sum(axis=-1) == total)
        return HomogeneousHilbert(triangle, (-1, 1), constraint=predicate)

    key = jax.random.key(42)
    positive, negative, impossible = map(sector, (1, -1, 9))
    for space, total in ((positive, 1), (negative, -1), (positive, 1)):
        draws = space.random_state(key, 5, max_trials=64)
        np.testing.assert_array_equal(draws.sum(-1), total)
    with pytest.raises(NeuralqxRuntimeError, match="rejection within 64 trials"):
        impossible.random_state(key, 5, max_trials=64)


@pytest.mark.jaxjit
def test_nested_jit_and_vmap_preserve_rejection_results_and_errors(triangle):
    space = HomogeneousHilbert(triangle, (0, 1))
    sector = space.with_constraint(LinearConstraint.sum((0, 1, 2), 1))
    keys = jax.random.split(jax.random.key(21), 3)

    @jax.jit
    def draw(key):
        return random_state(sector, key, (2, 4), dtype=jnp.int32)

    actual = jax.jit(jax.vmap(draw))(keys)
    expected = jnp.stack(
        [sector.random_state(k, (2, 4), dtype=jnp.int32) for k in keys]
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual.sum(-1), 1)

    # One rejected row must invalidate the entire batch, even when the caller
    # discards that row or does not consume any of the sampled values.
    partial = space.with_constraint(
        CallableDiscreteConstraint(lambda x: jnp.arange(x.shape[0]) != 0)
    )

    @jax.jit
    def invalid(key):
        partial.random_state(key, 2, max_trials=2)
        return key

    for run, arg in ((invalid, keys[0]), (jax.jit(jax.vmap(invalid)), keys)):
        with pytest.raises(
            jax.errors.JaxRuntimeError, match="rejection within 2 trials"
        ):
            jax.block_until_ready(run(arg))


@pytest.mark.jaxjit
def test_intersections_unions_complements_and_fractional_linear_forms(triangle):
    configs = product_states(*[(-1, 0, 1)] * 3)
    neutral = LinearConstraint.sum((0, 1, 2), 0)
    asymmetric = LinearConstraint(((0, 1), (2,)), ((0.5, -1), (1,)), (0.5, -1))
    positive = CallableDiscreteConstraint(lambda x: x[..., 0] > 0, name="positive")
    forms = configs @ np.array([[0.5, -1, 0], [0, 0, 1]]).T
    target = np.all(forms == [0.5, -1], axis=1)
    for predicate, expected in (
        (asymmetric, target),
        (
            (~neutral & positive) | asymmetric,
            ((configs.sum(1) != 0) & (configs[:, 0] > 0)) | target,
        ),
        (LinearConstraint(((0,),), ((0.5,),), (0.5,)), configs[:, 0] == 1),
    ):
        np.testing.assert_array_equal(jax.jit(predicate)(configs), expected)
    # An absolute tolerance must not grow with the size of the target.
    near = LinearConstraint(((0,),), ((1,),), (100000.0,), atol=0.25)
    np.testing.assert_array_equal(
        near(np.array([[100000.125], [100000.75]])), [True, False]
    )
    with pytest.raises(IndexError):
        HomogeneousHilbert(triangle, (0, 1), constraint=LinearConstraint.sum((3,), 1))


@pytest.mark.parametrize(
    "rows,weights,targets",
    [
        ((), (), ()),
        (((0,),), (), (1,)),
        (((0,),), ((1,),), ()),
        (((),), ((),), (0,)),
        (((0,),), ((1, 2),), (1,)),
        (((-1,),), ((1,),), (0,)),
    ],
)
def test_invalid_linear_forms(rows, weights, targets):
    with pytest.raises(ValueError):
        LinearConstraint(rows, weights, targets)


@pytest.mark.parametrize("combiner", [AndConstraint, OrConstraint])
def test_empty_constraint_expression_is_ambiguous(combiner):
    with pytest.raises(ValueError):
        combiner(())


def test_integer_rejection_sampling_respects_a_half_weight(triangle):
    constraint = LinearConstraint(((0,),), ((0.5,),), (0.5,))
    space = HomogeneousHilbert(triangle, (0, 1, 2), constraint=constraint)
    draws = np.asarray(space.random_state(jax.random.key(93), 2048))
    np.testing.assert_array_equal(draws[:, 0], 1)
    counts = np.bincount(draws[:, 1:] @ [3, 1], minlength=9)
    assert_frequencies(counts, np.full(9, 1 / 9))


@pytest.mark.parametrize("cls", [HomogeneousHilbert, HeterogeneousHilbert])
def test_conditional_random_states_are_uniform_on_exact_charge_sector(triangle, cls):
    space = cls(triangle, (0, 1))
    sector = space.with_constraint(LinearConstraint.sum((0, 1, 2), 1))
    assert sector.constrained and sector.dimension is None and not sector.is_indexable
    key = jax.random.key(211)
    draws = np.asarray(random_state(sector, key, (32, 96), dtype=jnp.int32))
    assert draws.shape == (32, 96, 3)
    np.testing.assert_array_equal(draws.sum(-1), 1)
    assert np.isin(draws, (0, 1)).all()
    assert_frequencies(draws.sum((0, 1)), [1 / 3] * 3)
    np.testing.assert_array_equal(
        sector.random_state(key, (32, 96), dtype=jnp.int32), draws
    )
    all_draws = np.asarray(space.random_state(key, 4096))
    counts = np.bincount(all_draws @ [4, 2, 1], minlength=8)
    assert_frequencies(counts, [1 / 8] * 8)
    assert space.random_state(key, None, dtype=jnp.float32).shape == (3,)
    assert space.random_state(key, 0).shape == (0, 3)
    with pytest.raises(RuntimeError, match="dimension"):
        _ = sector.n_states
    for fn, arg in (
        (sector.states_to_numbers, draws[0, 0]),
        (sector.numbers_to_states, 0),
        (sector.states_to_numbers_python, draws[0, 0]),
        (sector.numbers_to_states_python, 0),
    ):
        with pytest.raises(RuntimeError):
            fn(arg)
    with pytest.raises(RuntimeError):
        sector.all_states()
    with pytest.raises(RuntimeError, match="rejection"):
        space.with_constraint(LinearConstraint.sum((0,), 5)).random_state(
            key, max_trials=2
        )


@pytest.mark.jaxjit
@pytest.mark.parametrize(
    "move, transition",
    [
        (UniformSiteUpdate(), (np.ones((3, 3)) - np.eye(3)) / 2),
        (UniformSiteUpdate(avoid_current=False), np.ones((3, 3)) / 3),
        (AdjacentSiteUpdate(boundary="wrap"), (np.ones((3, 3)) - np.eye(3)) / 2),
        (
            AdjacentSiteUpdate(boundary="clamp"),
            np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]]) / 2,
        ),
    ],
    ids=["uniform-other", "uniform-all", "periodic", "reflecting"],
)
def test_one_site_transition_kernel_against_finite_markov_matrix(move, transition):
    space = HomogeneousHilbert(Graph([((0, 0, 0), (1, 0, 0))]), (9, -4, 2))
    basis = np.array([9, -4, 2])
    batch = np.broadcast_to(basis[:, None, None], (3, 4096, 1))
    step = jax.jit(lambda k, x: propose(space, move, k, x))
    proposed = np.asarray(step(jax.random.key(7), batch))
    assert proposed.dtype == jnp.asarray(batch).dtype
    for row, expected in zip(proposed[..., 0], transition, strict=True):
        assert np.isin(row, basis).all()
        assert_frequencies(np.count_nonzero(row[:, None] == basis, axis=0), expected)
    # These proposal kernels satisfy detailed balance for equal state weights.
    np.testing.assert_array_equal(transition, transition.T)


def test_constraint_rejects_forbidden_moves_without_changing_the_start(triangle):
    space = HomogeneousHilbert(triangle, (0, 1))
    fixed = space.with_constraint(LinearConstraint.sum((0, 1, 2), 1))
    key = jax.random.key(4)
    state = jnp.array([1, 0, 0])
    np.testing.assert_array_equal(fixed.propose(UniformSiteUpdate(), key, state), state)
    np.testing.assert_array_equal(
        space.propose(UniformSiteUpdate(3), key, state), 1 - state
    )
    singleton = HomogeneousHilbert(triangle, (4,))
    np.testing.assert_array_equal(
        singleton.propose(UniformSiteUpdate(), key, [4, 4, 4]), 4
    )
    with pytest.raises(ValueError):
        space.propose(UniformSiteUpdate(4), key, state)
    for constructor in (AdjacentSiteUpdate, UniformSiteUpdate):
        with pytest.raises(ValueError):
            constructor(0)
    with pytest.raises(ValueError):
        AdjacentSiteUpdate(boundary="invalid")
