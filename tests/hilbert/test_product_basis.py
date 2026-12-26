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


"""Basis labels, physical domains, exact embeddings and mixed-radix numbering."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import jax
from neuralqx.hilbert import BasisEmbedding
from neuralqx.hilbert import ExplicitLocalSpace
from neuralqx.hilbert import HeterogeneousHilbert
from neuralqx.hilbert import HeterogeneousLocalSpace
from neuralqx.hilbert import HomogeneousHilbert
from neuralqx.hilbert import LinearConstraint
from neuralqx.hilbert import LocalRange
from neuralqx.hilbert import U1Hilbert
from neuralqx.hilbert import VectorRange
from neuralqx.hilbert import as_local_space
from neuralqx.hilbert.utils import batch_shape
from neuralqx.hilbert.utils import canonical_dtype
from neuralqx.hilbert.utils import normalize_labels

from .reference import product_states


@given(
    start=st.integers(-20, 20),
    step=st.sampled_from([-4, -2, 1, 3]),
    size=st.integers(1, 8),
)
def test_arithmetic_domain_matches_a_finite_progression(start, step, size):
    space = LocalRange(start, step, size)
    table = np.asarray([start + i * step for i in range(size)])
    candidates = np.arange(-52, 53)
    np.testing.assert_array_equal(space.all_values(), table)
    np.testing.assert_array_equal(
        space.contains(candidates), np.isin(candidates, table)
    )
    np.testing.assert_array_equal(space.values_to_indices(table), np.arange(size))


@pytest.mark.parametrize(
    "local, table",
    [
        (LocalRange(1.5, -0.5, 4), (1.5, 1, 0.5, 0)),
        (ExplicitLocalSpace((7, -4, 2)), (7, -4, 2)),
        (ExplicitLocalSpace((0.5, -1.5, 2.5)), (0.5, -1.5, 2.5)),
    ],
)
def test_local_coordinates_preserve_basis_order_and_requested_dtype(local, table):
    values = local.all_values(dtype=jnp.float32)
    assert values.dtype == jnp.float32
    assert as_local_space(local) is local
    assert local.local_size == len(table)
    indices = jnp.array([[2, 0], [1, 2]])
    np.testing.assert_array_equal(
        local.indices_to_values(indices), np.take(table, indices)
    )
    np.testing.assert_array_equal(
        local.values_to_indices(values), np.arange(len(table))
    )
    np.testing.assert_array_equal(
        local.contains(np.array([*table, 55])), [True] * len(table) + [False]
    )
    draws = local.random_values(jax.random.key(42), (2, 6), dtype=jnp.float32)
    assert draws.shape == (2, 6) and np.isin(draws, table).all()


@pytest.mark.parametrize(
    "heterogeneous", [False, True], ids=["homogeneous", "mixed-radix"]
)
@pytest.mark.jaxjit
def test_tensor_product_order_against_itertools_for_nested_batches(
    triangle, heterogeneous
):
    if heterogeneous:
        domains = ((-1, 3), (9,), (4, 0, -2))
        space = HeterogeneousHilbert(
            triangle, HeterogeneousLocalSpace(edge_spaces=dict(enumerate(domains)))
        )
    else:
        domains = ((3, -2),) * 3
        space = HomogeneousHilbert(triangle, domains[0])
    states = product_states(*domains)
    size = len(states)
    assert space.is_finite and space.is_indexable and not space.constrained
    assert space.shape == tuple(map(len, domains))
    assert space.n_states == space.dimension == size
    np.testing.assert_array_equal(space.all_states(), states)
    np.testing.assert_array_equal(space.numbers_to_states_python(1), states[1])
    assert space.states_to_numbers_python(states[-1], validate=True) == size - 1
    shape = (2, size // 2)
    labels = np.arange(size).reshape(shape)
    physical = states.reshape(*shape, 3)
    for indices in (labels, labels[::-1]):
        expected = states[indices]
        np.testing.assert_array_equal(
            jax.jit(space.numbers_to_states)(indices), expected
        )
        np.testing.assert_array_equal(
            jax.jit(space.states_to_numbers)(expected), indices
        )
        np.testing.assert_array_equal(space.numbers_to_states_python(indices), expected)
        np.testing.assert_array_equal(space.states_to_numbers_python(expected), indices)
    digits = np.array(list(product(*(range(len(d)) for d in domains))))
    np.testing.assert_array_equal(space.states_to_local_indices(states), digits)
    np.testing.assert_array_equal(
        space.local_indices_to_states(digits, dtype=jnp.float32), states
    )
    np.testing.assert_array_equal(space.numbers_to_states(1), states[1])
    assert int(space.states_to_numbers(states[1], validate=True)) == 1
    mask = physical.copy()
    mask[0, 0, 1] = 100
    expected = np.ones(shape, dtype=bool)
    expected[0, 0] = False
    np.testing.assert_array_equal(jax.jit(space.is_valid)(mask), expected)
    np.testing.assert_array_equal(jax.vmap(jax.vmap(space.is_valid))(mask), expected)
    for rank in (space.states_to_numbers_python, space.states_to_numbers):
        with pytest.raises(ValueError, match="outside"):
            rank(mask, validate=True)
    for label in (-1, size):
        with pytest.raises(ValueError):
            space.numbers_to_states_python(label)
    with pytest.raises(RuntimeError, match="materialize"):
        space.all_states(max_states=size - 1)


@pytest.mark.parametrize("cls", [HomogeneousHilbert, HeterogeneousHilbert])
def test_empty_unranking_preserves_batch_axes_and_site_width(triangle, cls):
    space = cls(triangle, (2, 0))
    for shape in ((0,), (0, 2), (3, 0)):
        labels = np.empty(shape, dtype=np.int32)
        expected = np.empty((*shape, space.size), dtype=space.dtype)
        np.testing.assert_array_equal(space.numbers_to_states_python(labels), expected)
        np.testing.assert_array_equal(space.numbers_to_states(labels), expected)
        np.testing.assert_array_equal(space.states_to_numbers_python(expected), labels)
        np.testing.assert_array_equal(space.states_to_numbers(expected), labels)


def test_arbitrary_precision_ranking_preserves_all_digits(triangle):
    space = HomogeneousHilbert(triangle, VectorRange((0, 1), 22))
    assert space.n_states == 2**66 and not space.is_indexable
    numbers = [2**65 + 1, 2**66 - 1, 0]
    bits = np.array([[int(bit) for bit in format(n, "066b")] for n in numbers])
    np.testing.assert_array_equal(space.numbers_to_states_python(numbers), bits)
    assert space.states_to_numbers_python(bits).tolist() == numbers
    with pytest.raises(RuntimeError, match="int32"):
        space.numbers_to_states(0)
    with pytest.raises(RuntimeError, match="int32"):
        space.states_to_numbers(bits)


@pytest.mark.jaxjit
@pytest.mark.parametrize(
    "start,step,size,digits",
    [
        (0, 1, 2**24 + 8, (2**24 - 1, 2**24, 2**24 + 1, 2**24 + 2)),
        (-(2**31), 2**30, 4, (0, 1, 2, 3)),
        (2**31 - 1, -(2**30), 4, (0, 1, 2, 3)),
    ],
)
def test_integer_indices_remain_distinct_across_precision_boundaries(
    start, step, size, digits
):
    domain = LocalRange(start, step, size, dtype=np.int32)
    values = np.asarray([start + step * i for i in digits], dtype=np.int32)
    np.testing.assert_array_equal(jax.jit(domain.values_to_indices)(values), digits)
    np.testing.assert_array_equal(
        jax.jit(domain.indices_to_values)(jnp.array(digits)), values
    )
    np.testing.assert_array_equal(jax.jit(domain.contains)(values), True)


@pytest.mark.jaxjit
def test_integer_sites_reject_fractional_inputs_even_in_a_mixed_real_state(triangle):
    candidates = jnp.array([0.0, 0.5, 1.0, -0.5, jnp.nan, jnp.inf])
    integer_mask = [True, False, True, False, False, False]
    for domain in (LocalRange(0, 1, 2), ExplicitLocalSpace((0, 1))):
        np.testing.assert_array_equal(
            jax.jit(domain.contains)(candidates), integer_mask
        )
        space = HomogeneousHilbert(triangle, domain)
        np.testing.assert_array_equal(
            space.is_valid(jnp.broadcast_to(candidates[:, None], (6, 3))), integer_mask
        )
    mixed = HeterogeneousHilbert(
        triangle,
        HeterogeneousLocalSpace(edge=(0, 1), edge_spaces={1: LocalRange(0.0, 0.5, 3)}),
    )
    rows = jnp.array([[0.0, 0.5, 1.0], [0.5, 0.0, 1.0]])
    np.testing.assert_array_equal(mixed.is_valid(rows), [True, False])
    np.testing.assert_array_equal(
        U1Hilbert(triangle, cutoff=1).is_valid(rows), [False, False]
    )
    np.testing.assert_array_equal(
        U1Hilbert(triangle, cutoff=1, step=0.5).is_valid(rows), True
    )


@pytest.mark.jaxjit
def test_embedding_recovers_exactly_the_image_of_the_source(triangle):
    small = HomogeneousHilbert(triangle, (0, 1))
    large = HomogeneousHilbert(triangle, (0, 1), vertices=True)
    embed = BasisEmbedding(
        small,
        large,
        encode=lambda x: jnp.concatenate((x, 1 - x), -1),
        decode=lambda x: x[..., :3],
    )
    target = product_states(*[(0, 1)] * 6).reshape(4, 16, 6)
    decoded, in_image = jax.jit(embed.project)(target)
    np.testing.assert_array_equal(
        in_image, (target[..., :3] + target[..., 3:] == 1).all(-1)
    )
    np.testing.assert_array_equal(decoded, target[..., :3])
    np.testing.assert_array_equal(embed.embed(decoded)[in_image], target[in_image])
    sector = small.with_constraint(LinearConstraint.sum((0, 1, 2), 1))
    identity_map = BasisEmbedding(sector, small)
    _, mask = identity_map.project(small.all_states())
    np.testing.assert_array_equal(mask, np.asarray(small.all_states()).sum(-1) == 1)
    with pytest.raises(TypeError):
        BasisEmbedding(None, large)
    with pytest.raises(ValueError):
        BasisEmbedding(small, large)
    with pytest.raises(ValueError):
        BasisEmbedding(small, large, encode=lambda x: x)
    with pytest.raises(TypeError):
        BasisEmbedding(small, large, encode=1, decode=2)
    broken = BasisEmbedding(small, large, encode=lambda x: x, decode=lambda x: x)
    for operation, width in (
        (broken.embed, 3),
        (broken.project, 6),
        (embed.embed, 4),
        (embed.project, 3),
    ):
        with pytest.raises(ValueError):
            operation(jnp.zeros(width))


@pytest.mark.parametrize(
    "args,exc",
    [((0, 1, True), TypeError), ((0, 0, 2), ValueError), ((0, 1, 0), ValueError)],
)
def test_invalid_local_ranges(args, exc):
    with pytest.raises(exc):
        LocalRange(*args)


def test_shape_and_label_conventions():
    assert [normalize_labels(x) for x in (None, 2, "xy", ("y", "x"), 3.5)] == [
        (),
        (0, 1),
        ("xy",),
        ("y", "x"),
        (3.5,),
    ]
    with pytest.raises(ValueError):
        normalize_labels(-2)
    with pytest.raises(ValueError):
        batch_shape(-1)
    assert canonical_dtype(None, True) == np.bool_
    with pytest.raises(ValueError):
        ExplicitLocalSpace(())
    for n, error in ((True, TypeError), (0, ValueError)):
        with pytest.raises(error):
            VectorRange((1, 2), n)
