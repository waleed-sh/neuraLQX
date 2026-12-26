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


"""Check spin-zero multiplicities using magnetic weights of SU(2) tensor products."""

from itertools import product
from math import comb

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import jax
from neuralqx.hilbert.su2.layout import channel_max_label
from neuralqx.hilbert.su2.recoupling import all_left_comb_channels
from neuralqx.hilbert.su2.recoupling import allowed_couplings
from neuralqx.hilbert.su2.recoupling import count_left_comb_channels
from neuralqx.hilbert.su2.recoupling import coupling_ok
from neuralqx.hilbert.su2.recoupling import coupling_ok_py
from neuralqx.hilbert.su2.recoupling import expected_channel_count
from neuralqx.hilbert.su2.recoupling import first_left_comb_channels
from neuralqx.hilbert.su2.recoupling import left_comb_valid
from neuralqx.hilbert.su2.recoupling import left_comb_valid_py

from .reference import singlets


@given(spins=st.lists(st.integers(0, 3), min_size=0, max_size=7).map(tuple))
def test_channel_count_is_the_spin_zero_multiplicity(spins):
    n = len(spins)
    maxima = tuple(min(sum(spins[:k]), sum(spins[k:])) for k in range(2, n - 1))
    paths = all_left_comb_channels(spins, maxima)
    multiplicity = singlets(spins)
    assert len(set(paths)) == len(paths) == multiplicity
    assert count_left_comb_channels(spins, maxima) == multiplicity
    first = first_left_comb_channels(spins, maxima)
    assert first == (min(paths) if paths else None)
    for path in paths:
        assert len(path) == max(n - 3, 0)
        assert left_comb_valid_py(spins, path)
        if path:
            # Resolving each internal spin breaks the intertwiner into three-leg singlets.
            previous = spins[0]
            for partner, intermediate in zip(
                spins[1 : 1 + len(path)], path, strict=True
            ):
                assert singlets((previous, partner, intermediate)) == 1
                previous = intermediate
            assert singlets((previous, spins[-2], spins[-1])) == 1


@pytest.mark.jaxjit
def test_clebsch_gordan_products_match_magnetic_weights_for_every_small_triple():
    triples = np.array(list(product(range(5), range(5), range(9))))
    expected = np.array([singlets(row) == 1 for row in triples])
    np.testing.assert_array_equal(jax.jit(coupling_ok)(*triples.T), expected)
    np.testing.assert_array_equal([coupling_ok_py(*row) for row in triples], expected)
    for a, b in product(range(5), repeat=2):
        actual = allowed_couplings(a, b, 5)
        assert actual == tuple(j for j in range(6) if singlets((a, b, j)))
        assert sum(j + 1 for j in allowed_couplings(a, b, a + b)) == (a + 1) * (b + 1)


@pytest.mark.parametrize("pairs", range(6))
def test_half_spin_singlets_are_counted_by_the_catalan_numbers(pairs):
    n = 2 * pairs
    spins = (1,) * n
    maxima = tuple(channel_max_label(1, n, slot) for slot in range(max(n - 3, 0)))
    assert count_left_comb_channels(spins, maxima) == comb(2 * pairs, pairs) // (
        pairs + 1
    )
    all_channels = all_left_comb_channels(spins, maxima)
    assert all_left_comb_channels(spins, maxima, limit=1) == all_channels[:1]
    assert all_left_comb_channels(spins, maxima, limit=0) == ()
    if maxima:
        assert tuple(map(max, zip(*all_channels, strict=True))) == maxima


@pytest.mark.jaxjit
@pytest.mark.parametrize(
    "spins", [(), (0,), (1,), (1, 1), (2, 1), (1, 2, 1), (1, 1, 1, 1), (1, 2, 1, 2, 2)]
)
def test_batched_device_admissibility_and_channel_cutoffs(spins):
    slots = max(len(spins) - 3, 0)
    candidates = list(product(range(5), repeat=slots))
    valid = set(all_left_comb_channels(spins, (4,) * slots))
    labels = jnp.asarray(candidates, dtype=jnp.int32).reshape(len(candidates), slots)
    accepts = jax.jit(
        jax.vmap(
            lambda channel: left_comb_valid(jnp.array(spins, dtype=jnp.int32), channel)
        )
    )
    np.testing.assert_array_equal(accepts(labels), [row in valid for row in candidates])
    assert [left_comb_valid_py(spins, row) for row in candidates] == [
        row in valid for row in candidates
    ]
    wrong = (0,) * (slots + 1)
    assert not left_comb_valid_py(spins, wrong)
    assert not bool(left_comb_valid(jnp.asarray(spins), jnp.asarray(wrong)))
    assert all_left_comb_channels(spins, wrong) == ()
    assert first_left_comb_channels(spins, wrong) is None
    assert count_left_comb_channels(spins, wrong) == 0


def test_cutoffs_and_forbidden_intermediate_channels():
    with pytest.raises(ValueError):
        expected_channel_count(-1)
    for args, error in [
        ((-1, 4, 0), ValueError),
        ((1, -1, 0), ValueError),
        ((1, 3, 0), IndexError),
    ]:
        with pytest.raises(error):
            channel_max_label(*args)
    assert allowed_couplings(4, 0, 2) == ()
    assert first_left_comb_channels((2, 0, 0, 2), (1,)) is None
    assert not left_comb_valid_py((2, 2, 2, 2, 2), (4, 0))
