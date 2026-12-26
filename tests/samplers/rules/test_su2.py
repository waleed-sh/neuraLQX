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


"""Complete SU(2) proposal and accepted kernels with independent Clebsch-Gordan support."""

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.graph import Graph
from neuralqx.hilbert import SU2Hilbert
from neuralqx.hilbert.su2.proposals.metropolis import propose_metropolis
from neuralqx.sampler import FunctionalRule
from neuralqx.sampler import MetropolisExchange
from neuralqx.sampler import MetropolisSampler
from neuralqx.sampler import MetropolisSU2
from neuralqx.sampler import SU2ExchangeRule
from neuralqx.sampler import SU2MetropolisRule

from ..reference import check_kernel
from ..reference import levels
from ..reference import log_model
from .su2_reference import channel_law
from .su2_reference import component_matrix
from .su2_reference import dipole_states

FAMILIES = ("loop", "edge", "vertex", "global", "exchange")
A, B = (0, 0, 0), (1, 0, 0)


def dipole(n, cutoff, **kwargs):
    return SU2Hilbert(Graph([(A, B, k) for k in range(n)]), two_j_max=cutoff, **kwargs)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("geometry", ["four-edges", "six-odd", "even-spin-two"])
def test_each_conditional_move_including_intertwiner_multiplicity(family, geometry):
    n, cutoff, sector = {
        "four-edges": (4, 1, None),
        "six-odd": (6, 1, (1,) * 6),
        "even-spin-two": (3, 2, (0, 0, 0)),
    }[geometry]
    basis = dipole_states(n, cutoff, sector)
    space = dipole(n, cutoff)
    stay = 0.125
    pairs = ((0, 1), (1, 2)) if family == "exchange" else None
    if family == "exchange":
        rule = SU2ExchangeRule(
            edge_parity=sector, exchange_pairs=pairs, stay_probability=stay
        )
    else:
        # Exercise the shipped component in isolation. The public mixed rule
        # requires a positive global weight to guarantee eventual reachability.
        weights = tuple(float(f == family) for f in FAMILIES)

        def transition(s, apply, params, state, key, x):
            return propose_metropolis(
                s.hilbert,
                key,
                x,
                weights=weights,
                stay_probability=stay,
                coherent_loop_probability=0.4,
                edge_parity=sector,
            )

        rule = FunctionalRule(transition)
    q = component_matrix(basis, n, cutoff, sector, family, pairs, coherence=0.4)
    q = (1 - stay) * q + stay * np.eye(len(basis))
    sampler = MetropolisSampler(space, rule=rule, n_chains=len(basis) * 1024)
    check_kernel(
        sampler,
        basis,
        q,
        replicates=1024,
        parameters=jnp.linspace(-0.11, 0.16, space.size),
    )


@pytest.mark.jaxjit
@pytest.mark.parametrize(
    "cutoff,sector,weights",
    [
        (1, None, (0.2, 0.15, 0.25, 0.25, 0.15)),
        (2, (0, 0, 0), (0.35, 0.15, 0.2, 0.3)),
        (1, (1,) * 6, (0.1, 0.15, 0.25, 0.35, 0.15)),
    ],
)
def test_public_mixture_is_sum_of_separately_accepted_kernels(cutoff, sector, weights):
    n = len(sector) if sector else 4
    basis = dipole_states(n, cutoff, sector)
    space = dipole(n, cutoff)
    stay = 0.19
    sampler = MetropolisSU2(
        space,
        weights=weights,
        edge_parity=sector,
        stay_probability=stay,
        coherent_loop_probability=0.75,
        n_chains=len(basis) * 2048,
    )
    pieces = [
        ((1 - stay) * w, component_matrix(basis, n, cutoff, sector, f, coherence=0.75))
        for f, w in zip(FAMILIES[: len(weights)], weights, strict=True)
    ]
    pieces.append((stay, np.eye(len(basis))))
    check_kernel(
        sampler,
        basis,
        sum(w * q for w, q in pieces),
        components=pieces,
        replicates=2048,
        parameters=jnp.linspace(-0.17, 0.23, space.size),
    )


@pytest.mark.parametrize(
    "cutoff,sector", [(0, None), (1, None), (2, None), (2, (0,) * 4), (2, (1,) * 4)]
)
def test_global_mass_contains_the_unconditioned_probability_of_every_valid_draw(
    cutoff, sector
):
    n = 4
    basis = dipole_states(n, cutoff, sector)
    space = dipole(n, cutoff)
    rule = SU2MetropolisRule(edge_parity=sector)
    expected = []
    for row in basis:
        e = tuple(row[:n])
        probability = 1 if cutoff == 0 or sector is not None else 1 / 2 ** (n - 1)
        probability /= np.prod([len(range(v % 2, cutoff + 1, 2)) for v in e])
        law = channel_law(e)
        expected.append(probability * law[(row[4],)] * law[(row[5],)])
    np.testing.assert_allclose(
        np.exp(rule.global_log_proposal(space, basis[None]))[0], expected, atol=2e-7
    )
    invalid = basis[:1].copy()
    invalid[0, 0] = cutoff + 1
    assert np.isneginf(rule.global_log_proposal(space, invalid)).all()
    if sector is not None:
        outside = dipole_states(n, cutoff, None)
        outside = outside[np.any(outside[:, :n] % 2 != sector, axis=1)]
        assert np.isneginf(rule.global_log_proposal(space, outside)).all()


@pytest.mark.parametrize(
    "parity,initial,warmup",
    [
        (None, None, None),
        (None, (0,) * 6, 0),
        (0, None, 0),
        (1, None, 3),
        ((1, 1, 0, 0), None, None),
    ],
)
def test_initialization_and_sector_stay_valid_through_real_chains(
    parity, initial, warmup
):
    space = dipole(4, 1, init_warmup=warmup)
    sampler = MetropolisSU2(
        space, edge_parity=parity, initial_state=initial, n_chains=16
    )
    state = sampler.reset(log_model, jnp.zeros(space.size), key=4)
    if initial is not None:
        np.testing.assert_array_equal(
            state.sigma, np.broadcast_to(initial, state.sigma.shape)
        )
    draws, end = sampler.sample(
        log_model, jnp.zeros(space.size), state=state, chain_length=6
    )
    allowed = {
        tuple(x)
        for x in dipole_states(
            4, 1, None if parity is None else tuple(np.broadcast_to(parity, (4,)))
        )
    }
    assert all(tuple(x) in allowed for x in draws.reshape(-1, space.size).tolist())
    assert int(end.n_steps) == 16 * sampler.sweep_size * 6
    assert isinstance(MetropolisSampler(space).rule, SU2MetropolisRule)


@pytest.mark.parametrize(
    "options,match",
    [
        ({"weights": (1, 2)}, "weights"),
        ({"weights": (1, 0, 1, 0)}, "global"),
        ({"weights": (0, 0, -1, 1)}, "weights"),
        ({"weights": (1e308, 1e308, 0, 1)}, "finite"),
        ({"weights": (1, 0, 0, np.nan)}, "finite"),
        ({"stay_probability": 0}, "stay_probability"),
        ({"stay_probability": 1}, "stay_probability"),
        ({"coherent_loop_probability": 1.1}, "coherent_loop"),
        ({"edge_parity": [2]}, "binary"),
        ({"exchange_pairs": [(0, 1.5)]}, "integer"),
        ({"initial_state": [0.5]}, "integer"),
        ({"exchange_pairs": [(0, 0)]}, "distinct"),
        ({"edge_parity": [1, 0, 0, 0]}, "even"),
        ({"initial_state": [4]}, "size"),
        ({"initial_state": (1,) * 4 + (3, 3)}, "gauge invariant"),
        ({"edge_parity": 0, "initial_state": (1,) * 4 + (0, 0)}, "edge_parity"),
    ],
)
def test_invalid_mixture_sector_and_warm_start(options, match):
    with pytest.raises(ValueError, match=match):
        MetropolisSU2(dipole(4, 1), n_chains=1, **options).init_state(
            log_model, jnp.zeros(6), key=0
        )


def test_wrong_sampling_rule_for_spin_network():
    with pytest.raises(TypeError, match="SU2GaugeInvariantHilbert"):
        MetropolisSU2(levels())
    with pytest.raises(ValueError, match="SU2ExchangeRule"):
        MetropolisExchange(dipole(4, 1), clusters=[(0, 1)])
    with pytest.raises(ValueError, match="pure exchange"):
        SU2ExchangeRule(weights=(0, 0, 0.5, 0, 0.5))
