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


"""One-site proposal laws and equilibrium flows on heterogeneous finite lattices."""

import jax.numpy as jnp
import pytest

from neuralqx.hilbert import CallableDiscreteConstraint
from neuralqx.hilbert import ExplicitLocalSpace
from neuralqx.hilbert import HeterogeneousDiscreteHilbert
from neuralqx.hilbert import HeterogeneousLocalSpace
from neuralqx.hilbert import LocalRange
from neuralqx.sampler import MetropolisLocal
from neuralqx.sampler import MetropolisNeighbor

from ..reference import check_kernel
from ..reference import path_graph
from ..reference import single_site_proposal

DOMAINS = {
    "binary": ((0, 1), (0, 1)),
    "different-binary": ((-3, 1), (2, 4)),
    "mixed-cardinality": ((3,), (-2, 0, 2, 4)),
    "half-steps": ((-0.5, 0, 0.5), (1, 1.5)),
    "unordered-explicit": ((5, -2, 1), (8, 0)),
    "fractional-explicit": ((1.5, -0.5, 3.25), (2.5,)),
}


def lattice(name, constraint=None):
    domains = DOMAINS[name]
    if "explicit" in name:
        spaces = [ExplicitLocalSpace(d) for d in domains]
    else:
        spaces = [
            LocalRange(d[0], d[1] - d[0] if len(d) > 1 else 1, len(d)) for d in domains
        ]
    return HeterogeneousDiscreteHilbert(
        path_graph(2),
        HeterogeneousLocalSpace(edge_spaces=dict(enumerate(spaces))),
        constraint=constraint,
    )


@pytest.mark.parametrize(
    "kind,factory", [("local", MetropolisLocal), ("neighbor", MetropolisNeighbor)]
)
@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("power", [1.0, 2.0])
def test_one_step_proposal_and_accepted_probability(domain, kind, factory, power):
    basis, q = single_site_proposal(DOMAINS[domain], kind)
    sampler = factory(lattice(domain), n_chains=len(basis) * 2048, machine_pow=power)
    check_kernel(
        sampler,
        basis,
        q,
        replicates=2048,
        parameters=jnp.asarray([0.11 + 0.9j, -0.17 + 0.2j]),
    )


@pytest.mark.parametrize(
    "kind,factory", [("local", MetropolisLocal), ("neighbor", MetropolisNeighbor)]
)
@pytest.mark.parametrize("domain", ["binary", "half-steps", "unordered-explicit"])
def test_forbidden_proposal_mass_returns_to_source(domain, kind, factory):
    domains = DOMAINS[domain]
    limit = sum(max(d) for d in domains)
    basis, q = single_site_proposal(domains, kind, lambda x: sum(x) < limit)
    constraint = CallableDiscreteConstraint(lambda x: x.sum(axis=-1) < limit)
    sampler = factory(lattice(domain, constraint), n_chains=len(basis) * 2048)
    check_kernel(
        sampler, basis, q, replicates=2048, parameters=jnp.asarray([0.13, -0.19])
    )
