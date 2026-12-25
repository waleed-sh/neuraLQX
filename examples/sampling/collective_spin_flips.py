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


"""Mix a global spin reversal into local Ising proposals.

The two aligned regions have equal weight at zero field. Whole-chain
flips move directly between them, while single-spin flips allow domain
walls to move. Both proposals are their own inverse.
"""

import jax.numpy as jnp

import jax
import neuralqx as nqx


def log_ising(beta, states):
    """Represent the square root of the classical Ising weight."""
    # Parallel neighbours lower the ferromagnetic energy.
    return 0.5 * beta * jnp.sum(states[..., 1:] * states[..., :-1], axis=-1)


def propose(sampler, apply_fn, parameters, sampler_state, key, sigma):
    """Choose one spin or the entire chain independently in every row."""
    # Separate the random draws for positions and move types.
    site_key, move_key = jax.random.split(key)
    # Choose one spin for each chain.
    site = jax.random.randint(site_key, (*sigma.shape[:-1], 1), 0, sigma.shape[-1])
    # Attempt a global inversion ten percent of the time.
    global_flip = jax.random.bernoulli(move_key, 0.1, site.shape)
    # Combine the two self-inverse proposals into a single mask.
    flip = global_flip | (jnp.arange(sigma.shape[-1]) == site)
    # Symmetry of the proposal gives a zero log correction.
    return nqx.sampler.TransitionOutput(sigma=jnp.where(flip, -sigma, sigma))


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Use Pauli Z eigenvalues for the spin on each edge.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((-1, 1))
    )
    # Turn the mixed update into a sampler transition rule.
    rule = nqx.sampler.FunctionalRule(propose, name="local_or_global")
    # Retain a configuration after every attempt to resolve magnetisation jumps.
    sampler = nqx.sampler.MetropolisSampler(space, rule=rule, n_chains=8, sweep_size=1)
    # Discard the initial transient at inverse temperature two.
    _, chain = sampler.sample(log_ising, 2.0, key=31, chain_length=128)
    # Follow each chain through the two magnetised regions.
    samples, _ = sampler.sample(log_ising, 2.0, state=chain, chain_length=1024)
    # Average spins along the chain for each saved point.
    moment = samples.mean(axis=-1)
    # Count direct changes of sign between successive samples.
    switches = jnp.sum(moment[:, 1:] * moment[:, :-1] < 0, axis=1)
    # Compare the net magnetisation with the magnitude in a typical configuration.
    print(f"<m> = {moment.mean():+.4f}   <|m|> = {jnp.abs(moment).mean():.4f}")
    # Resolve sign changes per independent trajectory.
    print("Sign changes per chain", switches.tolist())


if __name__ == "__main__":
    main()
