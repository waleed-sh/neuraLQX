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


"""Suppress charge defects on an unrestricted U(1) plaquette.

Add a modular Gauss penalty to the BF curvature. Measure the two
contributions separately and estimate how much Born probability lands
in the physical sector after optimisation.
"""

import jax.numpy as jnp
import optax

import jax
import neuralqx as nqx


def log_wave(parameters, states):
    """Learn a weight for vertex defects and a width for the electric field."""
    # Adjacent edges follow the same orientation around the ring.
    difference = states - jnp.roll(states, 1, axis=-1)
    # Map each residual into the three-charge interval.
    defects = (difference + 1) % 3 - 1
    # Keep the electric width independent of the cost of violating Gauss law.
    return -parameters["gauss"] * jnp.sum(defects**2, axis=-1) - parameters[
        "electric"
    ] * jnp.sum(states**2, axis=-1)


def propose(sampler, apply_fn, parameters, sampler_state, key, sigma):
    """Mix local changes with closed-loop translations to connect flux sectors."""
    # Draw a shift direction and a link or the complete loop independently.
    move_key, sign_key = jax.random.split(key)
    # The extra index denotes a simultaneous change on all four links.
    move = jax.random.randint(move_key, (*sigma.shape[:-1], 1), 0, 5)
    # Make the two directions equiprobable.
    step = jnp.where(jax.random.bernoulli(sign_key, shape=move.shape), 1, -1)
    # Shift one link or the entire circulation.
    mask = (jnp.arange(4) == move) | (move == 4)
    # Wrap the charges in the finite cyclic group.
    new = (sigma + mask * step + 1) % 3 - 1
    # The reverse move has the same proposal probability.
    return nqx.sampler.TransitionOutput(sigma=new.astype(sigma.dtype))


def main():
    # Arrange four links in cyclic order around a square.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Orient every link in the direction of increasing circulation.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Keep the nonphysical sectors available during training.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=1)
    # Sum the elementary loop defects of the Abelian BF model.
    model = nqx.lqx.LqxWCL1D(space)
    # Use the positive curvature constraint directly as the objective.
    curvature = model.curvature_constraint
    # Penalise the cyclic imbalance of each vertex.
    penalty = model.gauss_constraint(modular=True)
    # Weight the gauge penalty relative to the curvature cost.
    objective = curvature + 2.0 * penalty

    # Keep closed flux sectors connected as isolated defects become rare.
    sampler = nqx.sampler.MetropolisSampler(
        space, rule=nqx.sampler.FunctionalRule(propose), n_chains=16
    )
    # Begin with a preference for small electric flux.
    parameters = {"gauss": jnp.array(0.0), "electric": jnp.array(0.3)}
    # Train both coefficients on the unrestricted product space.
    state = nqx.vqs.VariationalState(
        sampler,
        apply_fn=log_wave,
        parameters=parameters,
        n_samples=1024,
        n_discard_per_chain=24,
        sampler_seed=11,
    )
    # Optimise the combined cost while leaving the two observables accessible.
    driver = nqx.driver.VMC(objective, optax.adam(0.04), variational_state=state)
    # Keep a short record of the progression towards the physical sector.
    physical = nqx.hilbert.U1GaugeInvariantHilbert(
        graph, cutoff=1, auto_constraint=True
    )
    # Carry optimiser moments across the three training stages.
    for steps in (20, 40, 60):
        # Continue training from the previous network.
        driver.run(steps, show_progress=False)
        # Separate the two contributions using one common sample.
        stats = driver.estimate({"Gauss": penalty, "BF": curvature})
        # Count states with exactly vanishing modular imbalance.
        fraction = jnp.mean(physical.is_valid(state.samples))
        # A finite penalty can leave weight outside the physical sector.
        print(
            f"step = {driver.step_count:3d}   Gauss = {stats['Gauss'].mean.real:.4f}   BF = {stats['BF'].mean.real:.4f}   physical weight = {fraction:.3f}"
        )


if __name__ == "__main__":
    main()
