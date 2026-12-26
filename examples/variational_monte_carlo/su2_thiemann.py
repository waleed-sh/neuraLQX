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


"""Minimise the Euclidean Thiemann constraint on a K5 spin network.

Use complex amplitudes and the ordering H_v† H_v at each vertex.
The final area measurement probes the geometry retained after a short
optimisation. A small sampled residual alone cannot establish convergence.
"""

import optax

import neuralqx as nqx


def main():
    # Create a spatial K5 graph with reproducible vertex orientations.
    graph = nqx.graph.K5Graph(random_embedding=True, random_embedding_seed=731)
    # Couple spins zero and one half to a singlet at every vertex.
    space = nqx.hilbert.SU2Hilbert(graph, two_j_max=1)
    # Select the fixed-graph SU(2) Euclidean constraint.
    model = nqx.lqx.LqxSU2(space)
    # Minimise the sum of local squared norms ||H_v psi||².
    objective = model.thiemann_quadratic_constraint(alternative=True)

    # Give the wavefunction independent log-magnitude and phase outputs.
    network = nqx.nn.MLP(
        space.size,
        hidden_features=(8, 8),
        activation="tanh",
        complex_output=True,
        rngs=7,
    )
    # Mix loop, intertwiner and global moves at the spin-one-half cutoff.
    sampler = nqx.sampler.MetropolisSU2(
        space, n_chains=8, weights=(0.6, 0.0, 0.3, 0.1), sweep_size=4
    )
    # Use a fresh sampling seed and discard the initial sweeps.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=256, n_discard_per_chain=16, sampler_seed=11
    )
    # Regularise the natural-gradient solve for this short run.
    sr = nqx.optimizer.SR(diag_shift=0.05)
    # Pass the local terms as a sum so that different vertices never interfere.
    driver = nqx.driver.VMC(
        objective,
        optax.sgd(0.04),
        variational_state=state,
        preconditioner=sr,
        loss_name="Constraint",
    )
    # Minimise the common residual over twenty updates.
    driver.run(20, show_progress=False)

    # Measure a closed surface enclosing one four-valent vertex.
    area = model.get_area(graph.edges_at(graph.vertices[0]))
    # Use a larger fresh sample for the final observables.
    state.n_samples = 1024
    # Evaluate the geometry and residual on the same optimised state.
    observables = driver.estimate({"Constraint": objective, "Area": area})
    # Keep uncertainty estimates alongside each mean.
    for name, stats in observables.items():
        # Report dimensionless values in the model's unit flux scale.
        print(f"{name} = {stats.mean.real:.6f} ± {stats.error_of_mean:.6f}")


if __name__ == "__main__":
    main()
