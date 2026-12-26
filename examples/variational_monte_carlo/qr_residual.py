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


"""Train a quantum-reduced state by minimising its squared residual.

A Hamilton constraint seeks a zero mode. The square of the total action
keeps interference between the Euclidean and Lorentzian parts. Measure
the root mean square residual in the original constraint units.
"""

import numpy as np
import optax

import neuralqx as nqx


def main():
    # Represent the three reduced directions by a single vertex.
    graph = nqx.graph.SingleVertexGraph(3)
    # Stay away from the zero-flux boundary with a positive lower label.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2, positive_qn=True, qn_start=1)
    # Build the quantum-reduced Hamilton constraint at unit lapse.
    model = nqx.lqx.LqxQR(space)
    # Scale the large matrix elements before taking the squared norm.
    objective = (0.01 * model.constraint).squared()

    # Scale the input charges by the maximum label.
    network = nqx.nn.MLP(
        space.size,
        hidden_features=(16, 16),
        input_scale=5.0,
        activation="tanh",
        complex_output=False,
        rngs=16,
    )
    # Use independent chains with local label replacements.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Minimise the factorised squared estimator.
    driver = nqx.driver.VMC(
        objective, optax.adam(0.01), variational_state=state, loss_name="Residual"
    )
    # Keep the initial and final wavefunctions comparable using a complete basis sum.
    matrix = np.asarray(model.constraint.to_dense(max_states=125))
    # Compare the residual before and after the variational run.
    for label in ("initial", "optimised"):
        # Train only between the two measurements.
        if label == "optimised":
            # The sampler is used for all parameter updates.
            driver.run(40, show_progress=False)
        # Form the normalised state on the 125 retained configurations.
        psi = np.asarray(state.to_array(max_states=125))
        # Restore the original scale by evaluating the unscaled action.
        print(f"{label:9}   RMS constraint = {np.linalg.norm(matrix @ psi):.6f}")


if __name__ == "__main__":
    main()
