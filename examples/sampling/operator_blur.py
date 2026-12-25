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


"""Sample configurations reached by a flux-changing residual.

A narrow input state may give little Born weight to important outputs of
an operator. Mix in an operator-aware proposal and measure the residual
with the sampling density retained by the variational state.
"""

import jax.numpy as jnp

import neuralqx as nqx


def log_amplitude(parameters, states):
    """Evaluate the electric Gaussian in the charge basis."""
    # Use one trainable stiffness for all charge components.
    return -0.5 * parameters["alpha"] * jnp.sum(states**2, axis=-1)


def main():
    # Isolate one link so the incoming and outgoing charges are easy to interpret.
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    # Assign a cyclic charge from -2 through 2 to each link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Build a charge-dependent translation in a finite cyclic basis.
    model = nqx.lqx.LqxWCL1D(space)
    # Weight the translated amplitude by the charge of the output row.
    action = model.number(0) @ model.get_holonomy(0)
    # Use the positive residual associated with this action.
    objective = action.squared()
    # Mix operator proposals into half the draws.
    blur = nqx.sampler.OperatorBlur(objective, probability=0.5)
    # Let the sampler track the density of the mixture.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=8, operator_blur=blur)
    # Concentrate the input state around the vacuum.
    state = nqx.vqs.VariationalState(
        sampler,
        apply_fn=log_amplitude,
        parameters={"alpha": jnp.array(1.7)},
        n_samples=4096,
        n_discard_per_chain=32,
        sampler_seed=42,
    )
    # Evaluate the weighted squared residual on the blurred batch.
    result = state.expect(objective)
    # Measure how often the proposal visits each output charge.
    counts = jnp.bincount(state.samples[..., 0].ravel() + 2, length=5)
    # Keep the sampling histogram distinct from the corrected expectation.
    print("Proposal counts for q = -2 through 2", counts.tolist())
    # Quote the uncertainty on the weighted residual.
    print(f"Squared residual = {result.mean.real:.5f} ± {result.error_of_mean:.5f}")


if __name__ == "__main__":
    main()
