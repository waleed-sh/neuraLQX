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


"""Identify the normalisation direction of the quantum geometric tensor.

A constant shift of every log amplitude changes the norm but leaves
the physical state unchanged. Evaluate the metric exactly at a uniform
state, where each basis vector has the same Born weight.
"""

import jax.numpy as jnp
import numpy as np

import neuralqx as nqx


def log_wave(parameters, states):
    """Combine the constant, total charge and total electric energy."""
    # Keep one feature vector per configuration.
    features = jnp.stack(
        [jnp.ones(states.shape[:-1]), states.sum(axis=-1), (states**2).sum(axis=-1)],
        axis=-1,
    )
    # Contract only the feature dimension.
    return features @ parameters["coefficients"]


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Use the complete three-charge product basis.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=1)
    # Set the log normalisation, charge bias and electric stiffness to zero.
    parameters = {"coefficients": jnp.zeros(3)}
    # Use an analytic wavefunction with three linear features.
    state = nqx.vqs.VariationalState(
        hilbert=space, apply_fn=log_wave, parameters=parameters, seed=8, n_samples=81
    )
    # At this uniform state one copy of each configuration gives the exact covariance.
    state.samples = space.all_states(max_states=81)[None, ...]
    # Keep zero modes visible by omitting the usual diagonal shift.
    metric = nqx.optimizer.qgt_jacobian_dense(state, diag_shift=0.0)
    # Resolve the independent directions in the metric.
    values, vectors = np.linalg.eigh(metric.to_dense())
    # Display the spectrum and the first eigenvector in feature order.
    print("Metric eigenvalues", values.round(6))
    # Only the constant feature contributes to the null direction.
    print("Null direction in (offset, bias, stiffness)", vectors[:, 0].round(6))


if __name__ == "__main__":
    main()
