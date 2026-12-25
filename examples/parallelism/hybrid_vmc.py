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


"""Optimise a charge network on a two-by-two-by-two logical CPU mesh.

The three axes divide the batch, the electric terms and the neural
network contractions. Tensor partners process the same chains. This
example demonstrates placement on one host and makes no speedup claim.
"""

import os


def main():
    # Choose 8 logical CPU devices before importing the simulation stack.
    os.environ["JAX_PLATFORMS"] = "cpu"
    # These devices share a single host and process.
    os.environ["JAX_NUM_CPU_DEVICES"] = "8"
    # Select the work axes for this example.
    os.environ["NEURALQX_SHARDING"] = "samples,operators,tensor"
    # Assign two partitions to the sample batch during operator evaluation.
    os.environ["NEURALQX_MESH_SAMPLE_AXIS_SIZE"] = "2"
    # Split the four electric terms across two operator partitions.
    os.environ["NEURALQX_MESH_OPERATOR_AXIS_SIZE"] = "2"
    # Partition hidden features between two cooperating workers.
    os.environ["NEURALQX_MESH_TENSOR_AXIS_SIZE"] = "2"
    # Import the simulation stack only after configuring the process.
    import optax

    import neuralqx as nqx
    from neuralqx.jax.tensor_parallel import tensor_mesh

    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Assign a cyclic charge from -2 through 2 to each link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Assign one electric observable to each link.
    model = nqx.lqx.LqxWCL1D(space)
    # Expose the four terms to the operator scheduler.
    charges = [model.number(i) for i in range(graph.n_edges)]
    # Sum the local electric energies without constructing a matrix.
    cost = nqx.operator.SumOperator(tuple(q @ q for q in charges))
    # Initialise the paired hidden layers in their tensor layout.
    network = nqx.nn.init_tensor_parallel(
        lambda: nqx.nn.MLP(
            space.size,
            hidden_features=(32, 32),
            activation="silu",
            complex_output=False,
            rngs=7,
        )
    )
    # Split the chains across the four independent sampling groups.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=32)
    # Use a global sample count with no factor for tensor replication.
    state = nqx.vqs.VariationalState(
        sampler,
        network,
        n_samples=512,
        n_discard_per_chain=16,
        sampler_seed=11,
        chunk_size=128,
    )
    # Follow the redistribution from sampling to operator evaluation and backpropagation.
    driver = nqx.driver.VMC(cost, optax.adam(0.01), variational_state=state)
    # Run ten complete optimisation steps across the mesh.
    driver.run(10, show_progress=False)
    # Measure the updated wavefunction with the same mesh.
    result = state.expect(cost)
    # Report the global quantity alongside the participating mesh axes.
    print(
        f"Mesh = {dict(tensor_mesh().shape)}   electric energy = {result.mean.real:.5f} ± {result.error_of_mean:.5f}"
    )


if __name__ == "__main__":
    main()
