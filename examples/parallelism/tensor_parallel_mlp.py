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


"""Split a neural charge wavefunction across pairs of CPU workers.

Each pair cooperates on the hidden layers while two independent groups
sample different chains. Inspect the partitioned dimensions and measure
the common electric energy.
"""

import os


def main():
    # Choose 4 logical CPU devices before importing the simulation stack.
    os.environ["JAX_PLATFORMS"] = "cpu"
    # These devices share a single host and process.
    os.environ["JAX_NUM_CPU_DEVICES"] = "4"
    # Select the work axes for this example.
    os.environ["NEURALQX_SHARDING"] = "samples,tensor"
    # Partition hidden features between two cooperating workers.
    os.environ["NEURALQX_MESH_TENSOR_AXIS_SIZE"] = "2"
    # Import the simulation stack only after configuring the process.
    import neuralqx as nqx

    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Assign a cyclic charge from -2 through 2 to each link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Initialise hidden weights directly in their assigned tensor shards.
    network = nqx.nn.init_tensor_parallel(
        lambda: nqx.nn.MLP(
            space.size, hidden_features=(32, 32), complex_output=False, rngs=8
        )
    )
    # Resolve the global shape and partitioning of each layer.
    plan = nqx.nn.tensor_parallel_plan(network)
    # Inspect only the matrix weights to make the two contractions visible.
    for entry in plan.parameters:
        # A two-dimensional weight maps inputs into output features.
        if len(entry.shape) == 2:
            # A tensor axis marks the dimension divided among workers.
            print(f"{entry.path}   shape = {entry.shape}   placement = {entry.spec}")

    # Use independent chains with local label replacements.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Measure the electric cost of the first link with the sharded network.
    q = nqx.lqx.LqxWCL1D(space).number(0)
    # Count only independent draws when estimating the error.
    stats = state.expect(q @ q)
    # Both tensor partners participate in the same prediction.
    print(
        f"Independent chain groups = {sampler.sample_device_count}   <q²> = {stats.mean.real:.5f} ± {stats.error_of_mean:.5f}"
    )


if __name__ == "__main__":
    main()
