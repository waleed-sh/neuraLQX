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


"""Read a checkpoint's provenance and array inventory before loading it.

Pass a .nqx path to inspect an existing file. With no argument, the script
creates a temporary checkpoint containing a batch of flux samples. Reading
the manifest does not reconstruct the network or allocate the saved arrays.
"""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import neuralqx as nqx
from neuralqx.utils.io.serialization import inspect_checkpoint


def main():
    # Allow a checkpoint from any of the other examples.
    parser = argparse.ArgumentParser(description=__doc__)
    # Default to a demonstration file if the reader has no saved run.
    parser.add_argument(
        "checkpoint", nargs="?", type=Path, help="Path to a .nqx archive"
    )
    # Resolve the optional command-line argument.
    path = parser.parse_args().checkpoint
    # Scope the example file to this invocation.
    with TemporaryDirectory() as directory:
        # Create a checkpoint only when a file was not supplied.
        if path is None:
            # Create a square with one plaquette and four oriented links.
            graph = nqx.graph.Grid2D(2, 2)
            # Solve the cyclic Gauss relations before sampling the physical space.
            space = nqx.hilbert.U1GaugeInvariantHilbert(
                graph, cutoff=2, auto_constraint=True
            )
            # Represent the log amplitude by a real two-layer network.
            network = nqx.nn.MLP(
                space.size,
                hidden_features=(12, 12),
                activation="tanh",
                complex_output=False,
                rngs=7,
            )
            # Update one free flux and reconstruct the dependent charges.
            sampler = nqx.sampler.MetropolisU1Gauge(
                space, n_chains=16, n_edges=1, sweep_size=2
            )
            # Retain 32 samples per chain after equilibration.
            state = nqx.vqs.VariationalState(
                sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
            )
            # Generate the batch that will be included in the archive.
            state.sample()
            # Attach a study label and save the current chains and samples.
            path = state.save(
                Path(directory) / "pilot.nqx",
                include_samples=True,
                metadata={"study": "flux histogram"},
            )
        # Read just the manifest before deciding which data to load.
        manifest = inspect_checkpoint(path)

    # Group the file contents by their top-level keys.
    metadata = manifest["metadata"]
    # Recover the runtime information recorded at the time of saving.
    runtime = metadata["runtime"]
    # Identify the archive and the software versions used to prepare it.
    print(
        f"{path.name}    format {manifest['format_version']}    {runtime['created_utc']}"
    )
    # Report library versions that matter when reconstructing a calculation.
    print("Software", runtime["versions"])
    # Display the annotations supplied by the researcher.
    print("Run metadata", metadata["user"].get("annotations", metadata["user"]))
    # Treat a tree without named branches as one group.
    groups = metadata["subtrees"] or {"root": metadata["tree"]}
    # List the stored groups without unpacking any tensors.
    for name, group in groups.items():
        # Count the scalar entries across the leaves of each group.
        size = sum(math.prod(leaf["shape"]) for leaf in group["leaves"])
        # Make the largest contributors to the checkpoint easy to spot.
        print(f"{name:20s} {len(group['leaves']):4d} arrays    {size:8d} entries")


if __name__ == "__main__":
    main()
