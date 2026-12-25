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


"""Estimate how much of a residual lies beyond the variational cutoff.

Embedding the squared action retains all output configurations. The
outgoing residual isolates those outside the basis in which the trial
wavefunction lives. Both are measured from the smaller space.
"""

import neuralqx as nqx


def main():
    # Choose a single link with a finite charge range.
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    # Train or evaluate the wavefunction at the smaller cutoff.
    small = nqx.hilbert.U1Hilbert(graph, cutoff=1)
    # Leave room for one additional shift on both sides.
    large = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Match equal charge labels across the two Hilbert spaces.
    embedding = nqx.hilbert.BasisEmbedding(small, large)
    # Square the shift before restricting its input.
    objective = nqx.lqx.LqxWCL1D(large).get_holonomy(0).squared()
    # Allow the shift to reach every value of the only site.
    support = nqx.operator.SiteSupport(large, ((0,),))
    # Sum over the complete set of output labels for this small problem.
    full = nqx.operator.embed_operator(
        objective, embedding, n_probes=None, output_proposal=support
    )
    # Isolate the part that leaves the variational subspace.
    outside = nqx.operator.outgoing_residual(
        objective, embedding, n_probes=None, output_proposal=support
    )

    # Sample solely from the three retained input charges.
    sampler = nqx.sampler.MetropolisLocal(small, n_chains=8)
    # Initialise a neural wavefunction on the retained charges.
    network = nqx.nn.RBM(small.size, hidden_features=6, complex_output=False, rngs=7)
    # Use the same batch to measure both parts of the residual.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=2048, n_discard_per_chain=16, sampler_seed=17
    )
    # Measure the full squared norm and the part outside the cutoff.
    total, leakage = state.expect(full), state.expect(outside)
    # Express the outgoing contribution as a fraction of the full residual.
    print(
        f"Total squared norm = {total.mean.real:.5f}   outgoing fraction = {leakage.mean.real / total.mean.real:.3%}"
    )


if __name__ == "__main__":
    main()
