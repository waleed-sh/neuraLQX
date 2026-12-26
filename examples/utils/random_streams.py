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


"""Split one seed into independent repeats of a flux measurement.

At fixed Gaussian stiffness the different runs probe sampling noise.
Compare the spread of repeated estimates with the typical error assigned
to a single run, using independent random streams for each repetition.
"""

import jax.numpy as jnp
import numpy as np

import neuralqx as nqx
from neuralqx.jax.random import split_key


def log_gaussian(alpha, states):
    """Penalise large electric flux on every link."""
    # The Born density has exponent -alpha times the squared flux.
    return -0.5 * alpha * jnp.sum(states**2, axis=-1)


def main():
    # Isolate one electric degree of freedom on a single link.
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    # Retain a symmetric set of charges in the Gaussian tails.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=5)
    # Separate retained observations by several local Metropolis proposals.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16, sweep_size=4)
    # Create eight reproducible streams from one experiment seed.
    keys = split_key(52, num=8)
    # Keep one energy estimate per independent run.
    estimates = []
    # Keep the errors reported by those individual runs.
    errors = []
    # Restart each set of chains with a distinct key.
    for run, key in enumerate(keys, start=1):
        # Equilibrate this ensemble at a common stiffness.
        _, chain = sampler.sample(log_gaussian, 0.65, key=key, chain_length=64)
        # Continue from the end of warmup with that ensemble's stream.
        samples, _ = sampler.sample(log_gaussian, 0.65, state=chain, chain_length=256)
        # Retain the chain and time axes for the error estimate.
        stats = nqx.vqs.statistics(samples[..., 0].astype(jnp.float32) ** 2)
        # Record the observed electric energy in lattice units.
        estimates.append(float(stats.mean))
        # Record the standard error for this stream.
        errors.append(float(stats.error_of_mean))
        # Compare individual estimates before summarising their spread.
        print(f"Run {run}    <q²> = {stats.mean:.5f} ± {stats.error_of_mean:.5f}")

    # Compare like quantities at the scale of a single run.
    print(f"Between-run standard deviation = {np.std(estimates, ddof=1):.5f}")
    # Use the root mean square of the individual standard errors.
    print(f"Typical reported error = {np.sqrt(np.mean(np.square(errors))):.5f}")


if __name__ == "__main__":
    main()
