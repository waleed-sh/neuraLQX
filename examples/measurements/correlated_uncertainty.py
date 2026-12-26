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


"""Estimate how autocorrelation affects the error on a flux measurement.

Compare the independent-draw approximation with blocking and an FFT
estimate of the autocovariance on the very same chain histories.
"""

import jax.numpy as jnp

import neuralqx as nqx


def log_gaussian(alpha, states):
    """Penalise large electric flux on every link."""
    # The Born density has exponent -alpha times the squared flux.
    return -0.5 * alpha * jnp.sum(states**2, axis=-1)


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Use many charge levels and record each nearest-level attempt.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=5)
    # Adjacent stored points are deliberately correlated.
    sampler = nqx.sampler.MetropolisNeighbor(space, n_chains=8, sweep_size=1)
    # Warm up before the uncertainty study.
    _, chain = sampler.sample(log_gaussian, 0.15, key=57, chain_length=512)
    # Gather a long trajectory on each chain.
    samples, _ = sampler.sample(log_gaussian, 0.15, state=chain, chain_length=4096)
    # Retain the time and chain axes of the chosen link.
    flux = samples[..., 0].astype(float)

    # Measure how each error model treats the correlations.
    for method, options in [
        ("iid", {}),
        ("blocking", {"block_size": 128}),
        ("fft", {}),
    ]:
        # Reuse the same observable for a direct comparison.
        stats = nqx.vqs.statistics(flux, method=method, **options)
        # The effective count describes uncertainty in this particular mean.
        print(
            f"{method:9}   standard error = {stats.error_of_mean:.5f}   effective samples = {stats.effective_sample_size:.0f}"
        )


if __name__ == "__main__":
    main()
