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


"""Monte Carlo statistics containers."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from neuralqx.utils.struct import Struct
from neuralqx.utils.struct import field

from .formatting import scalar_item
from .formatting import stats_repr


class Stats(Struct):
    """Summary statistics for a scalar Monte Carlo observable.

    ``tau_int`` is the integrated autocorrelation time in draws, with 0.5
    for independent observations. It is specific to the observable. For
    the fast multiple-chain estimate it is inferred from the variance of
    chain means. Undefined estimates are NaN. Manually assembled summaries
    may omit this diagnostic by leaving it as None.
    """

    mean: Any
    variance: Any
    error_of_mean: Any
    n_samples: Any
    # Creating a device array during import can preempt JAX distributed startup.
    r_hat: Any = field(default_factory=lambda: jnp.asarray(jnp.nan))
    tau_int: Any = None

    @property
    def effective_sample_size(self) -> Any:
        """Return ``N / (2 * tau_int)``, or NaN for undefined time estimates.

        This counts independent draws with equivalent sampling variance.
        Negative serial correlation can produce a value larger than N.
        This diagnostic is distinct from importance-weight ESS.
        """
        if self.tau_int is None:
            return jnp.asarray(jnp.nan)
        valid = self.tau_int > 0
        return jnp.where(
            valid, self.n_samples / jnp.where(valid, 2 * self.tau_int, 1), jnp.nan
        )

    @property
    def ess(self) -> Any:
        """Alias for the autocorrelation-corrected effective sample size."""
        return self.effective_sample_size

    @property
    def error(self) -> Any:
        """Alias for the Monte Carlo standard error of the mean."""
        return self.error_of_mean

    @property
    def R_hat(self) -> Any:
        """Alias using the common diagnostic name."""
        return self.r_hat

    @property
    def Sigma(self) -> Any:
        """NetKet-compatible alias for ``error_of_mean``."""
        return self.error_of_mean

    def to_dict(self) -> dict[str, Any]:
        """Return a logging-friendly dictionary."""
        values = {
            "Mean": scalar_item(self.mean),
            "Variance": scalar_item(self.variance),
            "Sigma": scalar_item(self.error_of_mean),
            "R_hat": scalar_item(self.r_hat),
            "N": scalar_item(self.n_samples),
        }

        if self.tau_int is not None:
            values.update(TauInt=scalar_item(self.tau_int), ESS=scalar_item(self.ess))
        return values

    def to_compound(self) -> tuple[str, dict[str, Any]]:
        """Return a compound logging payload."""
        return "Mean", self.to_dict()

    def real(self) -> Stats:
        """Return stats with a real-valued mean."""
        return self.replace(mean=jnp.real(self.mean))

    def imag(self) -> Stats:
        """Return stats with an imaginary-valued mean."""
        return self.replace(mean=jnp.imag(self.mean))

    def __repr__(self) -> str:
        return stats_repr(self.mean, self.error_of_mean, self.variance, self.r_hat)


__all__ = ["Stats"]
