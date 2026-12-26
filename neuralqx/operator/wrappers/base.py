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


"""Base classes for operator wrappers."""

from __future__ import annotations

import abc

from neuralqx.hilbert import AbstractHilbertSpace
from neuralqx.operator.abstract import AbstractOperator
from neuralqx.operator.computational import ComputationalOperator
from neuralqx.utils.struct import field

from ._utils import validate_computational_operator
from ._utils import validate_wrapped_operator


def _wrapped_hilbert(wrapper: WrappedOperator) -> AbstractHilbertSpace:
    """Derive the wrapper Hilbert space from its parent operator."""
    validate_wrapped_operator(wrapper.operator)
    return wrapper.operator.hilbert


def _computational_wrapped_hilbert(
    wrapper: ComputationalWrappedOperator,
) -> AbstractHilbertSpace:
    """Derive the computational wrapper Hilbert space from its parent."""
    validate_computational_operator(wrapper.operator)
    return wrapper.operator.hilbert


class WrappedOperator(AbstractOperator, metaclass=abc.ABCMeta):
    r"""Base class for a lazy object built from one operator.

    The Hilbert space is derived from `operator`, so the wrapper cannot be
    assigned an unrelated basis. This base supports semantic objects such as
    $A^\dagger A$ and expectation penalties. It does not require a connectivity
    kernel. Use `ComputationalWrappedOperator` when the wrapper itself must
    produce discrete matrix rows.

    Attributes:
        operator (AbstractOperator): Parent operator from which this wrapper is constructed.
    """

    hilbert: AbstractHilbertSpace = field(
        static=True,
        init=False,
        derived=_wrapped_hilbert,
    )
    """Hilbert space defining the operator basis."""

    operator: AbstractOperator
    """Parent operator from which this wrapper is constructed."""

    @property
    def parent(self) -> AbstractOperator:
        """Alias for the wrapped operator."""
        return self.operator


class ComputationalWrappedOperator(ComputationalOperator, metaclass=abc.ABCMeta):
    """Base class for a wrapper that evaluates rows of one computational operator.

    The wrapped operator supplies the Hilbert space. Subclasses implement their
    own row transformation while retaining the standard batching, streaming,
    and algebra interfaces. `parent` is an alias for the wrapped operator.

    Attributes:
        operator (ComputationalOperator): Parent operator from which this wrapper is constructed.
    """

    hilbert: AbstractHilbertSpace = field(
        static=True,
        init=False,
        derived=_computational_wrapped_hilbert,
    )
    """Hilbert space defining the operator basis."""

    operator: ComputationalOperator
    """Parent operator from which this wrapper is constructed."""

    @property
    def parent(self) -> ComputationalOperator:
        """Alias for the wrapped operator."""
        return self.operator


__all__ = ["ComputationalWrappedOperator", "WrappedOperator"]
