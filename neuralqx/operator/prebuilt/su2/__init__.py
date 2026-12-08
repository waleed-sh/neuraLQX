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


"""Geometry, fundamental holonomies and Euclidean vertex constraints for SU(2).

Area, vertex volume and Wilson loops act on spin networks in a
[gauge invariant SU(2) Hilbert space][neuralqx.hilbert.SU2GaugeInvariantHilbert].
An open holonomy acts on a [Peter-Weyl link Hilbert space][neuralqx.hilbert.SU2PeterWeylHilbert],
which retains a magnetic index at each end of an edge. A fixed-spin volume
action accepts coefficients in the intertwiner basis of a single vertex.
"""

from ._cache import clear_tensor_cache
from ._cache import configure_tensor_cache
from ._cache import tensor_cache_info
from ._tables import CompilationBudget
from .area import AreaOperator
from .edge_holonomy import EdgeHolonomyOperator
from .hamiltonian import EuclideanVertexConstraint
from .hamiltonian import Thiemann3p1VertexConstraintOperator
from .holonomy import HolonomyOperator
from .holonomy import LoopHolonomyOperator
from .holonomy import WilsonLoopOperator
from .volume import VertexVolumeAction
from .volume import VolumeOperator

__all__ = [
    "AreaOperator",
    "CompilationBudget",
    "EdgeHolonomyOperator",
    "EuclideanVertexConstraint",
    "HolonomyOperator",
    "LoopHolonomyOperator",
    "Thiemann3p1VertexConstraintOperator",
    "VertexVolumeAction",
    "VolumeOperator",
    "WilsonLoopOperator",
    "clear_tensor_cache",
    "configure_tensor_cache",
    "tensor_cache_info",
]
