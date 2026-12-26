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


"""Resolve symbolic site addresses using the operator's Hilbert space layout."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from operator import index
from typing import Any

import numpy as np

from neuralqx.hilbert.layout import GraphHilbertLayout
from neuralqx.hilbert.layout import SiteDof
from neuralqx.hilbert.su2.layout import SpinNetworkCoord
from neuralqx.hilbert.su2.layout import SpinNetworkLayout
from neuralqx.hilbert.su2.layout import SU2SiteInfo
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.typing import Edge
from neuralqx.utils.typing import EdgeLike
from neuralqx.utils.typing import Vertex
from neuralqx.utils.typing import VertexLike

NativeSite = Edge | Vertex | SiteDof | SpinNetworkCoord | SU2SiteInfo
StaticSite = int | NativeSite | EdgeLike | VertexLike


def _integer(value: Any, name: str, *, allow_negative: bool = False) -> int:
    if not isinstance(value, (bool, np.bool_)):
        try:
            result = index(value)
        except TypeError:
            pass
        else:
            if result < 0 and not allow_negative:
                raise NeuralqxValueError(
                    f"{name} requires a non-negative integer, got {value!r}."
                )
            return result
    raise NeuralqxTypeError(f"{name} requires an integer, got {value!r}.")


@dataclass(frozen=True)
class SiteAddress:
    """A fixed graph coordinate whose flat index depends on the builder's layout."""

    entity: NativeSite
    component: int

    def resolve(self, hilbert: Any) -> int:
        layout = getattr(hilbert, "layout", None)
        ref = self.entity
        if isinstance(layout, GraphHilbertLayout):
            if isinstance(ref, Edge):
                return layout.edge_site(ref, self.component)
            if isinstance(ref, Vertex):
                return layout.vertex_site(ref, self.component)
            if isinstance(ref, SiteDof):
                locate = layout.edge_site if ref.kind == "edge" else layout.vertex_site
                return locate(ref.entity_index, ref.component)
        elif isinstance(layout, SpinNetworkLayout):
            if isinstance(ref, Edge):
                if self.component:
                    raise NeuralqxValueError("An SU(2) edge spin has only component 0.")
                return hilbert.edge_to_site(ref)
            if isinstance(ref, Vertex):
                return layout.channel_site(ref, self.component)
            if isinstance(ref, (SpinNetworkCoord, SU2SiteInfo)):
                if ref.kind == "edge" and ref.edge_index is not None:
                    return layout.edge_site(ref.edge_index)
                vertex = (
                    ref.vertex_id if ref.vertex_id is not None else ref.vertex_index
                )
                if (
                    ref.kind == "channel"
                    and vertex is not None
                    and ref.channel_index is not None
                ):
                    return layout.channel_site(vertex, ref.channel_index)
        raise NeuralqxValueError(
            f"Cannot address {ref!r} in the {type(hilbert).__name__} Hilbert space layout."
        )


def graph_entity(value: Any) -> Any:
    """Canonicalize the coordinate and keyed-edge spellings used by Graph."""
    if isinstance(value, (tuple, list)):
        if len(value) == 3 and isinstance(value[0], Real):
            return Vertex.from_like(value)
        if len(value) in (2, 3) and all(
            isinstance(v, Vertex)
            or (isinstance(v, (tuple, list)) and len(v) == 3 and isinstance(v[0], Real))
            for v in value[:2]
        ):
            return Edge.from_like(value)
    return value


def static_address(
    site: StaticSite, component: int = 0, *, allow_negative: bool = False
) -> int | SiteAddress:
    """Keep graph coordinates until a builder supplies the Hilbert space."""
    component = _integer(component, "component")
    site = graph_entity(site)
    if component and not isinstance(site, (Edge, Vertex)):
        raise NeuralqxValueError("Select a component on a graph Edge or Vertex.")
    if isinstance(site, NativeSite):
        return SiteAddress(site, component)
    return _integer(site, "flat site index", allow_negative=allow_negative)
