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


"""Graph paths, vertex intertwiners and the table backend for fundamental loops.

`cycles` resolves Wilson paths and finds the regulator loops at a vertex.
`vertices` constructs their local intertwiner tables. The table kernel
assembles products of those entries, and `table_packing` reconstructs
target configurations after selecting nonzero matrix elements.
"""

from .._recoupling import density as density
from .._recoupling import fusion as fusion
from .._recoupling import overlap as overlap
from .._recoupling import paths as paths
from .._tables import sector_layout as sector_layout
from .._tables import sector_number as sector_number
from .._volume_compile import DEFAULT_VOLUME_EVALUATION as DEFAULT_VOLUME_EVALUATION
from .vertices import _epsilon as _epsilon
from .vertices import adjoint_table as adjoint_table
from .vertices import loop_vertex as loop_vertex
from .vertices import loop_volume_vertex as loop_volume_vertex
from .vertices import right_insertion as right_insertion
from .vertices import vertex_table as vertex_table
