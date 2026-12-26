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


"""Evaluate fundamental loops and Euclidean constraints in sampled spin sectors.

The compiler binds the graph traversal and channel choices to a loop kernel.
`wilson` evaluates ordinary loop vertices. `hamiltonian` contracts the
volume insertion at a constraint's base vertex using the covariant columns
in `volume`. The kernel combines these local factors into spin network rows.
"""

from .._cache import cached_map as cached_map
from .._quadrature import srq_action as srq_action
from .._runtime_recoupling import density_action as density_action
from .._runtime_recoupling import fusion_overlap as fusion_overlap
from .._runtime_recoupling import insertion_ranks as insertion_ranks
from .._runtime_recoupling import loop_ranks as loop_ranks
from .._runtime_recoupling import path_basis as path_basis
from .._runtime_recoupling import path_index as path_index
from .._runtime_recoupling import path_shape as path_shape
from .._runtime_recoupling import phase as phase
from .._runtime_recoupling import reduced_product as reduced_product
from .._runtime_recoupling import triangle as triangle
from .._tables import vertex_data as vertex_data
from .batching import _map_distinct as _map_distinct
from .batching import _take_rows as _take_rows
from .compiler import compile_sector_loop as compile_sector_loop
from .factors import _cache_whole_sector as _cache_whole_sector
from .factors import _sector_adjoint_columns as _sector_adjoint_columns
from .factors import _sector_column_indices as _sector_column_indices
from .factors import cached_vertex_factors as cached_vertex_factors
from .hamiltonian import _hamiltonian_labels as _hamiltonian_labels
from .hamiltonian import batch_hamiltonian_branches as batch_hamiltonian_branches
from .hamiltonian import hamiltonian_branch as hamiltonian_branch
from .hamiltonian import hamiltonian_branches as hamiltonian_branches
from .hamiltonian import insertion_action as insertion_action
from .hamiltonian import insertion_left as insertion_left
from .inputs import local_inputs as local_inputs
from .inputs import state_path as state_path
from .inputs import valid_path as valid_path
from .kernel import SectorLoopKernel as SectorLoopKernel
from .volume import _sector_volume_matrices as _sector_volume_matrices
from .volume import _volume_matrix_bank as _volume_matrix_bank
from .volume import adjoint_columns as adjoint_columns
from .volume import batch_adjoint_columns as batch_adjoint_columns
from .volume import cached_adjoint_columns as cached_adjoint_columns
from .volume import invariant_volume_rows as invariant_volume_rows
from .volume import solve_volume as solve_volume
from .volume import volume_column as volume_column
from .wilson import batch_ordinary_branches as batch_ordinary_branches
from .wilson import ordinary_branches as ordinary_branches
