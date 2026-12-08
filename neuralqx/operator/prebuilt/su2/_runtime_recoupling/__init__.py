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


"""Reduced tensor contractions evaluated only in the sampled spin sector.

All angular momenta are doubled integers. The Wigner 9j recoupling identity
is evaluated through 6j symbols with a small entry (at most spin 3/2), so
Racah sums have a bounded number of terms, independent of the spin cutoff."""

from .._recoupling import cg as cg
from .._recoupling import paths as paths
from .basis import path_basis as path_basis
from .basis import path_index as path_index
from .basis import path_shape as path_shape
from .contractions import _contract_program as _contract_program
from .contractions import _transfer_dynamic as _transfer_dynamic
from .contractions import _transfer_scalar as _transfer_scalar
from .contractions import _transfer_second as _transfer_second
from .contractions import _transfer_static as _transfer_static
from .contractions import reduced_product as reduced_product
from .tensors import _rank_paths as _rank_paths
from .tensors import density_action as density_action
from .tensors import dot_element as dot_element
from .tensors import fusion_overlap as fusion_overlap
from .tensors import insertion_ranks as insertion_ranks
from .tensors import loop_ranks as loop_ranks
from .wigner import _six_j_half as _six_j_half
from .wigner import phase as phase
from .wigner import six_j as six_j
from .wigner import triangle as triangle
