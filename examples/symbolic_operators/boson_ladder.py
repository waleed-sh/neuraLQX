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


"""Expose the cutoff correction to the boson commutator.

Pair two symbolic operators as adjoints and use them in products.
The oscillator commutator has a boundary contribution because the
truncated Hilbert space cannot accommodate a sixth boson.
"""

import numpy as np

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Associate a single oscillator with one link.
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    # Allow occupations from zero through five.
    space = nqx.hilbert.HomogeneousHilbert(graph, nqx.hilbert.LocalRange(0, 1, 6))
    # Read the occupation of the matrix row.
    n = s.site("i").value
    # An annihilator couples row n to column n + 1.
    lower = (
        s.SymbolicOperatorBuilder(space, "lower")
        .for_each_site("i")
        .where(n < 5)
        .emit(s.shift("i", 1), matrix_element=(n + 1).sqrt())
        .compile(deduplicate_connected_components=False)
    )
    # Reverse the update and evaluate the conjugate coefficient at its own row.
    raise_boson = (
        s.SymbolicOperatorBuilder(space, "raise")
        .for_each_site("i")
        .where(n > 0)
        .emit(s.shift("i", -1), matrix_element=n.sqrt())
        .compile(deduplicate_connected_components=False)
    )
    # Attach the explicit adjoint for subsequent operator algebra.
    annihilator = lower.with_adjoint(raise_boson)
    # Subtract the two orderings of the number-changing operations.
    commutator = annihilator @ annihilator.adjoint - annihilator.adjoint @ annihilator
    # Read the oscillator commutator for each number state.
    for occupation, value in enumerate(np.diag(commutator.to_dense())):
        # Only the last occupation lacks an upward transition.
        print(f"n = {occupation}   <[a, a†]> = {value:+.1f}")


if __name__ == "__main__":
    main()
