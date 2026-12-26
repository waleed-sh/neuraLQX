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


"""Build a symmetric hopping term from source and target fluxes.

Dress a bounded shift by the same positive factor on either side.
The hopping amplitude on each bond then depends on both endpoints,
including bonds incident on zero flux.
"""

import numpy as np

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Isolate one link so its charge labels form a one-dimensional ladder.
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    # Retain seven flux levels.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=3)
    # Read the initial charge and the charge after all updates.
    q, target = s.site("e").value, s.emitted("e").value
    # Multiply both endpoint factors, using f(q) = sqrt(1 + q²).
    weight = -((1 + q.pow(2)) * (1 + target.pow(2))).sqrt()
    # Include each bond in both directions and stop at the two cutoffs.
    hopping = (
        s.SymbolicOperatorBuilder(space, "dressed_hopping", hermitian=True)
        .for_each_site("e")
        .emit_if(q < 3, s.shift("e", 1), matrix_element=weight)
        .emit_if(q > -3, s.shift("e", -1), matrix_element=weight)
        .compile(deduplicate_connected_components=False)
    )

    # Read the upper diagonal in the ordered charge basis.
    couplings = np.diag(np.asarray(hopping.to_dense()), k=1)
    # Relate each amplitude to the pair of fluxes it connects.
    for q_left, amplitude in zip(range(-3, 3), couplings, strict=True):
        # Reflection about zero gives paired bond strengths.
        print(f"{q_left:+d} to {q_left + 1:+d}   matrix element = {amplitude:.5f}")


if __name__ == "__main__":
    main()
