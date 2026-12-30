<!--
Copyright (c) 2026 The neuraLQX Authors - All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

   http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Exact diagonalisation

For a small Hilbert space, an exact spectrum gives a reference energy and a way to resolve degenerate levels. The calculation uses the physical basis of a finite [discrete operator](../../api/public/neuralqx/operator/index.md#neuralqx.operator.DiscreteOperator) directly. It needs no variational state or samples.

Consider a single edge of a [graph](../../api/public/neuralqx/graph/index.md#neuralqx.graph.Graph) with the seven charges of a [U(1) Hilbert space](../../api/public/neuralqx/hilbert/index.md#neuralqx.hilbert.U1Hilbert) at cutoff three. The [number operator](../../api/public/neuralqx/operator/prebuilt/wcl/index.md#neuralqx.operator.prebuilt.wcl.NumberOperator) measures its charge $q$. The Hamiltonian $H=Q^2$ assigns the same energy to $q$ and $-q$.

```python
import neuralqx as nqx
from neuralqx.operator.prebuilt.wcl import NumberOperator

graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
space = nqx.hilbert.U1Hilbert(graph, cutoff=3)
charge = NumberOperator(space, edge=0)
H = charge @ charge
```

Use [operator products](algebra.md#product-order) to construct the linear action you want to diagonalise. For example, `A.adjoint @ A` represents $A^\dagger A$. A [factorised objective](squared-estimators.md) has a separate role in expectation calculations.

## Full spectrum on a JAX device

[`nqx.exact.full_ed`](../../api/public/neuralqx/exact/index.md#neuralqx.exact.full_ed) returns all energies in ascending order. Request eigenvectors to determine the charge content of each level.

```python
energies, vectors = nqx.exact.full_ed(H, compute_eigenvectors=True)
print(energies.tolist())
ground_state = vectors[:, 0]
```

```text
[0.0, 1.0, 1.0, 4.0, 4.0, 9.0, 9.0]
```

The unique zero-energy state has charge zero. Each excited energy appears twice. The solver builds a dense matrix on one device and returns JAX arrays there. For dimension $D$, storage grows as $D^2$ and the work of the eigensolver grows as $D^3$.

## Basis order and degeneracy

The row index of an eigenvector follows the enumeration returned by `space.all_states()`. Column `i` belongs to the energy at position `i`. Each column can change by an overall phase. At energy one, any orthonormal pair spanning the two charges $q=\pm1$ is a valid choice. Compare the projector $V V^\dagger$ formed from both columns if you want to compare two calculations.

## Lowest energies on the CPU

[`nqx.exact.lanczos_ed`](../../api/public/neuralqx/exact/index.md#neuralqx.exact.lanczos_ed) selects the lowest `k` energies, counting multiplicity. Request three states to include the ground state and both members of the first excited level.

```python
low, modes = nqx.exact.lanczos_ed(H, k=3, compute_eigenvectors=True)
print(low.tolist())
```

```text
[0.0, 1.0, 1.0]
```

The solver builds a sparse matrix from batches of JAX rows, transferring each batch to the host once. It sorts a diagonal action like $Q^2$ directly. To mix neighbouring charges, add a [cyclic shift](../../api/public/neuralqx/operator/prebuilt/wcl/index.md#neuralqx.operator.prebuilt.wcl.U1HolonomyOperator) and its adjoint.

```python
from neuralqx.operator.prebuilt.wcl import U1HolonomyOperator

shift = U1HolonomyOperator(space, edge=0)
coupled = H - 0.1 * (shift + shift.adjoint)
levels = nqx.exact.lanczos_ed(coupled, k=3)
gap = levels[1] - levels[0]
```

For this coupled model, each new search projects out the previously found states. The iterative solver works with the stored sparse matrix entirely on the CPU and returns NumPy arrays. Use small `k` for large spaces. Asking for the entire spectrum of a nondiagonal matrix invokes a dense solve.

## Choosing a calculation size

Check the physical dimension and the number of connections per row before increasing `max_states` or `max_bytes`. The latter bounds an estimate, so leave room for the operator and solver workspaces. A smaller `chunk_size` reduces temporary row storage. It does not change the dimension of the matrix. Enable double precision before building the operator when resolving small gaps.

Call the solver outside JAX transformations. Each process that calls it performs its own solve. In a distributed simulation, run this reference calculation separately on one process with local inputs. The operator must be Hermitian and preserve the chosen Hilbert space. Repeated paths to the same target are added, and zero-weight padding is ignored.
