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

"""Shared row and column access to an already available sparse matrix."""

from inspect import signature

import jax.numpy as jnp
import numpy as np

from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field

from .computational import ComputationalOperator
from .residual_proposal import ReciprocalSupport


class SparseMatrixOperator(ComputationalOperator):
    r"""Apply a supplied sparse matrix in the numbering of an indexable Hilbert space.

    Construct the operator with `from_scipy(space, matrix)`. A stored entry
    at row $y$ and column $x$ is $\langle y|A|x\rangle$. Forward row
    lookups use compressed sparse row indices. The adjoint uses compressed
    sparse column indices and conjugates the same coefficient buffer.
    Both orientations therefore agree exactly about which entries are zero.

    The largest row or column sets the corresponding padded connectivity
    width. Memory for the indices grows with the number of basis states and
    stored entries. This representation is useful when the matrix already
    exists. Matrix-free actions can supply their own output cover.

    Examples:
        ```python
        from scipy.sparse import coo_array

        # h is an indexable Hilbert space with three basis states.
        matrix = coo_array(([1j, 2.0], ([0, 2], [1, 0])), shape=(3, 3))
        action = nqx.operator.SparseMatrixOperator.from_scipy(h, matrix)
        residual = nqx.operator.FullResidual(action, nqx.hilbert.BasisEmbedding(h, h))
        ```
    """

    data: object
    """Nonzero coefficients after summing repeated entries in each matrix row."""
    row_ptr: object
    """Offsets into the forward row indices and coefficient buffer."""
    col_indices: object
    """Column number of each entry in the forward row ordering."""
    col_ptr: object
    """Offsets into the column index view used by the adjoint."""
    row_indices: object
    """Original row number of each entry in the column ordering."""
    transpose_entries: object
    """Map from each column-ordered entry to its coefficient in `data`."""
    row_width: int = field(static=True)
    col_width: int = field(static=True)
    transposed: bool = field(static=True, default=False)

    @classmethod
    def from_scipy(cls, space, matrix):
        """Build device arrays from a SciPy sparse matrix or sparse array.

        Args:
            space: Indexable Hilbert space. Its basis numbering must match both
                axes of the supplied matrix.
            matrix: Square SciPy sparse object with shape
                `(space.n_states, space.n_states)`. Duplicate entries are summed
                before exact zeros are removed. Integer coefficients are
                converted to floating point.

        Returns:
            An operator with shared coefficients and forward and adjoint index
            views. Construction leaves the supplied SciPy object unchanged.

        Raises:
            NeuralqxValueError: If the space, matrix shape, sparse format or number of
                stored entries is incompatible with the representation.
        """
        from scipy import sparse

        if not space.is_indexable or not sparse.issparse(matrix):
            raise NeuralqxValueError(
                "Supply a sparse matrix on an indexable Hilbert space."
            )
        if matrix.shape != (space.n_states, space.n_states):
            raise NeuralqxValueError(
                "Sparse matrix dimensions must match the supplied Hilbert space."
            )
        csr = matrix.tocsr(copy=True)
        csr.sum_duplicates()
        csr.eliminate_zeros()
        csr.sort_indices()
        if csr.nnz > np.iinfo(np.int32).max:
            raise NeuralqxValueError(
                "Sparse matrix entry offsets exceed the supported int32 index range."
            )
        if csr.dtype.kind not in "fc":
            csr = csr.astype(np.float64)
        # Permute entry IDs rather than copying the physical values to CSC.
        order = sparse.csr_matrix(
            (np.arange(csr.nnz, dtype=np.int32), csr.indices, csr.indptr),
            shape=csr.shape,
        ).tocsc()
        return cls(
            space,
            jnp.asarray(csr.data),
            jnp.asarray(csr.indptr, jnp.int32),
            jnp.asarray(csr.indices, jnp.int32),
            jnp.asarray(order.indptr, jnp.int32),
            jnp.asarray(order.indices, jnp.int32),
            jnp.asarray(order.data, jnp.int32),
            int(np.max(np.diff(csr.indptr), initial=0)),
            int(np.max(np.diff(order.indptr), initial=0)),
        )

    def residual_output_support(self):
        """Certify reciprocity because forward and adjoint lookups use the same coalesced entries."""
        return ReciprocalSupport()

    @property
    def max_conn_size(self):
        """Maximum padded row width in this orientation, with one padding slot for an empty matrix."""
        return max(1, self.col_width if self.transposed else self.row_width)

    @property
    def dtype(self):
        """Scalar dtype of the stored coefficients in either orientation."""
        return self.data.dtype

    @property
    def is_hermitian(self):
        """Return False because construction makes no symmetry assumption about the input."""
        return False

    @property
    def adjoint(self):
        """Return the conjugate transpose using the same coefficients and the opposite index view."""
        return self.replace(transposed=not self.transposed)

    def _get_conn_padded_kernel(self, x):
        y, a = self._get_conn_padded_batch_kernel(x[None])
        return y[0], a[0]

    def _get_conn_padded_batch_kernel(self, x):
        if not self.data.size:
            return x[:, None], jnp.zeros((len(x), 1), self.dtype)
        r = self.hilbert.states_to_numbers(x)
        ptr = self.col_ptr if self.transposed else self.row_ptr
        slots = ptr[r, None] + jnp.arange(self.max_conn_size, dtype=jnp.int32)
        active = slots < ptr[r + 1, None]
        slots = jnp.minimum(slots, len(self.data) - 1)
        if self.transposed:
            y = self.row_indices[slots]
            a = self.data[self.transpose_entries[slots]].conj()
        else:
            y = self.col_indices[slots]
            a = self.data[slots]
        # CSR/CSC indices already belong to this basis. Keep compiled sparse
        # lookups effect-free and support custom decoders with the original API.
        decode = self.hilbert.numbers_to_states
        options = {"validate": False} if "validate" in signature(decode).parameters else {}
        targets = decode(y, **options).astype(x.dtype)
        return jnp.where(active[..., None], targets, x[:, None]), jnp.where(
            active, a, 0
        )


__all__ = ["SparseMatrixOperator"]
