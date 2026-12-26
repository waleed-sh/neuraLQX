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


"""A change of basis distinguishes restricted action, total residual and leakage."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse

from neuralqx.hilbert import BasisEmbedding
from neuralqx.operator import DefensiveProposal
from neuralqx.operator import EmbeddedOperator
from neuralqx.operator import FullResidual
from neuralqx.operator import PenaltyCost
from neuralqx.operator import SiteSupport
from neuralqx.operator import SparseMatrixOperator
from neuralqx.operator import Squared
from neuralqx.operator import SumOfSquares
from neuralqx.operator import embed_operator
from neuralqx.operator import outgoing_residual
from neuralqx.operator.embedding import contains_residual
from neuralqx.operator.residual_proposal import DiagonalSupport
from neuralqx.operator.residual_proposal import ReciprocalSupport

from ..reference import A
from ..reference import C
from ..reference import MatrixRows
from ..reference import levels


def encode(x):
    return jnp.asarray([2, 0], x.dtype)[x]


def decode(x):
    return jnp.asarray([1, 0, 0], x.dtype)[jnp.clip(x, 0, 2)]


def problem():
    small, large = levels(2), levels()
    e = BasisEmbedding(small, large, encode=encode, decode=decode)
    return small, large, e


@pytest.mark.parametrize("hermitian", [False, True])
def test_compressed_rows_and_adjoint_equal_the_rectangular_basis_pullback(hermitian):
    _, h, e = problem()
    mat = C if hermitian else A
    op = MatrixRows(h, jnp.asarray(mat), hermitian)
    project = np.eye(3)[:, [2, 0]]
    embedded = embed_operator(op, e)
    np.testing.assert_array_equal(embedded.to_dense(), project.T @ mat @ project)
    np.testing.assert_array_equal(
        embedded.adjoint.to_dense(), project.T @ mat.conj().T @ project
    )
    assert embedded.hilbert == e.source and embedded.dtype == op.dtype
    assert embedded.is_hermitian == hermitian and not embedded.is_diagonal
    assert embedded.residual_output_support() is None
    assert embedded.get_conn_compact(jnp.asarray([[0]])) is None
    sparse_op = SparseMatrixOperator.from_scipy(h, sparse.csr_matrix(mat))
    assert isinstance(
        embed_operator(sparse_op, e).residual_output_support(), ReciprocalSupport
    )


class DiagonalRows(MatrixRows):
    is_diagonal = property(lambda self: True)


def test_embedding_preserves_factorization_and_distinguishes_outgoing_action():
    _, h, e = problem()
    a = MatrixRows(h, jnp.asarray(A))
    d = DiagonalRows(h, jnp.diag(jnp.array([2, 1, -1.0])), True)
    loss = embed_operator(a.squared(), e)
    assert (
        isinstance(loss, FullResidual) and loss.part == "all" and loss.adjoint is loss
    )
    for original in [SumOfSquares((a, d)), (a.squared(), d.squared())]:
        full = embed_operator(original, e, n_probes=2)
        out = outgoing_residual(original, e, n_probes=2)
        assert isinstance(full[0], FullResidual)
        assert isinstance(full[1], Squared) and isinstance(
            full[1].operator, EmbeddedOperator
        )
        assert all(
            isinstance(item, FullResidual) and item.part == "outgoing" for item in out
        )
        assert contains_residual(full) and contains_residual(PenaltyCost(full[0]))
    assert not contains_residual(d.squared())
    assert isinstance(embed_operator(d.squared(), e), Squared)
    np.testing.assert_array_equal(embed_operator(d, e).to_dense(), np.diag([-1, 2]))
    with pytest.raises(TypeError):
        outgoing_residual(a, e)
    with pytest.raises(TypeError):
        embed_operator(a, e, n_probes=2)
    with pytest.raises(TypeError):
        embed_operator(a, e, part="retained")


@pytest.mark.parametrize(
    "kwargs,exc",
    [
        ({"part": "typo"}, ValueError),
        ({"n_probes": 0}, ValueError),
        ({"n_probes": True}, ValueError),
        ({"connection_chunk_size": 0}, ValueError),
        ({"connection_chunk_size": 1.5}, ValueError),
        ({"output_proposal": object()}, TypeError),
        ({"output_proposal": DefensiveProposal(1.0), "n_probes": None}, ValueError),
    ],
)
def test_residual_rejects_invalid_estimators_before_sampling(kwargs, exc):
    _, h, e = problem()
    with pytest.raises(exc):
        FullResidual(MatrixRows(h, jnp.asarray(A)), e, **kwargs)


def test_support_validation_and_replacement_use_the_current_hilbert_space():
    small, large, e = problem()
    a = MatrixRows(large, jnp.asarray(A))
    with pytest.raises(TypeError):
        FullResidual(5, e)
    with pytest.raises((TypeError, AttributeError)):
        FullResidual(a, object())
    with pytest.raises(ValueError):
        FullResidual(MatrixRows(small, jnp.eye(2)), e)
    with pytest.raises(ValueError):
        FullResidual(a, e, output_proposal=SiteSupport(small, ((0,),)))
    for fraction in [0, -1, 1.1, np.nan]:
        with pytest.raises(ValueError):
            DefensiveProposal(fraction)
    for groups in [(), ((-1,),), ((1,),)]:
        with pytest.raises(ValueError):
            SiteSupport(large, groups)
    ident = BasisEmbedding(large, large)
    outgoing = FullResidual(a, ident, part="outgoing")
    assert isinstance(outgoing.resolved_output_proposal, DiagonalSupport)
    with pytest.raises(TypeError):
        outgoing.replace(unknown=0)
