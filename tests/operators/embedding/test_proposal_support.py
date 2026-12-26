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


"""Column support must cover every nonzero matrix element, including diagonal terms."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert import BasisEmbedding
from neuralqx.operator import EmbeddedOperator
from neuralqx.operator import FullResidual
from neuralqx.operator import ProductOperator
from neuralqx.operator import SiteSupport
from neuralqx.operator import SumOperator
from neuralqx.operator.residual_proposal import OutputSupport

from ..reference import A
from ..reference import C
from ..reference import MatrixRows
from ..reference import levels


class LocalRows(MatrixRows):
    def residual_output_support(self):
        return SiteSupport(self.hilbert, ((0,),))


class HugeSupport(OutputSupport):
    capacity = property(lambda self: 2**31)


class HugeRows(MatrixRows):
    def residual_output_support(self):
        return HugeSupport()


class NoOutputs(OutputSupport):
    capacity = property(lambda self: 0)

    def rows(self, states):
        return states[:, None][:, :0], jnp.zeros((len(states), 0), bool)


class OptionalCompact(MatrixRows):
    def get_conn_compact(self, states):
        # A compact kernel is allowed to request the padded path for small batches.
        return None


@pytest.mark.parametrize("wrapper", [SumOperator, ProductOperator])
def test_wrapped_column_support_covers_the_exact_dense_matrix(wrapper):
    h = levels()
    a = LocalRows(h, jnp.asarray(A))
    b = LocalRows(h, jnp.asarray(C))
    op = wrapper((a, b))
    matrix = A + C if wrapper is SumOperator else A @ C
    np.testing.assert_array_equal(op.to_dense(), matrix)
    cover = op.residual_output_support()
    assert isinstance(cover, SiteSupport)
    states = h.all_states()
    labels, valid = cover.rows(states)
    for i, (row, mask) in enumerate(
        zip(np.asarray(labels), np.asarray(valid), strict=True)
    ):
        assert set(np.flatnonzero(matrix[:, i])) <= set(row[mask, 0])
    unknown = MatrixRows(h, jnp.asarray(C))
    assert wrapper((a, unknown)).residual_output_support() is None


@pytest.mark.parametrize("probes", [None, 1, 7])
def test_empty_support_encodes_zero_measure_and_valid_filler_states(probes):
    h = levels()
    states = h.all_states()
    x, ln_weight = NoOutputs().draw(
        states, jax.random.split(jax.random.PRNGKey(98), len(states)), probes
    )
    assert np.asarray(h.is_valid(x)).all()
    assert np.isneginf(ln_weight).all()
    np.testing.assert_array_equal(x, np.broadcast_to(states[:, None], x.shape))


def test_large_stencil_selects_a_finite_local_draw_and_checks_exhaustive_rank_bounds():
    h = levels()
    e = BasisEmbedding(h, h)
    op = HugeRows(h, jnp.asarray(A))
    with pytest.raises(ValueError, match="int32"):
        FullResidual(op, e, n_probes=None)
    loss = FullResidual(op, e, n_probes=2)
    assert isinstance(loss.resolved_output_proposal, SiteSupport)
    states = h.all_states()
    x, w = loss.resolved_output_proposal.draw(
        states, jax.random.split(jax.random.PRNGKey(670), len(states)), 2
    )
    assert np.asarray(h.is_valid(x)).all()
    np.testing.assert_allclose(np.exp(w), 1.5, rtol=3e-7)


def test_pullback_propagates_a_compact_kernel_fallback_and_rejects_non_embeddings():
    h = levels()
    a = OptionalCompact(h, jnp.asarray(A))
    e = BasisEmbedding(h, h)
    op = EmbeddedOperator(a, e)
    assert op.get_conn_compact(h.all_states()) is None
    np.testing.assert_array_equal(op.to_dense(), A)
    with pytest.raises(TypeError, match="BasisEmbedding"):
        EmbeddedOperator(a, SimpleNamespace(source=h, target=h))
