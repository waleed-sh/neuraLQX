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


"""Serial extension kernels preserve row orientation, padding and adjoint contracts."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator import ComputationalOperator
from neuralqx.operator.residual_proposal import SiteSupport
from neuralqx.operator.symbolic.core.compiled import CompiledOperator
from neuralqx.operator.symbolic.core.compiled import create_compiled_operator

from ..reference import fock_space


class UserCompiled(CompiledOperator):
    """User target inheriting the standard native lowering contract."""

    def __init__(self, hilbert, **kwargs):
        super().__init__(hilbert, **kwargs)


class UserComputational(ComputationalOperator):
    """User target implementing the row kernel through lowering."""


class UserTarget:
    def __init__(self, hilbert):
        self.hilbert = hilbert


def lower_row(state):
    # The upper row index is never a legal target at the occupation cutoff.
    n = state[0]
    return (state + 1)[None], jnp.where(n < 2, (1 + 2j) * jnp.sqrt(n + 1), 0j)[None]


def compiled_kwargs():
    return dict(
        name="complex ladder",
        fn=lower_row,
        is_hermitian=False,
        dtype=np.complex64,
        max_conn_size=1,
    )


@pytest.mark.parametrize(
    "target", [CompiledOperator, ComputationalOperator, UserCompiled, UserComputational]
)
@pytest.mark.parametrize("support", [None, (), ((),), ((0,),)])
def test_extension_ladder_matrix_safe_padding_and_structural_support(target, support):
    h = fock_space(2)
    options = compiled_kwargs()
    if support == ((),):
        options["fn"] = lambda x: (x[None], (1 + 2j) * x)
    if support == ():
        options["fn"] = lambda x: (x[None], jnp.zeros(1, dtype=jnp.complex64))
    op = create_compiled_operator(h, operator_type=target, support=support, **options)
    assert isinstance(op, target)
    matrix = np.diag((1 + 2j) * np.sqrt([1, 2]), 1)
    if support == ((),):
        matrix = np.diag((1 + 2j) * np.arange(3))
    if support == ():
        matrix = np.zeros((3, 3))
    np.testing.assert_allclose(op.to_dense(), matrix, rtol=3e-7)
    np.testing.assert_allclose(op.adjoint.to_dense(), matrix.conj().T, rtol=3e-7)
    x, w = jax.jit(op.get_conn_padded)(h.all_states())
    diagonal = support in ((), ((),))
    np.testing.assert_array_equal(x[:, 0, 0], [0, 1, 2] if diagonal else [1, 2, 2])
    np.testing.assert_array_equal(w[0 if diagonal else -1], 0)
    if support is None:
        assert op.residual_output_support() is None
    else:
        cover = op.residual_output_support()
        assert isinstance(cover, SiteSupport)
        labels, valid = cover.rows(jnp.array([[1]]))
        expected = {1} if diagonal else {0, 1, 2}
        assert set(np.asarray(labels)[np.asarray(valid)].ravel()) == expected


def test_explicit_adjoint_factory_receives_the_executing_operator():
    h = fock_space(2)

    def reverse(op):
        def row(x):
            n = x[0]
            return (x - 1)[None], jnp.where(n > 0, (1 - 2j) * jnp.sqrt(n), 0j)[None]

        return CompiledOperator(op.hilbert, **{**compiled_kwargs(), "fn": row})

    op = CompiledOperator(h, adjoint_factory=reverse, **compiled_kwargs())
    np.testing.assert_allclose(
        op.adjoint.to_dense(), np.diag((1 - 2j) * np.sqrt([1, 2]), -1), rtol=3e-7
    )


def test_foreign_target_exposes_requested_row_method_across_a_pytree_round_trip():
    h = fock_space(2)

    def build():
        return create_compiled_operator(
            h, operator_type=UserTarget, connection_method="row", **compiled_kwargs()
        )

    op = build()
    assert type(op) is type(build())
    leaves, definition = jax.tree.flatten(op)
    rebuilt = jax.tree.unflatten(definition, leaves)
    state = jnp.array([1])
    x, w = jax.jit(lambda action, src: action.row(src))(rebuilt, state)
    np.testing.assert_array_equal(x, [[2]])
    np.testing.assert_allclose(w, [(1 + 2j) * np.sqrt(2)], rtol=3e-7)


@pytest.mark.parametrize(
    "kwargs,error,match",
    [
        ({"connection_method": "not.a.method"}, ValueError, "identifier"),
        ({"connection_method": "row"}, ValueError, "Native targets"),
        (
            {"operator_type": UserComputational, "connection_method": "row"},
            ValueError,
            "Native targets",
        ),
        ({"fn": None}, TypeError, "connectivity"),
        ({"max_conn_size": 0}, ValueError, "positive"),
    ],
)
def test_lowering_rejects_contracts_that_cannot_expose_valid_rows(kwargs, error, match):
    with pytest.raises(error, match=match):
        create_compiled_operator(fock_space(1), **{**compiled_kwargs(), **kwargs})
