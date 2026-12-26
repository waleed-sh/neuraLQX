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


"""Public DSL extension types and compatibility metadata at the compiler boundary."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuralqx.operator import symbolic as s
from neuralqx.operator.symbolic._hilbert import resolve_wrap_metadata
from neuralqx.operator.symbolic._hilbert import shift_mod_metadata
from neuralqx.operator.symbolic._hilbert import uniform_local_values
from neuralqx.operator.symbolic.core.sum import _resolve_dtype
from neuralqx.operator.symbolic.core.sum import _term_display_name
from neuralqx.operator.symbolic.core.sum import _term_dtype_name
from neuralqx.operator.symbolic.dsl.emissions.types import EmissionClauseSpec
from neuralqx.operator.symbolic.dsl.emissions.types import coerce_emission_clause_spec

from ..reference import fock_space


class UserSymbolic(s.AbstractSymbolicOperator):
    def to_ir(self):
        return (
            s.SymbolicOperatorBuilder(self.hilbert, self.name)
            .globally()
            .emit(matrix_element=1)
            .build()
            .to_ir()
        )

    def estimate_max_conn_size(self):
        return 3


def test_new_symbolic_subclasses_supply_capacity_and_validate_the_hilbert_space():
    h = fock_space(1)
    action = UserSymbolic(h, name="external identity")
    assert action.max_conn_size == 3
    with pytest.raises(TypeError, match="Hilbert"):
        UserSymbolic(object(), name="bad space")
    with pytest.raises(ValueError, match="name"):
        UserSymbolic(h, name="   ")


@pytest.mark.parametrize(
    "metadata,dtype,name",
    [
        ({"dtype": np.float32, "operator_name": "my density"}, "float32", "my density"),
        (
            {"_dtype_val": "complex64", "_name_val": "legacy spin"},
            "complex64",
            "legacy spin",
        ),
        ({"dtype_str": "complex128", "name": "modern"}, "complex128", "modern"),
        ({"dtype": np.int32}, "int32", "SimpleNamespace"),
    ],
)
def test_external_terms_keep_names_and_promote_coefficient_precision(
    metadata, dtype, name
):
    term = SimpleNamespace(**metadata)
    assert _term_display_name(term) == name
    assert _term_dtype_name(term) == dtype
    assert (
        _resolve_dtype((term, SimpleNamespace(dtype=np.complex64)), None)
        == np.result_type(dtype, np.complex64).name
    )


def test_empty_dtype_resolution_and_missing_metadata_have_explicit_outcomes():
    assert _resolve_dtype((), None) == "complex64"
    with pytest.raises(AttributeError, match="dtype"):
        _term_dtype_name(SimpleNamespace())


def test_extension_specs_reject_invalid_emissions_domains_and_site_references():
    clause = EmissionClauseSpec(
        mode="emit_if", predicate=s.site("i") > 0, matrix_element=2
    )
    assert coerce_emission_clause_spec(clause) is clause
    with pytest.raises(ValueError):
        EmissionClauseSpec(mode="unknown")
    with pytest.raises(TypeError):
        coerce_emission_clause_spec({"amplitude": 2})
    with pytest.raises(ValueError, match="version"):
        resolve_wrap_metadata({"shift_mod_spec": {"version": "future"}})
    with pytest.raises(ValueError, match="nonempty"):
        shift_mod_metadata(SimpleNamespace(local_spaces=()))
    assert uniform_local_values(SimpleNamespace(local_states=(-1, 1))) == (-1, 1)
    assert (
        s.shift(s.site("i"), 1).to_program()
        == s.shift(s.site("i").index, 1).to_program()
    )
    with pytest.raises(TypeError):
        s.shift(object(), 1)
    with pytest.raises(ValueError):
        s.permute(0)
