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


"""Actionable checkpoint mismatch errors without changing restoration rules."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
import neuralqx as nqx
from neuralqx.utils.io.serialization._diagnostics import mismatch_message
from neuralqx.utils.io.serialization.errors import CheckpointError
from neuralqx.utils.io.serialization.errors import ReconstructionError
from neuralqx.utils.io.serialization.registry import decode_config
from neuralqx.utils.io.serialization.registry import encode_config
from neuralqx.utils.io.serialization.trees import describe_tree
from neuralqx.utils.io.serialization.trees import restore_targets
from neuralqx.utils.io.serialization.variational import _check_component


def make_state(
    *, width=(4,), activation="tanh", n_chains=2, importance=False, cutoff=1, blur=None
):
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    hilbert = nqx.hilbert.HomogeneousDiscreteHilbert(
        graph, nqx.hilbert.LocalRange(0, 1, cutoff + 1)
    )
    sampler = nqx.sampler.MetropolisLocal(
        hilbert,
        n_chains=n_chains,
        importance_sampling=importance,
        operator_blur=(
            None
            if blur is None
            else nqx.sampler.OperatorBlur(
                nqx.operator.prebuilt.wcl.IdentityOperator(hilbert), probability=blur
            )
        ),
    )
    model = nqx.nn.MLP(
        hilbert.size, hidden_features=width, activation=activation, rngs=12
    )
    return nqx.vqs.VariationalState(sampler, model, n_samples=8, seed=31)


@pytest.fixture
def checkpoint(tmp_path):
    state = make_state()
    path = tmp_path / "state.nqx"
    state.save(path)
    return state, path


@pytest.mark.parametrize("entrypoint", ["load", "from_file"])
def test_network_error_names_multiple_settings_and_values(checkpoint, entrypoint):
    _, path = checkpoint
    target = make_state(width=(8, 6), activation="sigmoid")
    before = target.__dict__.copy()
    with pytest.raises(CheckpointError) as caught:
        if entrypoint == "load":
            target.load(path)
        else:
            nqx.vqs.VariationalState.from_file(
                path,
                model=nqx.nn.MLP(
                    target.hilbert.size,
                    hidden_features=(8, 6),
                    activation="sigmoid",
                    rngs=0,
                ),
            )
    message = str(caught.value)
    assert "model.hidden_features: saved=(4,), target=(8, 6)" in message
    assert "model.activation: saved='tanh', target='sigmoid'" in message
    assert "sampler_mode='restart'" not in message
    assert target.__dict__.keys() == before.keys()
    assert all(target.__dict__[key] is value for key, value in before.items())


@pytest.mark.parametrize("entrypoint", ["load", "from_file"])
def test_chain_mismatch_explains_restart_and_restart_still_works(
    checkpoint, entrypoint
):
    original, path = checkpoint
    target = make_state(n_chains=4)
    with pytest.raises(CheckpointError) as caught:
        if entrypoint == "load":
            target.load(path)
        else:
            nqx.vqs.VariationalState.from_file(path, sampler=target.sampler)
    message = str(caught.value)
    assert "sampler.n_chains: saved=2, target=4" in message
    assert "sampler_mode='restart'" in message
    assert "sampler_seed" in message
    assert "new chains" in message
    if entrypoint == "load":
        restored = target.load(path, sampler_mode="restart", sampler_seed=93)
    else:
        restored = nqx.vqs.VariationalState.from_file(
            path, sampler=target.sampler, sampler_mode="restart", sampler_seed=93
        )
    assert restored.sampler.n_chains == 4
    for a, b in zip(
        jax.tree.leaves(original.variables),
        jax.tree.leaves(restored.variables),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)


def test_importance_enablement_is_identified(checkpoint):
    _, path = checkpoint
    target = make_state(
        importance=nqx.sampler.ImportanceSampling(exponent=1.0, adaptive=False)
    )
    with pytest.raises(CheckpointError) as caught:
        target.load(path)
    message = str(caught.value)
    assert "sampler.importance_sampling: saved=None" in message
    assert "ImportanceSampling" in message
    assert "'exponent': 1.0" in message
    assert "sampler_mode='restart'" in message


def test_importance_fields_are_reported_without_recipe_wrappers(tmp_path):
    saved = make_state(
        importance=nqx.sampler.ImportanceSampling(exponent=1.5, adaptive=True)
    )
    path = tmp_path / "importance.nqx"
    saved.save(path)
    target = make_state(
        importance=nqx.sampler.ImportanceSampling(exponent=1.0, adaptive=False)
    )
    with pytest.raises(CheckpointError) as caught:
        target.load(path)
    message = str(caught.value)
    assert "sampler.importance_sampling.exponent: saved=1.5, target=1.0" in message
    assert "sampler.importance_sampling.adaptive: saved=True, target=False" in message


def test_blur_enablement_is_distinguished_from_exponent_sampling(checkpoint):
    _, path = checkpoint
    target = make_state(blur=0.5)
    with pytest.raises(CheckpointError) as caught:
        target.load(path)
    message = str(caught.value)
    assert "sampler.operator_blur: saved=None" in message
    assert "sampler_mode='restart'" in message


def test_blur_probability_is_named(tmp_path):
    saved = make_state(blur=0.5)
    path = tmp_path / "blur.nqx"
    saved.save(path)
    target = make_state(blur=0.25)
    with pytest.raises(CheckpointError) as caught:
        target.load(path)
    assert "sampler.operator_blur.probability: saved=0.5, target=0.25" in str(
        caught.value
    )


def test_su2_cutoff_is_named_even_when_configuration_sizes_match():
    graph = nqx.graph.K5Graph()
    a = nqx.hilbert.SU2Hilbert(graph, two_j_max=1)
    b = nqx.hilbert.SU2Hilbert(graph, two_j_max=2)
    from neuralqx.utils.io.serialization.registry import component_description

    with pytest.raises(CheckpointError) as caught:
        _check_component(component_description(a), b, "Hilbert space")
    assert "Hilbert space.two_j_max: saved=1, target=2" in str(caught.value)


def test_graph_coordinates_have_readable_paths():
    a = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    b = nqx.graph.Graph([((0, 0, 0), (2, 0, 0))], is_planar=True)
    message = mismatch_message(
        "Graph differs.", encode_config(a), encode_config(b), path="graph"
    )
    assert "graph.edges[0].end.x:" in message
    assert "saved=1.0, target=2.0" in message
    assert "items[" not in message


def test_array_shape_and_dtype_errors_include_both_values():
    saved = {"kernel": np.zeros((2, 3), dtype=np.float64)}
    target = {"kernel": np.zeros((2, 4), dtype=np.float32)}
    with pytest.raises(CheckpointError) as caught:
        restore_targets(target, describe_tree(saved))
    message = str(caught.value)
    assert "state['kernel'].shape: saved=[2, 3], target=[2, 4]" in message
    assert "state['kernel'].dtype: saved='float64', target='float32'" in message


def test_missing_leaves_and_container_types_remain_rejected():
    with pytest.raises(CheckpointError) as caught:
        restore_targets({"new": jnp.ones(2)}, describe_tree({"old": jnp.ones(2)}))
    assert "state['old']" in str(caught.value)
    assert "state['new']" in str(caught.value)
    assert "saved=<missing>" in str(caught.value)
    assert "target=<missing>" in str(caught.value)
    with pytest.raises(CheckpointError) as caught:
        restore_targets([jnp.ones(2)], describe_tree((jnp.ones(2),)))
    assert "builtins.tuple" in str(caught.value)
    assert "builtins.list" in str(caught.value)


def test_large_reports_are_bounded_and_mark_truncation():
    saved = {f"field{i}": i for i in range(20)}
    target = {f"field{i}": i + 1 for i in range(20)}
    message = mismatch_message(
        "Different.", encode_config(saved), encode_config(target), path="model"
    )
    assert "model.field0: saved=0, target=1" in message
    assert "Additional differences omitted." in message
    assert "model.field8:" not in message
    message = mismatch_message(
        "Different.", "a" * 10000, "b" * 10000, path="definition"
    )
    assert len(message) < 500


def test_mapping_order_difference_is_not_silently_accepted():
    saved = encode_config({"a": 1, "b": 2})
    target = encode_config({"b": 2, "a": 1})
    message = mismatch_message("Different.", saved, target, path="config")
    assert "config.key_order: saved=['a', 'b'], target=['b', 'a']" in message


def test_callable_error_identifies_both_functions():
    def original(x):
        return x

    def replacement(x):
        return x

    from neuralqx.utils.io.serialization.registry import component_description

    with pytest.raises(CheckpointError) as caught:
        _check_component(component_description(original), replacement, "model")
    message = str(caught.value)
    assert "model.callable:" in message
    assert "original" in message
    assert "replacement" in message


def test_compatible_checkpoint_still_reconstructs(checkpoint):
    original, path = checkpoint
    restored = nqx.vqs.VariationalState.from_file(path)
    samples = jnp.array([[0], [1]], dtype=jnp.int32)
    np.testing.assert_array_equal(
        original.log_value(samples), restored.log_value(samples)
    )


def test_reconstruction_distinguishes_missing_codec_from_wrong_version():
    recipe = encode_config(nqx.nn.MLP(1, hidden_features=(4,), rngs=0))
    bad_version = {**recipe, "version": 999}
    with pytest.raises(ReconstructionError) as caught:
        decode_config(bad_version)
    assert "codec.version: saved=999, target=1" in str(caught.value)
    with pytest.raises(ReconstructionError) as caught:
        decode_config({**recipe, "name": "not_registered.Model"})
    assert "Missing reconstruction codec for 'not_registered.Model'" in str(
        caught.value
    )
    assert "saved version=1" in str(caught.value)


def test_activation_contract_error_identifies_changed_flag():
    recipe = encode_config(nqx.nn.MLP(1, hidden_features=(4,), rngs=0))
    activation = dict(recipe["config"]["items"])["activation"]
    old = {**activation, "elementwise": not activation["elementwise"]}
    with pytest.raises(ReconstructionError) as caught:
        decode_config(old)
    assert f"activation.{activation['name']}.elementwise:" in str(caught.value)
    assert f"saved={old['elementwise']}, target={activation['elementwise']}" in str(
        caught.value
    )
