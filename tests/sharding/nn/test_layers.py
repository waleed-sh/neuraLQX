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


"""Tensor ownership and reference Jacobians for the public composable layers."""

import numpy as np
import pytest

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx import nn
from neuralqx.jax.tensor_parallel import tensor_mesh
from tests.nn.layer_reference import LAYERS
from tests.sharding.layouts import execution

from .layers import check_layer

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("kind", LAYERS)
@pytest.mark.parametrize(
    "samples,operators", [(False, False), (True, False), (False, True), (True, True)]
)
def test_tensor_layers_preserve_weights_outputs_and_derivatives(
    kind, samples, operators
):
    with execution(
        samples=samples,
        operators=operators,
        tensor=2 if samples or operators else jax.device_count(),
    ):
        check_layer(kind)


def test_centered_layer_norm_resolves_small_fluctuations_on_a_large_background():
    with execution(samples=False, tensor=jax.device_count()):
        features = max(8, jax.device_count())
        offsets = np.arange(features, dtype=np.float32) / 8
        x = np.stack((4096 + offsets, -4096 + offsets[::-1]))
        model = nn.init_tensor_parallel(
            lambda: nn.layers.LayerNorm(
                features, epsilon=2e-4, use_fast_variance=False, rngs=5
            )
        )
        mesh = tensor_mesh()
        data = jax.device_put(x, NamedSharding(mesh, P(None, mesh.axis_names[-1])))
        centered = x.astype(np.float64) - x.mean(-1, keepdims=True, dtype=np.float64)
        expected = centered / np.sqrt((centered**2).mean(-1, keepdims=True) + 2e-4)
        np.testing.assert_allclose(
            jax.jit(model.__call__)(data), expected, atol=8e-6, rtol=2e-5
        )


@pytest.mark.parametrize(
    "kind,rules",
    [
        ("embed", {"embedding": P("tensor", None)}),
        ("linear", {"kernel": P("tensor", None), "bias": P()}),
        ("conv", {"kernel": P(None, "tensor", None), "bias": P()}),
        (
            "sequential",
            {
                "layers/0/kernel": P("tensor", None),
                "layers/0/bias": P(),
                "layers/2/kernel": P(None, "tensor"),
                "layers/2/bias": P("tensor"),
            },
        ),
    ],
)
def test_user_selected_layouts_and_custom_axis_names(kind, rules):
    with execution(
        samples=True,
        operators=True,
        tensor=2,
        mesh_tensor_axis_name="features",
        mesh_sample_axis_name="walkers",
        mesh_operator_axis_name="terms",
    ):
        check_layer(kind, override=rules)
