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


"""Sharded expectations of planar volume, spatial volume and radial triad spectra."""

import pytest

from .geometry import check_geometry

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("kind", ["planar", "spatial", "spherical"])
@pytest.mark.parametrize(
    "mode",
    [(True, False, False), (False, False, True), (True, True, True)],
    ids=["samples", "tensor", "joint"],
)
def test_embedded_geometry_and_its_gradient_are_independent_of_partition(kind, mode):
    check_geometry(kind, mode)
