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


"""Check the bibliographic identity of every selectable group through the public API."""

import itertools
import re

import pytest

import neuralqx as nqx

KEYS = (
    "neuralqx2026github",
    "netket2:2019",
    "netket3:2022",
    "jax2018github",
    "flax2020github",
)
GROUPS = {"netket": KEYS[1:3], "jax": KEYS[3:4], "flax": KEYS[4:]}


def entries(selection):
    return re.findall(
        r"^@(?:software|article|misc)\{([^,]+),", str(selection), re.MULTILINE
    )


@pytest.mark.parametrize(
    "groups", [v for n in range(4) for v in itertools.permutations(GROUPS, n)]
)
def test_chaining_is_order_independent_deduplicated_and_leaves_prior_selection_intact(
    groups,
):
    selection = nqx.cite
    wanted = {KEYS[0]}
    for group in groups:
        previous = str(selection)
        child = getattr(selection, group)
        assert str(selection) == previous
        assert repr(getattr(child, group)) == str(child)
        selection = child
        wanted.update(GROUPS[group])
    assert entries(selection) == [key for key in KEYS if key in wanted]
    assert entries(nqx.cite) == [KEYS[0]]


@pytest.mark.installed_wheel
def test_complete_bibliography_has_balanced_entries_and_identifiable_works():
    complete = str(nqx.cite.all)
    assert complete == repr(nqx.cite.flax.netket.jax) == str(nqx.cite.all.all)
    assert entries(nqx.cite.all) == list(KEYS)
    for entry in complete.split("\n\n"):
        assert entry.count("{") == entry.count("}")
        assert all(
            re.search(rf"\b{field}\s*=", entry) for field in ("author", "title", "year")
        )
    records = dict(zip(KEYS, complete.split("\n\n"), strict=True))
    for key, fields in {
        "neuralqx2026github": (
            "@software",
            "Sherif, Waleed",
            "github.com/waleed-sh/neuraLQX",
        ),
        "netket2:2019": ("@article", "SoftwareX", "10.1016/j.softx.2019.100311"),
        "netket3:2022": ("@article", "SciPost", "10.21468/SciPostPhysCodeb.7"),
        "jax2018github": ("@misc", "Bradbury, James", "Composable Transformations"),
        "flax2020github": ("@misc", "Heek, Jonathan", "Neural Network Library"),
    }.items():
        assert all(field in records[key] for field in fields)


@pytest.mark.parametrize("group", ["unknown", "NetKet", "mpi"])
def test_unknown_group_raises_an_attribute_error(group):
    with pytest.raises(AttributeError, match=group):
        getattr(nqx.cite, group)


@pytest.mark.parametrize("group", GROUPS)
def test_a_selector_cannot_shadow_a_public_group(group):
    selection = nqx.cite.jax
    assert group in dir(selection)
    with pytest.raises(AttributeError):
        setattr(selection, group, "overwritten")
