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


"""Package discovery and compatibility match independently parsed PEP 440 versions."""

import operator
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st
from packaging.version import Version as PepVersion

from neuralqx.utils.errors import DependencyViolation
from neuralqx.utils.module.autoexport import auto_export
from neuralqx.utils.module.dependency_check import DependencyPolicy
from neuralqx.utils.module.dependency_check import enforce_policies
from neuralqx.utils.module.dependency_check import enforce_policy
from neuralqx.utils.module.version import NeuralqxVersion
from neuralqx.utils.module.version import Version
from neuralqx.utils.module.version import coerce_version
from neuralqx.utils.module.version import coerce_version_text
from neuralqx.utils.module.version import get_module_neuralqx_version
from neuralqx.utils.module.version import get_module_version
from neuralqx.utils.module.version import get_module_version_string
from neuralqx.utils.module.version import normalize_version
from neuralqx.utils.module.version import parse_version
from neuralqx.utils.module.version import try_parse_version


@pytest.mark.parametrize(
    "op", [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge]
)
@pytest.mark.parametrize(
    "lhs,rhs",
    [
        ("2!1.0rc1", "1!10"),
        ("1.2.post1", "1.2+cpu"),
        ("1.0", "1.0.0"),
        ("2.dev2", "2a1"),
        ("1+local.1", "1+local.2"),
    ],
)
def test_version_order_matches_packaging_for_all_wrappers(op, lhs, rhs):
    expected = op(PepVersion(lhs), PepVersion(rhs))
    for wrap in (Version, NeuralqxVersion):
        for other in (rhs, Version(rhs), NeuralqxVersion(rhs), PepVersion(rhs)):
            assert op(wrap(lhs), other) == expected


@given(st.lists(st.integers(0, 100), min_size=1, max_size=5), st.integers(0, 7))
def test_release_components_and_padding_match_packaging(parts, width):
    text = ".".join(map(str, parts))
    for v in (Version(parts), NeuralqxVersion(parts)):
        assert v.release == PepVersion(text).release
        assert (v.major, v.minor, v.patch) == tuple((parts + [0] * 3)[:3])
        assert v.as_tuple(width=width, fill=42) == tuple((parts + [42] * width)[:width])
        assert v.canonical == text and text in repr(v)
    assert normalize_version(parts, width=width) == tuple((parts + [0] * width)[:width])


@pytest.mark.parametrize(
    "bad", [True, -1, " ", [], [True], [2, -1], [0.2], [""], object(), "not-a-release"]
)
def test_failed_parse_has_explicit_strict_and_permissive_contracts(bad):
    with pytest.raises((TypeError, ValueError)):
        parse_version(bad)
    assert try_parse_version(bad) is None
    assert normalize_version(bad, width=2, strict=False) == (0, 0)
    with pytest.raises(ValueError):
        normalize_version(bad, width=-1, strict=False)


def test_coercions_and_unrelated_comparisons():
    for input_ in (2, " 2 ", ["2"], PepVersion("2"), NeuralqxVersion("2"), Version(2)):
        assert (
            coerce_version_text(input_) == "2"
            and coerce_version(input_).canonical == "2"
        )
    assert Version("v01").source == "v01" and hash(Version("v01")) == hash(Version(1))
    with pytest.raises(ValueError):
        Version(0).as_tuple(width=-1)
    assert normalize_version("3", width=2, strict=False) == (3, 0)
    for wrapper in (Version, NeuralqxVersion):
        v = wrapper("2.0")
        assert v != object() and not v == object()
        for op in (operator.lt, operator.le, operator.gt, operator.ge):
            with pytest.raises(TypeError):
                op(v, object())


@pytest.mark.parametrize("raw", [None, "", "UNKNOWN RELEASE", " 2.4rc1 "])
@pytest.mark.parametrize("strict", [True, False])
def test_module_versions_are_resolved_by_object_and_import_name(
    monkeypatch, raw, strict
):
    module = ModuleType("nqx_test_module_release")
    module.__version__ = raw
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for ref in (module, module.__name__):
        expected = (raw or "").strip() or "unknown"
        assert get_module_version_string(ref) == expected
        for read in (get_module_version, get_module_neuralqx_version):
            if raw == "UNKNOWN RELEASE":
                if strict:
                    with pytest.raises(ValueError):
                        read(ref, strict=True)
                else:
                    assert read(ref, strict=False) is None
            else:
                assert read(ref, strict=strict).release == (
                    (2, 4) if raw else (0, 0, 0)
                )


@pytest.mark.parametrize(
    "raw,min_,max_,reason",
    [
        ("1.0", "1", "2", None),
        ("2.0", "1", "2", None),
        ("99", None, "2", "maximum"),
        ("0.8", "1", None, "minimum"),
        ("???", "1", "2", "unparseable"),
        ("???", None, None, "unparseable"),
        (None, None, "2", None),
    ],
)
def test_dependency_policy_boundaries_and_actionable_diagnostics(
    monkeypatch, raw, min_, max_, reason
):
    name = "nqx_test_policy"
    monkeypatch.setitem(sys.modules, name, SimpleNamespace(__version__=raw))
    policy = DependencyPolicy(name, min_, max_, rationale="Numerical precision support")
    if reason is None:
        enforce_policies([policy])
    else:
        with pytest.raises(DependencyViolation) as err:
            enforce_policy(policy)
        assert all(
            text in str(err.value) for text in (name, reason, raw, policy.rationale)
        )


def test_policy_configuration_and_missing_dependency():
    for args in [(3, 2), ("bad", None), (None, "bad")]:
        with pytest.raises(ValueError):
            DependencyPolicy("nqx_test_policy", *args)
    with pytest.raises(DependencyViolation, match="not found"):
        enforce_policy(DependencyPolicy("nqx_absent_test_dependency"))


def test_autoexport_discovers_public_modules_in_order_and_rejects_collisions(
    monkeypatch, tmp_path
):
    parent = ModuleType("nqx_export_test")
    parent.__path__ = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    shared = object()
    for name in ("b", "a", "_private"):
        (tmp_path / f"{name}.py").touch()
        child = ModuleType(f"{parent.__name__}.{name}")
        child.shared = shared
        setattr(child, name.upper(), name)
        child._internal = 1
        if name == "b":
            child.__all__ = ["B", "shared"]
        monkeypatch.setitem(sys.modules, child.__name__, child)
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").touch()
    target = {}
    assert auto_export(parent.__name__, target, include_modules=True) == (
        "a",
        "shared",
        "A",
        "b",
        "B",
    )
    assert target["shared"] is shared and target["b"].B == "b"
    assert auto_export(parent.__name__, target, modules=["b", "a"]) == (
        "B",
        "shared",
        "A",
    )
    with pytest.raises(RuntimeError, match="duplicate"):
        auto_export(parent.__name__, {"shared": object()})
    assert auto_export("sys", {}) == ()
