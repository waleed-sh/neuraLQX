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


"""Accepted configuration values and failures at declaration and update time."""

import operator

import pytest

from neuralqx.config import ConfigManager
from neuralqx.config import ConfigOption
from neuralqx.config import ConfigValidationError
from neuralqx.config import get_static
from neuralqx.config import non_empty_string_validator
from neuralqx.config import non_negative_int_tuple_validator
from neuralqx.config import non_negative_int_validator
from neuralqx.config import parse_bool
from neuralqx.config import parse_csv_tuple
from neuralqx.config import parse_float
from neuralqx.config import parse_int
from neuralqx.config import parse_optional_int
from neuralqx.config import parse_optional_int_tuple
from neuralqx.config import parse_optional_string
from neuralqx.config import positive_int_validator


@pytest.mark.parametrize(
    "parser,raw,expected",
    [
        (parse_bool, True, True),
        (parse_bool, 0, False),
        (parse_bool, 1, True),
        *[(parse_bool, x, True) for x in (" TRUE ", "yes", "1", "t", "on", "Y")],
        *[(parse_bool, x, False) for x in (" FALSE ", "no", "0", "f", "off", "N")],
        (parse_int, " -12 ", -12),
        (parse_int, 7.0, 7),
        (parse_float, "1.25e-2", 0.0125),
        (parse_optional_int, "null", None),
        (parse_optional_int, None, None),
        (parse_optional_int, "2", 2),
        (parse_optional_string, None, None),
        (parse_optional_string, " NoNe ", None),
        (parse_optional_string, " ab ", "ab"),
        (parse_csv_tuple, None, ()),
        (parse_csv_tuple, " a,b, , ", ("a", "b")),
        (parse_csv_tuple, [" A ", "", "bb"], ("A", "bb")),
        (parse_optional_int_tuple, None, None),
        (parse_optional_int_tuple, "null", None),
        (parse_optional_int_tuple, " 3, 0,,2", (3, 0, 2)),
        (parse_optional_int_tuple, (3, "0"), (3, 0)),
        (parse_optional_int_tuple, 3, (3,)),
    ],
)
def test_config_file_environment_and_python_spellings(parser, raw, expected):
    value = parser(raw)
    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize(
    "validator,value",
    [
        (parse_bool, 3),
        (parse_bool, "maybe"),
        (parse_int, True),
        (parse_int, "1.5"),
        (parse_int, 1.5),
        (parse_int, float("inf")),
        (parse_float, False),
        (parse_float, object()),
        (parse_optional_int, "m"),
        (parse_optional_string, 3),
        (parse_csv_tuple, [1]),
        (parse_csv_tuple, 3),
        (parse_optional_int_tuple, 3.2),
        (parse_optional_int_tuple, [True]),
        (non_negative_int_tuple_validator, [0, -1]),
        (positive_int_validator, 0),
        (non_negative_int_validator, -1),
        (non_empty_string_validator, ""),
    ],
)
def test_invalid_config_values_report_validation_error(validator, value):
    with pytest.raises(ConfigValidationError):
        validator(value)


@pytest.mark.parametrize("case_sensitive", [False, True])
def test_enum_normalization_rejection_and_failed_registration(case_sensitive):
    cfg = ConfigManager()
    cfg.define_enum(
        "algorithm",
        default="QR",
        values=["QR", "CG"],
        case_sensitive=case_sensitive,
        doc="",
    )
    assert cfg.algorithm == ("QR" if case_sensitive else "qr")
    cfg.algorithm = "CG" if case_sensitive else " cG "
    for invalid in [13, "svd"] + (["cg"] if case_sensitive else []):
        with pytest.raises(ConfigValidationError):
            cfg.set("algorithm", invalid)
    with pytest.raises(ConfigValidationError):
        cfg.define_int("algorithm", default=3, doc="")
    with pytest.raises(ConfigValidationError):
        cfg.define_int("threads", default=3, doc="", env_default=["FIRST", 2])
    with pytest.raises(ConfigValidationError):
        cfg.register_option(ConfigOption("", 0, ""))
    with pytest.raises(ConfigValidationError):
        cfg.register_option(ConfigOption("wrong", 1.5, "", value_type=int))
    assert cfg.list_options() == ("algorithm",)


def test_default_and_explicit_values_have_the_same_declared_type():
    cfg = ConfigManager()
    cfg.register_option(
        ConfigOption("capture", 1, "", parser=parse_bool, value_type=bool)
    )
    assert cfg.capture is True and cfg.describe_option("capture")["default"] is True
    cfg.capture = 1
    assert cfg.capture is True


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: operator.setitem(d, "Errors Directory", "new"),
        lambda d: operator.delitem(d, "Errors Directory"),
        lambda d: d.clear(),
        lambda d: d.pop("Errors Directory"),
        lambda d: d.popitem(),
        lambda d: d.setdefault("extra", 3),
        lambda d: d.update(extra=3),
        lambda d: operator.ior(d, {"extra": 3}),
    ],
)
def test_all_in_place_dictionary_operations_protect_runtime_constants(mutate):
    cfg = ConfigManager()
    before = dict(cfg.statics)
    with pytest.raises(TypeError):
        mutate(cfg.statics)
    assert cfg.statics == before
    assert cfg.get_static("Errors Directory") == get_static("Errors Directory")
    with pytest.raises(KeyError):
        cfg.get_static("absent")
