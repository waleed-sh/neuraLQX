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


"""Verify the coverage floor on raw counters, including missing source files."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from . import check_coverage


def measured_file(project, root, *, statements, branches):
    path = project / root / "example.py"
    path.parent.mkdir(parents=True)
    path.touch()
    return {
        path.relative_to(project).as_posix(): {
            "summary": {
                "covered_lines": statements[0],
                "num_statements": statements[1],
                "covered_branches": branches[0],
                "num_branches": branches[1],
            }
        }
    }


@pytest.mark.parametrize(
    ("statements", "branches", "passes"),
    [
        ((93, 100), (93, 100), True),
        ((92999, 100000), (100, 100), False),
        ((100, 100), (92999, 100000), False),
        ((93, 100), (0, 0), True),
    ],
)
def test_each_package_must_meet_both_floors_before_rounding(
    tmp_path, statements, branches, passes
):
    files = measured_file(
        tmp_path, "large", statements=(100000, 100000), branches=(100000, 100000)
    )
    files.update(
        measured_file(tmp_path, "small", statements=statements, branches=branches)
    )
    report = {"meta": {"branch_coverage": True}, "files": files}
    assert check_coverage(report, ["large", "small"], 93, project=tmp_path) is passes


def test_new_source_file_missing_from_measurement_fails_the_gate(tmp_path):
    files = measured_file(tmp_path, "graph", statements=(20, 20), branches=(8, 8))
    # A report from before this source file was added is insufficient.
    (tmp_path / "graph" / "new.py").touch()
    report = {"meta": {"branch_coverage": True}, "files": files}
    with pytest.raises(ValueError, match=r"graph/new\.py"):
        check_coverage(report, ["graph"], 93, project=tmp_path)


def test_standalone_module_and_package_each_have_an_independent_floor(tmp_path):
    files = measured_file(tmp_path, "driver", statements=(100, 100), branches=(50, 50))
    (tmp_path / "cite.py").touch()
    files["cite.py"] = {
        "summary": dict(
            covered_lines=2, num_statements=2, covered_branches=1, num_branches=2
        )
    }
    report = {"meta": {"branch_coverage": True}, "files": files}
    assert not check_coverage(report, ["driver/*", "cite.py"], 93, project=tmp_path)
    del files["cite.py"]
    with pytest.raises(ValueError, match=r"cite\.py"):
        check_coverage(report, ["cite.py"], 93, project=tmp_path)


def test_gate_rejects_line_only_reports(tmp_path):
    with pytest.raises(ValueError, match="branch coverage"):
        check_coverage(
            {"meta": {"branch_coverage": False}}, ["graph"], 93, project=tmp_path
        )


def test_gate_rejects_an_empty_enrolment(tmp_path):
    with pytest.raises(ValueError, match="source must be enrolled"):
        check_coverage({"meta": {"branch_coverage": True}}, [], 93, project=tmp_path)


def test_pytest_fails_when_total_coverage_passes_but_branch_coverage_fails(tmp_path):
    package = tmp_path / "example"
    package.mkdir()
    (package / "__init__.py").write_text(
        "def magnitude(x):\n    if x < 0:\n        x = -x\n    return x\n"
    )
    (tmp_path / "test_example.py").write_text(
        "from example import magnitude\n\ndef test_negative():\n    assert magnitude(-4) == 4\n"
    )
    (tmp_path / "pyproject.toml").write_text(
        '[tool.coverage.run]\nsource = ["example"]\nbranch = true\nrelative_files = true\n'
        "[tool.coverage.report]\nfail_under = 75\n"
    )
    # Keep the child run's measurements separate from the parent pytest-cov run.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("COV_CORE_", "COVERAGE_"))
    }
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
    )
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "pytest_cov.plugin",
            "-p",
            "tests.conftest",
            "-c",
            "pyproject.toml",
            "--cov",
            "-q",
        ],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
        check=False,
    )
    # All four statements ran; missing one branch still allows a combined 5/6.
    assert run.returncode == pytest.ExitCode.TESTS_FAILED, run.stdout
    assert "example statements 4/4 (100.00%" in run.stdout, run.stdout
    assert "example branches 1/2 (50.00%" in run.stdout, run.stdout
