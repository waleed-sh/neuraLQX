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


"""Regression checks for the early single-device VQS test report."""

from pathlib import Path

import pytest
import yaml

from .junit_summary import failure_summary


def test_summary_lists_failures_and_collection_errors_without_tracebacks(tmp_path):
    report = tmp_path / "failure.xml"
    report.write_text(
        """<testsuites><testsuite>
        <testcase classname="tests.vqs" name="test_ok"/>
        <testcase name="test_skip"><skipped/></testcase>
        <testcase classname="tests.vqs" name="test_plan[2]">
          <failure message="private">traceback</failure>
        </testcase>
        </testsuite><testsuite>
        <testcase name="test_load"><error>collection failure</error></testcase>
        </testsuite></testsuites>""",
        encoding="utf-8",
    )
    summary = failure_summary(report)
    assert "    tests.vqs::test_plan[2]" in summary
    assert "    test_load" in summary
    for omitted in ("test_ok", "test_skip", "private", "traceback", "collection failure"):
        assert omitted not in summary


@pytest.mark.parametrize("contents", [None, "", "<testsuite>", "<testsuite/>"])
def test_summary_falls_back_to_step_log_if_no_cases_can_be_reported(tmp_path, contents):
    report = tmp_path / "interrupted.xml"
    if contents is not None:
        report.write_text(contents, encoding="utf-8")
    assert "pytest step log" in failure_summary(report)


def test_summary_bounds_and_formats_untrusted_parameter_names(tmp_path):
    report = tmp_path / "long.xml"
    name = "test_a&#10;# heading " + "x" * 1000
    case = f'<testcase name="{name}"><failure/></testcase>'
    report.write_text(f"<testsuite>{case * 13}</testsuite>", encoding="utf-8")
    summary = failure_summary(report)
    assert summary.count("    test_a # heading") == 10
    assert "3 more failures" in summary
    assert max(map(len, summary.splitlines())) <= 244


def test_early_vqs_report_is_distinct_and_uploaded_even_after_failure():
    workflow = Path(__file__).resolve().parents[2] / ".github/workflows/tests.yml"
    if not workflow.is_file():
        pytest.skip("Source distributions exclude GitHub workflows")
    cpu = yaml.load(workflow.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)["jobs"]["cpu"]
    steps = cpu["steps"]
    vqs = next(step for step in steps if step.get("id") == "vqs")
    summary = next(step for step in steps if "junit_summary.py" in step.get("run", ""))
    upload = next(
        step for step in steps if step.get("uses", "").startswith("actions/upload-artifact@")
    )
    assert steps.index(vqs) < steps.index(summary) < steps.index(upload)
    assert vqs.get("continue-on-error", "false") == "false"
    assert vqs["env"]["JAX_NUM_CPU_DEVICES"] == "1"
    report = "test-results/vqs-connection-plans.xml"
    assert f"--junitxml={report}" in vqs["run"]
    assert summary["if"] == "failure() && steps.vqs.outcome == 'failure'"
    assert report in summary["run"] and '"$GITHUB_STEP_SUMMARY"' in summary["run"]
    assert upload["if"] == "always()"
    assert upload["with"]["path"] == "test-results/"
    assert sum(report in step.get("run", "") for step in steps) == 2
