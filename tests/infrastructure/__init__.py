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


"""Per-subpackage coverage checks for the active pytest suite."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory


def measured_report(coverage, reports):
    """Reuse pytest-cov's JSON output, or read the combined data for terminal-only runs."""
    if "json" in reports:
        destination = reports["json"] or coverage.get_option("json:output")
        if destination != "-":
            return json.loads(Path(destination).read_text(encoding="utf-8"))
    coverage.load()
    with TemporaryDirectory() as directory:
        destination = Path(directory) / "coverage.json"
        coverage.json_report(outfile=str(destination))
        return json.loads(destination.read_text(encoding="utf-8"))


def check_coverage(report, roots, minimum, *, project):
    """Check all enrolled Python source files against both unrounded thresholds."""
    if not roots:
        raise ValueError("At least one coverage source must be enrolled")
    if not report["meta"].get("branch_coverage"):
        raise ValueError("A branch coverage report is required")
    passed = True
    for root in roots:
        root = root.removesuffix("/*")
        source = project / root
        sources = [source] if source.is_file() else source.rglob("*.py")
        paths = sorted(path.relative_to(project).as_posix() for path in sources)
        missing = set(paths).difference(report["files"])
        if not paths or missing:
            raise ValueError(
                f"{root} has missing coverage data for {sorted(missing) or [root]}"
            )
        summaries = [report["files"][path]["summary"] for path in paths]
        for label, covered, total in (
            ("statements", "covered_lines", "num_statements"),
            ("branches", "covered_branches", "num_branches"),
        ):
            hits = sum(row[covered] for row in summaries)
            count = sum(row[total] for row in summaries)
            if count == 0:
                if label == "statements":
                    raise ValueError(f"{root} has no measured statements")
                print(f"{root} has no branches")
                continue
            print(
                f"{root} {label} {hits}/{count} ({100 * hits / count:.2f}%, minimum {minimum:g}%)"
            )
            passed &= 100 * hits >= minimum * count
    return passed
