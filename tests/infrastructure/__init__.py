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


def check_job_coverage(artifacts, output, *, jobs, project):
    """Pair each CPU job with its two-process run at the same JAX precision."""
    from coverage import Coverage
    from coverage import CoverageData

    cpu_jobs = sorted(artifacts.glob("cpu-*"))
    if jobs < 1 or len(cpu_jobs) != jobs:
        raise ValueError(f"Expected {jobs} CPU artifacts, found {len(cpu_jobs)}")
    output.mkdir(parents=True, exist_ok=True)
    passed = True
    inputs = set()
    with TemporaryDirectory() as temporary:
        for job in cpu_jobs:
            candidates = list(job.glob("x64-*.coverage"))
            if len(candidates) != 1 or candidates[0].stem not in {
                "x64-true",
                "x64-false",
            }:
                raise ValueError(f"Missing or ambiguous CPU precision in {job.name}")
            cpu = candidates[0]
            ranks = artifacts / f"distributed-cpu-{cpu.stem}" / "ranks.coverage"
            for path in (cpu, ranks):
                if not path.is_file():
                    raise ValueError(f"Missing coverage artifact: {path}")
                data = CoverageData(basename=str(path))
                data.read()
                if not data.has_arcs() or not any(
                    data.arcs(name) for name in data.measured_files()
                ):
                    raise ValueError(f"Expected measured branch data in {path}")
                inputs.add(str(path))
            coverage = Coverage(
                data_file=str(Path(temporary) / job.name),
                config_file=str(project / "pyproject.toml"),
            )
            coverage.combine(data_paths=[str(cpu), str(ranks)], strict=True, keep=True)
            report = output / f"{job.name}.json"
            coverage.json_report(outfile=str(report))
            print(f"\n{job.name} with {ranks.parent.name}")
            passed &= check_coverage(
                json.loads(report.read_text(encoding="utf-8")),
                coverage.get_option("report:include")
                or coverage.get_option("run:source"),
                coverage.get_option("report:fail_under"),
                project=project,
            )
        # Codecov receives the union once. Keep the independent checks above so
        # one configuration cannot cover missing branches in another.
        combined = Coverage(
            data_file=str(Path(temporary) / "combined"),
            config_file=str(project / "pyproject.toml"),
        )
        combined.combine(data_paths=sorted(inputs), strict=True, keep=True)
        combined.xml_report(outfile=str(output / "coverage.xml"))
    return passed
