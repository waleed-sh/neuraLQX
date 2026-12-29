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


"""Summarize failed pytest cases without copying tracebacks into the job summary."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def failure_summary(report: Path) -> str:
    """Return bounded Markdown, including a fallback for interrupted pytest runs."""
    title = "## Single-device VQS connection planning failed\n\n"
    try:
        root = ET.parse(report).getroot()
    except (OSError, ET.ParseError):
        return title + "No complete JUnit report was available. See the pytest step log."

    failures = []
    for case in root.iter("testcase"):
        if case.find("failure") is None and case.find("error") is None:
            continue
        name = "::".join(filter(None, (case.get("classname"), case.get("name"))))
        # Parameter IDs can contain Markdown, HTML or line breaks. Keep each
        # entry on a single line inside an indented code block.
        name = " ".join(name.split()) or "(unnamed test)"
        failures.append("    " + (name if len(name) <= 240 else name[:237] + "..."))

    if not failures:
        return title + "JUnit listed no failing tests. See the pytest step log."
    lines = failures[:10]
    if len(failures) > len(lines):
        lines.append(f"\n{len(failures) - len(lines)} more failures in the JUnit report.")
    return title + "\n".join(lines)


if __name__ == "__main__":
    print(failure_summary(Path(sys.argv[1])))
