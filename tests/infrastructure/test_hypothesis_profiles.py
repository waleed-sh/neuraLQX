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


"""Check that the two execution profiles override CI's inherited Hypothesis defaults."""

import os
import subprocess
import sys


def test_pr_and_nightly_profiles_under_github_actions():
    script = """
import tests.conftest
from hypothesis import settings
for name in ("nqx-ci", "nqx-extended"):
    settings.load_profile(name)
    print(settings.default.derandomize, settings.default.max_examples)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=dict(os.environ, CI="true", GITHUB_ACTIONS="true"),
        text=True,
        capture_output=True,
        check=True,
        timeout=45,
    )
    assert result.stdout.splitlines() == ["True 300", "False 1000"]
