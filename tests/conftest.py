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


"""Shared execution profiles and device requirements for the active suite."""

import os
from importlib.metadata import version

import pytest
from hypothesis import settings

from .infrastructure import check_coverage
from .infrastructure import measured_report

# Select the headless renderer before any test imports pyplot.
os.environ.setdefault("MPLBACKEND", "Agg")
settings.register_profile("nqx-ci", derandomize=True, max_examples=300, deadline=None)
settings.register_profile(
    "nqx-extended", derandomize=False, max_examples=1000, deadline=None, print_blob=True
)


def pytest_report_header():
    return (
        f"JAX {version('jax')} / jaxlib {version('jaxlib')}, "
        f"JAX_PLATFORMS={os.getenv('JAX_PLATFORMS', 'auto')}, "
        f"JAX_NUM_CPU_DEVICES={os.getenv('JAX_NUM_CPU_DEVICES', 'default')}"
    )


def pytest_runtest_setup(item):
    """Keep host-only runs usable and respect the backend chosen by the runner."""
    for backend in ("gpu", "tpu"):
        if item.get_closest_marker(backend):
            import jax

            if jax.default_backend() != backend:
                pytest.skip(f"requires the {backend} backend")
    if item.get_closest_marker("multidevice"):
        import jax

        if jax.local_device_count() < 2:
            pytest.skip("requires two local devices, e.g. JAX_NUM_CPU_DEVICES=2")


def pytest_sessionfinish(session, exitstatus):
    """Enforce both coverage floors once, after pytest-cov combines all workers."""
    config = session.config
    if (
        exitstatus != pytest.ExitCode.OK
        or config.option.collectonly
        or hasattr(config, "workerinput")
    ):
        return
    # A bare --cov measures the configured packages. An explicit source is a
    # focused coverage run and uses pytest-cov's own selection and threshold.
    if True not in config.getoption("--cov", default=[]) or config.getoption(
        "--no-cov", default=False
    ):
        return

    from coverage import Coverage
    from coverage.exceptions import CoverageException

    print("\nCoverage by subpackage")
    try:
        coverage = Coverage(config_file=config.getoption("--cov-config"))
        minimum = config.getoption("--cov-fail-under")
        if minimum is None:
            minimum = coverage.get_option("report:fail_under")
        passed = check_coverage(
            measured_report(coverage, config.getoption("--cov-report")),
            coverage.get_option("report:include") or coverage.get_option("run:source"),
            minimum,
            project=config.rootpath,
        )
    except (OSError, ValueError, KeyError, CoverageException) as exc:
        print(f"Coverage check failed: {exc}")
    else:
        if passed:
            return
        print("Coverage is below the required per-package minimum.")
    session.exitstatus = pytest.ExitCode.TESTS_FAILED
