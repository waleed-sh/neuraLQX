---
title: Testing
---

# Testing

Run pytest from the root of your checkout with the development environment active. The `dev` extra installs pytest, Hypothesis and the coverage tools. If you have not installed the checkout yet, follow the [development environment guide](environment.md#source-and-test-development).

## Running tests locally

Run the full suite with the following command. Pytest discovers the tests under `tests/`, where each subpackage has its own directory.

```sh
python -m pytest
```

While working on a change, pass a directory or file to pytest to run a smaller selection. To find one test, list the collected tests and pass its full identifier, including the `::` before the test name. Use `-k` to match part of a name or `-m` to select tests by a marker. For example, the second command below runs compiled JAX tests that can use a single device. The `-rs` option shows why any tests were skipped.

```sh
python -m pytest --collect-only -q
python -m pytest -m "jaxjit and not multidevice" -rs
```

## Reproducing the pull request checks

On every pull request, push to `main` and merge queue run, GitHub Actions runs the CPU suite, including tests marked `slow`. The CPU jobs cover Linux and macOS, Python 3.11 through 3.14 and both settings of JAX 64-bit mode. Separate jobs start two cooperating JAX processes in each precision. Once the tests pass, **Merge tests** combines each CPU job's coverage with the two-process measurements at the same precision and checks each enrolled package independently.

To reproduce the four-device CPU job and the two-process check locally in a POSIX shell, use the following commands.

```sh
export JAX_PLATFORMS=cpu NEURALQX_ENABLE_X64=true JAX_ENABLE_X64=true
JAX_NUM_CPU_DEVICES=1 python -m coverage run --parallel-mode -m pytest \
  tests/vqs/test_connection_plans.py tests/vqs/test_exact_derivatives.py \
  -k 'test_connection_plans or compaction_and_streaming' --hypothesis-profile=nqx-ci
JAX_NUM_CPU_DEVICES=8 python -m coverage run --parallel-mode \
  -m pytest tests/sharding -m multidevice -k all_three_axes --hypothesis-profile=nqx-ci
python -m coverage run --parallel-mode -m pytest -m distributed --hypothesis-profile=nqx-ci
python -m coverage combine
JAX_NUM_CPU_DEVICES=4 python -m pytest -n 2 \
  -m "not distributed" --hypothesis-profile=nqx-ci --cov --cov-append
```

Eight logical CPU devices allow samples, operator terms and network tensors to each use two partitions in the same calculation. The profiler coordinator tests and the two-process runs open local loopback connections. The final run adds the four-device measurements using two independent pytest workers. Each subpackage or individual module listed in `tool.coverage.report.include` in `pyproject.toml` must reach 93% statement coverage and 93% branch coverage separately.

Property tests use Hypothesis to generate inputs. The pull request profile tries up to 300 reproducible examples per property. The separate nightly CPU workflow runs the same properties with up to 1,000 examples and varies the inputs between runs. Use the extended profile to run that search locally.

```sh
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=2 python -m pytest \
  -m hypothesis --hypothesis-profile=nqx-extended
```

## GPU and TPU tests

Accelerator tests check that JAX operations produce the expected results when compiled and executed on a GPU or TPU. The `jaxjit` marker selects compiled tests shared with the CPU suite. The `gpu` and `tpu` markers select cases that require a particular backend. A test also marked `multidevice` needs at least two local devices. Pytest skips it when only one is visible.

To run these tests locally, install the checkout with `python -m pip install -e ".[dev,cuda]"` on a Linux machine with an NVIDIA GPU, or use `".[dev,tpu]"` on a TPU host. Use the command for your hardware. See the [GPU and TPU installation guide](../../start/installation.md#gpu-and-tpu-support) for the runtime requirements.

```sh
JAX_PLATFORMS=cuda python -m pytest -m "jaxjit or gpu" --hypothesis-profile=nqx-ci
JAX_PLATFORMS=tpu python -m pytest -m "jaxjit or tpu" --hypothesis-profile=nqx-ci
```

Pull request and nightly runs use GitHub-hosted CPUs. To request an accelerator on GitHub, open **Actions → Tests → Run workflow**, choose the branch and select `gpu` or `tpu` under **Optional self-hosted accelerator**. This optional job runs independently of **Merge tests**. See [running a workflow manually](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow).

The repository needs access to a self-hosted Linux runner with the matching `gpu` or `tpu` label and hardware. Before starting pytest, the job verifies that JAX is using the requested backend. If no matching runner is available, the job queues. GitHub marks it as failed if it waits more than 24 hours. See [how GitHub matches self-hosted runners](https://docs.github.com/en/actions/reference/runners/self-hosted-runners#routing-precedence-for-self-hosted-runners).

## Documentation checks

From the repository root, run the infrastructure checks and the strict build in the [documentation environment](environment.md#documentation-only-development).

```sh
python docs/hooks/check_infrastructure.py -v
python -m mkdocs build --strict
```

These checks cover API discovery, navigation, dependency versions and the rendering of saved notebook outputs. Run changed Python examples in the development environment and check their results. The documentation build renders notebooks from their saved outputs without executing cells.

## Reporting validation in a pull request

Record which tests you ran and the backend you used. If a hardware-dependent test was skipped, say which configuration still needs checking. For a numerical change, describe the independent reference, such as a small case you can solve exactly, and how you chose the tolerance. For a sampling result, give the expected statistical uncertainty. For a bug fix, identify the test that fails on the original code and passes with the change.
