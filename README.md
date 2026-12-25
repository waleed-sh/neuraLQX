<div align="center">
  <img src="https://raw.githubusercontent.com/waleed-sh/neuraLQX/main/docs/assets/images/logo.png" width="420">
</div>

<div align="center">

# neuraLQX
**Variational simulations for canonical Loop Quantum Gravity with [JAX](https://github.com/jax-ml/jax).**

[![PyPI](https://img.shields.io/pypi/v/neuraLQX.svg)](https://pypi.org/project/neuraLQX/)
![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fwaleed-sh%2FneuraLQX%2Fmain%2Fpyproject.toml)
[![License](https://img.shields.io/github/license/waleed-sh/neuraLQX.svg)](https://github.com/waleed-sh/neuraLQX/blob/main/LICENSE)
[![Documentation Status](https://readthedocs.org/projects/neuralqx/badge/?version=latest)](https://neuralqx.readthedocs.io/en/latest/?badge=latest)

</div>

---

neuraLQX is an open-source Python package for variational simulations in canonical Loop Quantum Gravity.
It provides graphs, Hilbert spaces, gauge groups, constraints and projectors.
The sampling and optimisation code uses JAX for array operations and automatic differentiation.

## Installation

neuraLQX requires **Python ≥ 3.11**.

### Stable release (PyPI)

```bash
pip install --upgrade neuralqx
```

### From source (editable)

```bash
git clone https://www.github.com/waleed-sh/neuralqx
cd neuralqx
pip install -e .
```

### Optional extras

#### Developer / contributor dependencies

```bash
pip install --upgrade "neuralqx[dev]"
```

#### GPU support (Linux only)

```bash
pip install --upgrade "neuralqx[cuda]"
```

#### TPU support

```bash
pip install --upgrade "neuralqx[tpu]"
```

#### Docs

```bash
pip install --upgrade "neuralqx[docs]"
```

#### NVIDIA profiling

```bash
pip install --upgrade "neuralqx[profile-nvidia]"
```

## Getting help & contributing

- Ask questions on [GitHub Discussions](https://github.com/waleed-sh/neuraLQX/discussions).

- Report bugs on [GitHub Issues](https://github.com/waleed-sh/neuraLQX/issues).

- Read the [documentation](https://neuralqx.readthedocs.io/en/latest/).


## License

This package is licensed under the [Apache License 2.0](https://github.com/waleed-sh/neuraLQX/blob/main/LICENSE).
