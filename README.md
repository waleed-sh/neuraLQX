<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/images/tetra-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/images/tetra.svg">
    <img src="https://raw.githubusercontent.com/waleed-sh/neuraLQX/main/docs/assets/images/tetra.svg" width="160" height="160" alt="neuraLQX logo, four triangular faces of an unfolded tetrahedron">
  </picture>
</p>

# neuraLQX: high performance large scale variational simulations for loop quantum gravity

<p align="left">
  <a href="https://pypi.org/project/neuraLQX/"><img src="https://img.shields.io/pypi/v/neuraLQX.svg" alt="PyPI version"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/python-3.11--3.14-blue" alt="Python 3.11 through 3.14"></a>
  <a href="https://github.com/waleed-sh/neuraLQX/actions?query=branch%3Amain"><img src="https://img.shields.io/github/check-suites/waleed-sh/neuraLQX/main?label=CI&amp;logo=github" alt="CI status on main"></a>
  <a href="https://codecov.io/gh/waleed-sh/neuraLQX"><img src="https://codecov.io/gh/waleed-sh/neuraLQX/graph/badge.svg?token=V71NJPJHRE" alt="codecov"></a>
  <a href="https://neuralqx.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/neuralqx/badge/?version=latest" alt="Documentation status"></a>
  <a href="https://github.com/waleed-sh/neuraLQX/blob/main/LICENSE"><img src="https://img.shields.io/github/license/waleed-sh/neuraLQX.svg" alt="Apache License 2.0"></a>
</p>

<p align="left">
  <a href="#overview">Overview</a> - 
  <a href="#installation">Installation</a> - 
  <a href="#what-does-v2-look-like">What does v2 look like?</a> - 
  <a href="https://neuralqx.readthedocs.io/en/latest/">Documentation</a> - 
  <a href="#citing-neuralqx">Citing</a>
</p>

neuraLQX is a [JAX](https://docs.jax.dev/en/latest/)-native high-performance Python framework for variational simulations quantum-many body simulations which is 
also tailored specifically for variational canonical loop quantum gravity (LQG). It combines variational
Monte Carlo (VMC) with neural quantum state (NQS) ansätze implemented in
[Flax NNX](https://flax.readthedocs.io/en/latest/nnx_basics.html).


## Overview

neuraLQX provides native Hilbert spaces and samplers for general quantum many-body systems with specific focus on
[Abelian U(1) and U(1)³ charge networks](https://neuralqx.readthedocs.io/en/latest/concepts/hilbert/u1/)
and [SU(2) spin networks](https://neuralqx.readthedocs.io/en/latest/concepts/hilbert/su2/) used in LQG.
The [U(1)³ weak coupling model](https://neuralqx.readthedocs.io/en/latest/concepts/lqx/wcl-spatial/)
and the [SU(2) model](https://neuralqx.readthedocs.io/en/latest/concepts/lqx/su2/)
each provide area and volume operators together with a regularised Euclidean
Hamilton constraint.

neuraLQX also includes a [symbolic operator language](https://neuralqx.readthedocs.io/en/latest/concepts/operators/symbolic/)
which lets you define quantum operators and constraints in a declarative manner by specifying which
basis configurations a term connects and the corresponding matrix elements. The symbolic compiler then generates
efficient JAX code to represent the operator in a matrix-free way, without you having to write it yourself.

The package ships with [built-in NQS ansätze](https://neuralqx.readthedocs.io/en/latest/concepts/networks/models/)
include multilayer perceptrons, restricted Boltzmann machines and graph
neural networks while the [custom model interface](https://neuralqx.readthedocs.io/en/latest/concepts/networks/custom-models/)
allows you to define your own networks and accepts Flax NNX modules, Flax Linen modules and pure JAX functions.
For large calculations, neuraLQX offers [3D parallelism](#3d-parallelism) which distributes sampling,
operator evaluation and neural network contractions across devices.

Follow the [quick start guide](https://neuralqx.readthedocs.io/en/latest/start/quickstart/)
which covers an SU(2) calculation with [adaptive importance sampling](https://neuralqx.readthedocs.io/en/latest/concepts/samplers/importance/)
and [stochastic reconfiguration](https://neuralqx.readthedocs.io/en/latest/concepts/optimisers/sr/).
The [first tutorial](https://neuralqx.readthedocs.io/en/latest/tutorials/notebooks/first-simulation/)
introduces VMC through a U(1) model on a single plaquette.

## Installation

Use **Python 3.11 through 3.14** and choose the command for your hardware.
The [installation guide](https://neuralqx.readthedocs.io/en/latest/start/installation/)
explains how to create a virtual environment and check which devices JAX can see.

### CPU

The standard installation includes the CPU version of JAX. This is enough
to run the [quick start](https://neuralqx.readthedocs.io/en/latest/start/quickstart/).

```bash
python -m pip install --upgrade "neuralqx>=2"
```

### NVIDIA GPUs

If JAX already sees your GPU, as it may in Google Colab, install plain
`neuralqx` to keep the existing CUDA plugin. In a fresh Linux environment,
the `cuda` extra installs JAX with CUDA support. The [GPU setup guide](https://neuralqx.readthedocs.io/en/latest/distributed/single-gpu/)
covers driver requirements and how to select a specific CUDA version.

```bash
python -m pip install --upgrade "neuralqx[cuda]>=2"
```

### TPUs

On Linux, the `tpu` extra installs JAX and the TPU runtime. For Google Cloud,
run this command on the [TPU VM](https://docs.jax.dev/en/latest/installation.html#google-cloud-tpu) itself.

```bash
python -m pip install --upgrade "neuralqx[tpu]>=2"
```

## What does v2 look like?

Version 2, among many things, introduces gauge invariant SU(2) spin network bases and a
compiler for symbolic operators. The two examples below use the same
Monte Carlo samples to estimate the area of a surface and the number of
punctures with nonzero spin.

### SU(2) spin networks

An SU(2) spin network assigns spins to edges and intertwiners to vertices, therefore requiring heterogeneous
truncated discrete Hilbert spaces which neuraLQX supports natively. At each vertex, the intertwiner couples the 
incident spins to a singlet. The basis therefore satisfies the Gauss constraint by construction.

On the 3 x 3 lattice below, the plane *x* = 1/2 intersects three edges.
The cutoff `two_j_max=2` allows spins 0, 1/2 and 1. We estimate the
[area of the surface](https://neuralqx.readthedocs.io/en/latest/concepts/lqx/su2/#area)
in a state parametrised by a multilayer perceptron with two hidden layers.

```python
import neuralqx as nqx

graph = nqx.graph.Grid2D(3, 3)
hilbert = nqx.hilbert.SU2Hilbert(graph, two_j_max=2)
geometry = nqx.lqx.LqxSU2(hilbert)

sampler = nqx.sampler.MetropolisSU2(hilbert, n_chains=16)
network = nqx.nn.MLP(hilbert.size, hidden_features=(32, 32), rngs=7)
state = nqx.vqs.VariationalState(
    sampler, network, n_samples=512, sampler_seed=11
)

surface = [e for e in graph.edges if e.start.x < 0.5 < e.end.x]
area = geometry.get_area(surface)
mean_area = state.expect(area).mean
```

### Symbolic operators

Quantum operators can now be defined in a domain specific language provided by neuraLQX which is close to their 
mathematical expressions without sacrificing on performance. Read more about it [here](https://neuralqx.readthedocs.io/en/latest/concepts/operators/symbolic/).

As an example, in the default flux units, the built-in area operator of the SU(2) model assigns each puncture
of spin *j* a weight of √(*j*(*j* + 1)). We define the puncture count
symbolically by assigning a weight of one to each intersected edge with
*j* > 0 and zero to the rest.

```python
from neuralqx.operator import symbolic as s

punctures = (
    s.SymbolicOperatorBuilder(hilbert, "punctures", hermitian=True)
    .for_each("e", over=surface)
    .where(s.site("e").value > 0)
    .emit(matrix_element=1)
    .compile()
)

mean_punctures = state.expect(punctures).mean
```

The [symbolic operator tutorial](https://neuralqx.readthedocs.io/en/latest/tutorials/notebooks/symbolic-operators/)
also covers off-diagonal terms that change edge labels, with examples from
the Kogut–Susskind Hamiltonian and quantum reduced loop gravity.

### 3D parallelism

To support extremely large simulations, neuraLQX can distribute a VMC calculation along three axes. Each can be
used independently or combined with the others across one or more nodes.

| Axis | How the work is divided |
| --- | --- |
| [Sample parallelism](https://neuralqx.readthedocs.io/en/latest/distributed/sharding/#samples-and-chains) | Devices advance independent Markov chains and evaluate different batches of configurations. |
| [Operator parallelism](https://neuralqx.readthedocs.io/en/latest/distributed/sharding/#operator-terms) | Devices evaluate separate terms of an operator, such as the local constraints at different vertices, then sum their contributions. |
| [Tensor parallelism](https://neuralqx.readthedocs.io/en/latest/distributed/tensor-parallelism/) | Devices share a network evaluation by splitting the weights and tensor contractions within a layer. |

Sample parallelism is enabled by default. To distribute both chains and
operator terms, just set `NEURALQX_SHARDING=samples,operators` before importing
neuraLQX. Setting `NEURALQX_SHARDING=all` also enables tensor parallelism.
The [configuration guide](https://neuralqx.readthedocs.io/en/latest/distributed/configuration/#mesh-names-and-sizes)
explains how to set the size of each axis through environment variables.

The [`nqx.nn`](https://neuralqx.readthedocs.io/en/latest/api/public/neuralqx/nn/)
module supplies neural networks, reusable layers and
[tensor partitioning rules](https://neuralqx.readthedocs.io/en/latest/distributed/tensor-parallelism/models/#layouts-supplied-for-each-architecture).
For the built-in ansätze, you can change the layout through environment
variables without editing the model. [Custom networks](https://neuralqx.readthedocs.io/en/latest/distributed/tensor-parallelism/custom-models/)
can reuse the rules for supported layers or specify their own parameter layouts.

The [multi-GPU](https://neuralqx.readthedocs.io/en/latest/distributed/multi-gpu/)
and [multi-node](https://neuralqx.readthedocs.io/en/latest/distributed/multi-node/)
guides cover device allocation and launch settings.

## Version 1.x

Version 2 replaces the NetKet-based simulation code and changes the Python API.
To reproduce a calculation written for v1, install
[neuraLQX 1.1.3 from PyPI](https://pypi.org/project/neuraLQX/1.1.3/)
in a separate environment and use the [archived documentation](https://neuralqx.readthedocs.io/en/v1.1.3/)
and [1.x changelog](https://neuralqx.readthedocs.io/en/v1.1.3/change_log.html).

## Citing neuraLQX

If you use neuraLQX in your research, please cite the software according to our citation rules.

<details open>
<summary>BibTeX for neuraLQX 2.0.0</summary>

```bibtex
@software{neuralqx2026github,
  author = {Sherif, Waleed},
  title = {{neuraLQX}: a high-performance simulations toolkit for variational loop quantum gravity},
  url = {http://github.com/waleed-sh/neuraLQX},
  version = {2.0.0},
  year = {2026},
}
```

</details>

Early versions of neuraLQX used NetKet for variational Monte Carlo. Please
also cite [both NetKet papers](https://neuralqx.readthedocs.io/en/latest/start/citing/#acknowledge-netket).
The [citation guide](https://neuralqx.readthedocs.io/en/latest/start/citing/)
includes the JAX and Flax references. You can print all five BibTeX entries
from Python.

```python
import neuralqx as nqx

print(nqx.cite.all)
```

## Community

Ask questions in [GitHub Discussions](https://github.com/waleed-sh/neuraLQX/discussions)
or [report a bug](https://github.com/waleed-sh/neuraLQX/issues).

## License

neuraLQX is distributed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
