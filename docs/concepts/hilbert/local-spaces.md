---
title: Local spaces
---

# Local spaces

A local space specifies the allowed values of one quantum label. A graph Hilbert space places those local degrees of freedom on edges, vertices, or both. Separating these decisions lets you express a uniform charge model, vertex matter coupled to edge labels, or a model with different truncations in different parts of the graph.

This page develops that construction using the generic discrete spaces. For the supplied gauge theories, the [U(1)](u1.md) and [SU(2)](su2.md) constructors also provide the representation and constraints required by those models.

## Describe one scalar label

[`LocalRange`](../../api/public/neuralqx/hilbert/index.md#neuralqx.hilbert.LocalRange) represents an arithmetic sequence. Its arguments are the first value, the step, and the **number of values**, rather than a stopping value:

$$
Q = \{a + k\Delta \mid k=0,\ldots,d-1\}.
$$

[`ExplicitLocalSpace`](../../api/public/neuralqx/hilbert/index.md#neuralqx.hilbert.ExplicitLocalSpace) supplies the values individually. Use it when the domain is irregular or when you need a particular local basis order.

```python
import neuralqx as nqx

charges = nqx.hilbert.LocalRange(start=-2, step=1, size=5)
selected = nqx.hilbert.ExplicitLocalSpace((-3, 0, 2))

print(charges.all_values().tolist())
print(selected.all_values().tolist())
print(charges.contains([-2, 0, 3]).tolist())
print(selected.values_to_indices([-3, 2]).tolist())
```

```text
[-2, -1, 0, 1, 2]
[-3, 0, 2]
[True, True, False]
[0, 2]
```

A value and its local index serve different purposes. In `selected`, the physical label `-3` has index `0`, and the physical label `2` has index `2`. Configurations store the label values. Index conversion is useful when an algorithm needs consecutive integers, for example to address a local operator matrix. The [layout page](state-layouts.md#values-local-indices-and-basis-numbers) develops this distinction.

Keep explicit values distinct so that each basis label has one local index. Integer labels are convenient for discrete charges, doubled spins, and occupation numbers. Arithmetic ranges can also contain floating point values, but a floating point label domain remains a finite discrete space. It does not define a continuous degree of freedom. Both constructors accept `dtype` when you need to control the stored value type.

For a floating-point range, `contains` allows for rounding when reconstructing a label. The spacing limits that allowance. For instance, a range starting at `100000.0` with step `1.0` accepts `100001.0` and rejects `100001.5`. The large starting value cannot make a midpoint part of the grid.

## Homogeneous spaces

[`HomogeneousHilbert`](../../api/public/neuralqx/hilbert/index.md#neuralqx.hilbert.HomogeneousDiscreteHilbert), also exported as [`HomogeneousDiscreteHilbert`](../../api/public/neuralqx/hilbert/index.md#neuralqx.hilbert.HomogeneousDiscreteHilbert), uses the same local declaration everywhere that degrees of freedom are enabled. By default, they live on edges, with no vertex labels.

```python
import jax
import jax.numpy as jnp
import neuralqx as nqx

graph = nqx.graph.Grid2D(2, 2)
hilbert = nqx.hilbert.HomogeneousHilbert(
    graph,
    nqx.hilbert.LocalRange(-1, 1, 3),
)
samples = hilbert.random_state(jax.random.key(1), size=8)

print(hilbert.size, hilbert.local_sizes)
print(hilbert.dimension)
print(hilbert.view(samples).edges.shape)
print(bool(jnp.all(hilbert.is_valid(samples))))
```

```text
4 (3, 3, 3, 3)
81
(8, 4)
True
```

Here homogeneous means that every enabled entity carries the same domain. It does not require a regular graph, equal vertex valences, a translation invariant network, or a spatially homogeneous physical state. Those are separate properties of the model and wavefunction.

This is the construction shown in the [edge basis diagram](index.md#from-local-spaces-to-a-graph-configuration). Each colored edge contributes one factor with basis labels $-1,0,1$. Choosing different labels on different edges does not make the space heterogeneous. Heterogeneity concerns the available local domains, rather than the values selected in one configuration.

Set `vertices=True` to place the same local degree of freedom on vertices as well as edges. Set `edges=False, vertices=True` for a model whose labels live only on vertices. At least one of the two must be enabled. When edge and vertex domains differ, use the heterogeneous construction below.

Without a constraint, a space with $N$ scalar sites and $d$ labels at each site has dimension $d^N$. Adding a [constraint](constraints.md) restricts the accepted combinations without changing the local declaration or the length of a configuration.

## Different local spaces on different edges

A heterogeneous space can still have labels only on edges. For example, suppose one edge needs a larger charge cutoff and another carries a two-state local variable. [`HeterogeneousHilbert`](../../api/public/neuralqx/hilbert/index.md#neuralqx.hilbert.HeterogeneousDiscreteHilbert) resolves the default edge domain and any individual overrides before constructing the layout.

![A square whose edges carry three distinct local domains, with matching colors identifying the domains of the four configuration entries.](../../assets/images/hilbert/heterogeneous-edges.svg)

The terracotta edge $e_0$ has five possible labels, the peach edge $e_2$ has two, and the remaining green edges have three each. Vertices still carry no degrees of freedom. The product basis has dimension $5\times3\times2\times3=90$, while one configuration still needs four scalar entries.

```python
import jax.numpy as jnp
import neuralqx as nqx

graph = nqx.graph.Grid2D(2, 2)
domains = nqx.hilbert.HeterogeneousLocalSpace(
    edge=nqx.hilbert.LocalRange(-1, 1, 3),
    edge_spaces={
        0: nqx.hilbert.LocalRange(-2, 1, 5),
        2: nqx.hilbert.ExplicitLocalSpace((0, 1)),
    },
)
hilbert = nqx.hilbert.HeterogeneousHilbert(graph, domains)
state = jnp.array([-2, 1, 1, 0])

print(hilbert.local_sizes)
print(hilbert.size, hilbert.dimension)
print(hilbert.view(state).edges.tolist())
print(bool(hilbert.is_valid(state)))
```

```text
(5, 3, 2, 3)
4 90
[-2, 1, 1, 0]
True
```

The two entries equal to `1` have different local contexts. On $e_1$, the label is chosen from $-1,0,1$. On $e_2$, it is chosen from $0,1$. The numerical value alone does not determine the domain. The Hilbert declaration supplies that information, including any physical interpretation you assign to those labels.

## Heterogeneous edge and vertex domains

[`HeterogeneousHilbert`](../../api/public/neuralqx/hilbert/index.md#neuralqx.hilbert.HeterogeneousDiscreteHilbert), also exported as [`HeterogeneousDiscreteHilbert`](../../api/public/neuralqx/hilbert/index.md#neuralqx.hilbert.HeterogeneousDiscreteHilbert), accepts a [`HeterogeneousLocalSpace`](../../api/public/neuralqx/hilbert/index.md#neuralqx.hilbert.HeterogeneousLocalSpace) declaration. Its `edge` and `vertex` arguments set the defaults for each kind of graph entity.

This example combines three charge labels on every edge with two occupation labels on every vertex:

```python
import jax
import neuralqx as nqx

graph = nqx.graph.Grid2D(2, 2)
domains = nqx.hilbert.HeterogeneousLocalSpace(
    edge=nqx.hilbert.LocalRange(-1, 1, 3),
    vertex=nqx.hilbert.ExplicitLocalSpace((0, 1)),
)
hilbert = nqx.hilbert.HeterogeneousHilbert(graph, domains)
samples = hilbert.random_state(jax.random.key(3), size=6)
view = hilbert.view(samples)

print(hilbert.local_sizes)
print(hilbert.size, hilbert.dimension)
print(view.edges.shape, view.vertices.shape)
```

```text
(3, 3, 3, 3, 2, 2, 2, 2)
8 1296
(6, 4) (6, 4)
```

The unconstrained dimension is $3^4 2^4=1296$. More generally, if scalar site $i$ has $d_i$ possible labels, the product basis has dimension

$$
\dim\mathcal H_{\mathrm{product}} = \prod_{i=0}^{N-1} d_i.
$$

Use `local_sizes` to inspect all these dimensions. A single common local dimension is not sufficient for heterogeneous spaces. The numerical array still has one common `dtype`, obtained from the local domains, even when the meanings and allowed values of its entries differ.

This construction defines the basis for a possible edge and vertex model. It does not yet impose a Gauss relation between charge and occupation, or define their interaction. Those belong to [constraints](constraints.md) and [operators](../operators/index.md).

![A square with three possible charge values on each edge and two occupation values on each vertex, mapped to an array with four edge entries followed by four vertex entries.](../../assets/images/hilbert/edge-vertex-basis.svg)

The peach vertices now contribute their own local spaces. For this example the product is

$$
\mathcal H_\Gamma
=\left(\bigotimes_{e=0}^{3}\mathcal H_e^{\mathrm{charge}}\right)
 \otimes
 \left(\bigotimes_{v=0}^{3}\mathcal H_v^{\mathrm{occupation}}\right).
$$

The configuration in the figure chooses one label in every factor. Edge charges appear first, in green, followed by the vertex occupations in peach. An occupation value of zero is a valid, stored label. It is different from a vertex with no local space, which would contribute no entry at all.

You can assemble this exact configuration from separate graph quantities:

```python
import jax.numpy as jnp

state = hilbert.flatten(
    edges=jnp.array([-1, 0, 1, -1]),
    vertices=jnp.array([0, 1, 1, 0]),
)

print(state.tolist())
print(bool(hilbert.is_valid(state)))
```

```text
[-1, 0, 1, -1, 0, 1, 1, 0]
True
```

## Override individual edges or vertices

The `edge_spaces` and `vertex_spaces` mappings override the corresponding defaults. Keys can be graph indices or canonical edge and vertex objects. Use the [graph label conventions](../graphs/labels.md) when selecting them.

```python
import jax
import jax.numpy as jnp
import neuralqx as nqx

graph = nqx.graph.Grid2D(2, 2)
domains = nqx.hilbert.HeterogeneousLocalSpace(
    edge=nqx.hilbert.LocalRange(-1, 1, 3),
    vertex=nqx.hilbert.ExplicitLocalSpace((0, 1)),
    edge_spaces={
        0: nqx.hilbert.LocalRange(-2, 1, 5),
        3: None,
    },
    vertex_spaces={
        graph.vertices[1]: nqx.hilbert.LocalRange(0, 1, 3),
        graph.vertices[3]: None,
    },
)
hilbert = nqx.hilbert.HeterogeneousHilbert(graph, domains)
samples = hilbert.random_state(jax.random.key(4), size=5)
view = hilbert.view(samples)

print(hilbert.layout.edge_widths)
print(hilbert.layout.vertex_widths)
print(hilbert.local_sizes, hilbert.dimension)
print(view.edges[3] is None)
print(bool(jnp.all(hilbert.is_valid(samples))))
```

```text
(1, 1, 1, 0)
(1, 1, 1, 0)
(5, 3, 3, 2, 3, 2) 540
True
True
```

Edge zero has a larger charge cutoff, and vertex one allows three occupation labels instead of two. Edge three and vertex three carry no labels. `None` removes the degree of freedom from the layout, not the edge or vertex from the graph. Downstream operators must support the resulting layout.

![Individual edge and vertex domain overrides shown on the square, with colors carried into the six-entry configuration array and no entries for disabled degrees of freedom.](../../assets/images/hilbert/local-overrides.svg)

The colors follow the resolved local domains after applying the overrides. The remaining green edges and peach vertices keep their defaults. The wider range on $e_0$ still needs only one scalar entry, since one label selects one of its five basis states. Likewise, the three-label domain on $v_1$ needs one entry. **Local dimension and number of components are different quantities.**

The configuration drawn above can be assembled through the tuple view. The `None` entries indicate graph entities without labels, while the actual array contains only the six enabled scalar sites:

```python
state = hilbert.flatten(
    edges=(jnp.array(-2), jnp.array(0), jnp.array(1), None),
    vertices=(jnp.array(0), jnp.array(2), jnp.array(1), None),
)

print(state.tolist())
print(bool(hilbert.is_valid(state)))
```

```text
[-2, 0, 1, 0, 2, 1]
True
```

Overrides can also change the number of components by supplying a `VectorRange`. When entities have different widths, `view.edges` or `view.vertices` becomes a tuple indexed by graph position. This preserves each entity's actual shape, including `None` for an entity without labels. The [mixed layout example](state-layouts.md#entities-with-different-widths) shows how to inspect and reconstruct such configurations.

## Several components on each entity

[`VectorRange`](../../api/public/neuralqx/hilbert/index.md#neuralqx.hilbert.VectorRange) places several independent copies of one scalar domain on an entity. For example, three charge components per edge can be declared as follows:

```python
import jax
import neuralqx as nqx

graph = nqx.graph.Grid2D(2, 2)
edge_domain = nqx.hilbert.VectorRange(
    nqx.hilbert.LocalRange(-1, 1, 3),
    components=3,
)
hilbert = nqx.hilbert.HomogeneousHilbert(graph, edge_domain)
samples = hilbert.random_state(jax.random.key(2), size=5)

print(hilbert.size, hilbert.dimension)
print(samples.shape)
print(hilbert.view(samples).edges.shape)
print(hilbert.edge_values(samples, 0).shape)
```

```text
12 531441
(5, 12)
(5, 4, 3)
(5, 3)
```

There are four graph edges but twelve scalar sites. Each edge has $3^3=27$ possible component assignments before constraints. `VectorRange` supplies that product structure, while any relation among its components must be expressed separately.

![Four graph edges each carrying three colored components, an edge-by-component view of a selected configuration, and the same values flattened into three component blocks.](../../assets/images/hilbert/edge-components.svg)

Here color distinguishes **components**, rather than different local domains. Each edge carries the same three-component product, and each scalar component has the same allowed labels $-1,0,1$. The three colored strokes belong to one graph edge. They do not add parallel edges to the graph.

For edge $e$, the local basis is labelled by a tuple $(q_e^{(0)},q_e^{(1)},q_e^{(2)})$. The diagram displays one such tuple in each row. This is the arrangement returned by `hilbert.view(state).edges` for a single configuration. You can construct precisely that configuration from its rows:

```python
import jax.numpy as jnp

edge_labels = jnp.array([
    [-1, 0, 1],
    [0, 1, -1],
    [1, -1, 0],
    [-1, 1, 0],
])
state = hilbert.flatten(edges=edge_labels)

print(state.tolist())
print(hilbert.edge_values(state, 1).tolist())
print([hilbert.layout.edge_site(1, component=c) for c in range(3)])
print(bool(hilbert.is_valid(state)))
```

```text
[-1, 0, 1, -1, 0, 1, -1, 1, 1, -1, 0, 0]
[0, 1, -1]
[1, 5, 9]
True
```

The flat array groups all component zero values first, then all component one values, and so on. `view` presents the same data with an edge axis followed by a component axis. Use these helpers instead of assuming that consecutive flat entries belong to the same edge. See [State layouts](state-layouts.md#several-components-per-edge).

The [U(1) space with `gauge_dimensions=3`](u1.md#construct-the-unconstrained-space) uses this same component layout. Its gauge group gives the labels their charge interpretation. A generic `VectorRange` declaration provides the local product without imposing those physical conventions or their gauge relations.


Once the local domains are in place, use a [constraint](constraints.md) to select the allowed combinations. For changes that require a new representation or specialised state generation, continue to the [custom Hilbert space guide](../../developers/hilbert/index.md).
