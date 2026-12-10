# Copyright (c) 2026 The neuraLQX and nkDSL Authors - All rights reserved.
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


"""Build-time expression context for symbolic operator DSL callbacks."""

from __future__ import annotations

from typing import Any

from neuralqx.hilbert import DiscreteHilbertSpace
from neuralqx.hilbert.layout import GraphHilbertLayout
from neuralqx.operator.symbolic._sites import StaticSite
from neuralqx.operator.symbolic._sites import graph_entity
from neuralqx.operator.symbolic.dsl.selectors import SiteSelector
from neuralqx.operator.symbolic.dsl.selectors import emitted
from neuralqx.operator.symbolic.dsl.selectors import site
from neuralqx.operator.symbolic.dsl.selectors import source_index
from neuralqx.operator.symbolic.dsl.selectors import symbol
from neuralqx.operator.symbolic.dsl.selectors import target_index
from neuralqx.operator.symbolic.ir.expressions import AmplitudeExpr
from neuralqx.operator.symbolic.ir.expressions import coerce_amplitude_expr
from neuralqx.operator.symbolic.ir.predicates import PredicateExpr
from neuralqx.operator.symbolic.ir.predicates import coerce_predicate_expr
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.typing import Edge
from neuralqx.utils.typing import EdgeLike

_UNSET_SYMBOL_DEFAULT = object()


def _gauge_offset(edge: int, copy: int, stride: int | None) -> int:
    if stride is None:
        raise NeuralqxValueError("An integer edge index requires n_edges_per_copy.")
    return int(copy) * int(stride) + int(edge)


class ExpressionContext:
    """
    Utility context passed to DSL callables at build time.

    This context only builds IR expression nodes and never captures Python-runtime callbacks.

    Example:
        >>> def my_amplitude(ctx):
        ...     i = ctx.site("i")
        ...     return ctx.sqrt(i.value + 1)
    """

    __slots__ = ("_hilbert",)

    def __init__(self, hilbert: DiscreteHilbertSpace | None = None) -> None:
        """Use the supplied layout to infer native edge components in this context."""
        self._hilbert = hilbert

    def const(self, value: complex | float | int) -> AmplitudeExpr:
        """Returns a constant amplitude expression."""
        return AmplitudeExpr.constant(value)

    def symbol(
        self,
        name: str,
        *,
        default: Any = _UNSET_SYMBOL_DEFAULT,
        doc: str = "",
        dtype: Any | None = None,
    ) -> AmplitudeExpr:
        """Returns a free symbolic amplitude expression.

        Args:
            name: Symbol name.
            default: Optional default value.
            doc: Optional symbol documentation string.
            dtype: Optional NumPy-compatible symbol dtype declaration.
        """
        if default is not _UNSET_SYMBOL_DEFAULT:
            return symbol(name, default=default, doc=doc, dtype=dtype)
        return symbol(name, doc=doc, dtype=dtype)

    def sqrt(self, operand: Any) -> AmplitudeExpr:
        """Returns a square-root amplitude expression."""
        return AmplitudeExpr.sqrt(operand)

    def conj(self, operand: Any) -> AmplitudeExpr:
        """Returns a complex-conjugate amplitude expression."""
        return AmplitudeExpr.conj(operand)

    def neg(self, operand: Any) -> AmplitudeExpr:
        """Returns a negated amplitude expression."""
        return AmplitudeExpr.neg(operand)

    def site(self, label: str | StaticSite, *, component: int = 0) -> SiteSelector:
        """Select an iterator label or a fixed graph or layout site in the source."""
        return site(label, component=component)

    def emitted(self, label: str | StaticSite, *, component: int = 0) -> SiteSelector:
        """Select an iterator label or a fixed graph or layout site in the target."""
        return emitted(label, component=component)

    def source_index(
        self, flat_index: StaticSite | SiteSelector, *, component: int = 0
    ) -> AmplitudeExpr:
        """
        Returns a static source-configuration read ``x[flat_index]``.

        Args:
            flat_index: Flat index, graph entity or layout coordinate.
            component: Scalar component of a graph edge or vertex.

        Returns:
            Static-index amplitude expression.
        """
        return source_index(flat_index, component=component)

    def target_index(
        self, flat_index: StaticSite | SiteSelector, *, component: int = 0
    ) -> AmplitudeExpr:
        """
        Returns a static emitted/target-configuration read ``x'[flat_index]``.

        Args:
            flat_index: Flat index, graph entity or layout coordinate.
            component: Scalar component of a graph edge or vertex.

        Returns:
            Static-emitted-index amplitude expression.
        """
        return target_index(flat_index, component=component)

    def all_of(self, *operands: Any) -> PredicateExpr:
        """Builds logical conjunction over provided predicate values."""
        return PredicateExpr.and_(*operands)

    def any_of(self, *operands: Any) -> PredicateExpr:
        """Builds logical disjunction over provided predicate values."""
        return PredicateExpr.or_(*operands)

    def not_(self, operand: Any) -> PredicateExpr:
        """Builds logical negation over one predicate value."""
        return PredicateExpr.not_(operand)

    def eq(self, left: Any, right: Any) -> PredicateExpr:
        """Builds equality predicate expression."""
        return PredicateExpr.eq(left, right)

    def ne(self, left: Any, right: Any) -> PredicateExpr:
        """Builds inequality predicate expression."""
        return PredicateExpr.ne(left, right)

    def lt(self, left: Any, right: Any) -> PredicateExpr:
        """Builds strict-less-than predicate expression."""
        return PredicateExpr.lt(left, right)

    def le(self, left: Any, right: Any) -> PredicateExpr:
        """Builds less-than-or-equal predicate expression."""
        return PredicateExpr.le(left, right)

    def gt(self, left: Any, right: Any) -> PredicateExpr:
        """Builds strict-greater-than predicate expression."""
        return PredicateExpr.gt(left, right)

    def ge(self, left: Any, right: Any) -> PredicateExpr:
        """Builds greater-than-or-equal predicate expression."""
        return PredicateExpr.ge(left, right)

    def coerce_amplitude(self, value: Any) -> AmplitudeExpr:
        """Coerces one value into an amplitude expression."""
        return coerce_amplitude_expr(value)

    def coerce_predicate(self, value: Any) -> PredicateExpr:
        """Coerces one value into a predicate expression."""
        return coerce_predicate_expr(value)

    def pow(self, base: Any, exponent: Any) -> AmplitudeExpr:
        """Returns a power expression ``base ** exponent``."""
        return AmplitudeExpr.pow(base, exponent)

    def abs_(self, operand: Any) -> AmplitudeExpr:
        """Returns an absolute-value expression ``|operand|``."""
        return AmplitudeExpr.abs_(operand)

    def wrap_mod(self, operand: Any) -> AmplitudeExpr:
        """Returns a Hilbert-aware modulo-wrapped amplitude expression."""
        return AmplitudeExpr.wrap_mod(operand)

    def sq_norm(self, *components: Any) -> AmplitudeExpr:
        """
        Returns the squared L2 norm of *components*: ``c0² + c1² + ...``.

        Each component is coerced to an :class:`AmplitudeExpr` before squaring.
        Equivalent to ``sum(c * c for c in components)``.

        Args:
            *components: Two or more amplitude expressions (or coercible values).

        Returns:
            Amplitude expression for the squared norm.
        """
        if not components:
            raise NeuralqxValueError("sq_norm requires at least one component.")
        exprs = [coerce_amplitude_expr(c) for c in components]
        result = AmplitudeExpr.mul(exprs[0], exprs[0])
        for e in exprs[1:]:
            result = AmplitudeExpr.add(result, AmplitudeExpr.mul(e, e))
        return result

    def norm2(self, *components: Any) -> AmplitudeExpr:
        """
        Returns the L2 norm of *components*: ``sqrt(c0² + c1² + ...)``.

        Args:
            *components: Two or more amplitude expressions (or coercible values).

        Returns:
            Amplitude expression for the Euclidean norm.
        """
        return AmplitudeExpr.sqrt(self.sq_norm(*components))

    def _edge_reference(self, edge: int | EdgeLike, stride: int | None) -> int | Edge:
        entity = graph_entity(edge)
        if isinstance(entity, Edge):
            return entity
        if stride is None and self._hilbert is not None:
            return self._hilbert.graph.index_to_edge(entity)
        return entity

    def edge_value(
        self,
        edge_idx: int | EdgeLike,
        gauge_copy: int = 0,
        n_edges_per_copy: int | None = None,
    ) -> AmplitudeExpr:
        """Read one charge component from the source.

        A graph edge uses the Hilbert space layout. An integer edge index
        uses the bound graph or the supplied stride of regular gauge copies.
        """
        edge_idx = self._edge_reference(edge_idx, n_edges_per_copy)
        if isinstance(edge_idx, Edge):
            return source_index(edge_idx, component=gauge_copy)
        return source_index(_gauge_offset(edge_idx, gauge_copy, n_edges_per_copy))

    def emitted_edge_value(
        self,
        edge_idx: int | EdgeLike,
        gauge_copy: int = 0,
        n_edges_per_copy: int | None = None,
    ) -> AmplitudeExpr:
        """Read one charge component from the emitted configuration."""
        edge_idx = self._edge_reference(edge_idx, n_edges_per_copy)
        if isinstance(edge_idx, Edge):
            return target_index(edge_idx, component=gauge_copy)
        return target_index(_gauge_offset(edge_idx, gauge_copy, n_edges_per_copy))

    def edge_components(
        self,
        edge_idx: int | EdgeLike,
        n_edges_per_copy: int | None = None,
        gauge_dim: int | None = None,
    ) -> list[AmplitudeExpr]:
        """
        Returns all *gauge_dim* charge components for one edge.

        For a U(1)^G Hilbert space with G gauge copies, returns the list
        ``[x[0*E + e], x[1*E + e], …, x[(G-1)*E + e]]``.

        Args:
            edge_idx: Graph edge or zero-based edge index.
            n_edges_per_copy: Stride for an integer edge index. A native edge uses the layout.
            gauge_dim: Number of components. A bound context infers this from a native edge.
                The integer-stride form defaults to three.

        Returns:
            List of G static-index amplitude expressions.
        """
        edge = self._edge_reference(edge_idx, n_edges_per_copy)
        if gauge_dim is None:
            if isinstance(edge, Edge):
                if self._hilbert is None:
                    raise NeuralqxValueError(
                        "Supply gauge_dim or use ExpressionContext(hilbert) for a native edge."
                    )
                layout = self._hilbert.layout
                index = self._hilbert.graph.edge_to_index(edge)
                gauge_dim = (
                    layout.edge_widths[index]
                    if isinstance(layout, GraphHilbertLayout)
                    else 1
                )
            else:
                gauge_dim = 3
        return [self.edge_value(edge, g, n_edges_per_copy) for g in range(gauge_dim)]

    def edge_sq_norm(
        self,
        edge_idx: int | EdgeLike,
        n_edges_per_copy: int | None = None,
        gauge_dim: int | None = None,
    ) -> AmplitudeExpr:
        """
        Returns the squared L2 norm of the charge vector at *edge_idx*.

        Equivalent to ``sq_norm(*edge_components(edge_idx, ...))``.
        """
        return self.sq_norm(
            *self.edge_components(edge_idx, n_edges_per_copy, gauge_dim)
        )

    def edge_norm(
        self,
        edge_idx: int | EdgeLike,
        n_edges_per_copy: int | None = None,
        gauge_dim: int | None = None,
    ) -> AmplitudeExpr:
        """
        Returns the L2 norm of the charge vector at *edge_idx*.

        Equivalent to ``norm2(*edge_components(edge_idx, ...))``.
        """
        return self.norm2(*self.edge_components(edge_idx, n_edges_per_copy, gauge_dim))


__all__ = ["ExpressionContext"]
