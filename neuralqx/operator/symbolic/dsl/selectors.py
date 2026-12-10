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


"""
Symbolic selector helpers for the declarative symbolic operator DSL.

Selectors are lightweight immutable facades used at build time to construct
IR symbol references pointing to site quantum numbers, site indices, and
free named parameters.
"""

from __future__ import annotations

from typing import Any

from neuralqx.operator.symbolic._sites import SiteAddress
from neuralqx.operator.symbolic._sites import StaticSite
from neuralqx.operator.symbolic._sites import static_address
from neuralqx.operator.symbolic.ir.expressions import AmplitudeExpr
from neuralqx.utils.errors import NeuralqxValueError

_UNSET_SYMBOL_DEFAULT = object()


class SiteSelector:
    """
    Symbolic selector for an iterator label or a fixed Hilbert space site.

    SiteSelector is created by :func:`site` and used inside DSL predicates,
    amplitude rules, and update programs.  Attribute access on a selector
    returns symbolic :class:`~neuralqx.operator.symbolic.ir.AmplitudeExpr`
    nodes that are resolved by the compiler at lowering time.

    Args:
        label: Bound label, flat index, graph edge, vertex or layout coordinate.
        component: Scalar component of an edge or vertex, or the channel at a
            spin network vertex. Graph entities default to component zero.
    """

    __slots__ = ("_label", "_namespace")

    def __init__(
        self, label: str | StaticSite, namespace: str = "site", *, component: int = 0
    ) -> None:
        if isinstance(label, str):
            normalized = label.strip()
            if not normalized:
                raise NeuralqxValueError(
                    "SiteSelector label must be a non-empty string."
                )
            if component:
                raise NeuralqxValueError(
                    "Select the component on the graph entity in the iterator domain."
                )
            self._label = normalized
        else:
            self._label = static_address(label, component)
        ns = str(namespace).strip()
        if not ns:
            raise NeuralqxValueError(
                "SiteSelector namespace must be a non-empty string."
            )
        self._namespace = ns

    @property
    def label(self) -> str | StaticSite:
        """Return the original iterator name or fixed site."""
        return (
            self._label.entity if isinstance(self._label, SiteAddress) else self._label
        )

    def _fixed_address(self) -> int | SiteAddress:
        if isinstance(self._label, str):
            raise NeuralqxValueError(
                f"Iterator label {self._label!r} is not a fixed site."
            )
        return self._label

    @property
    def namespace(self) -> str:
        """Returns selector namespace."""
        return self._namespace

    @property
    def value(self) -> AmplitudeExpr:
        """Returns symbolic expression for the quantum number at this site."""
        return self.attr("value")

    @property
    def index(self) -> AmplitudeExpr:
        """Returns symbolic expression for the integer index of this site."""
        return self.attr("index")

    def as_site_ref(self) -> AmplitudeExpr:
        """
        Returns the site-index expression used in update op site parameters.

        Important:
            Update-program site refs must always resolve against the source-site
            namespace, even if this selector is an emitted-state selector.
        """
        if isinstance(self._label, str):
            return AmplitudeExpr.symbol(f"site:{self._label}:index")
        return self.index

    def attr(self, name: str) -> AmplitudeExpr:
        """
        Returns a symbolic expression for an arbitrary site attribute.

        Args:
            name: Attribute field name.

        Returns:
            Symbolic amplitude expression.
        """
        normalized = str(name).strip()
        if not normalized:
            raise NeuralqxValueError("SiteSelector attribute name must be non-empty.")
        if isinstance(self._label, str):
            return AmplitudeExpr.symbol(f"{self._namespace}:{self._label}:{normalized}")
        if normalized == "index":
            return AmplitudeExpr(op="const", args=(self._label,))
        if normalized == "value" and self._namespace in ("site", "emit"):
            op = "static_index" if self._namespace == "site" else "static_emitted_index"
            return AmplitudeExpr(op=op, args=(self._label,))
        raise NeuralqxValueError(
            f"Unknown fixed site field {self._namespace}:{normalized}."
        )

    def abs(self) -> AmplitudeExpr:
        """Returns ``|x[i]|`` as an amplitude expression."""
        return AmplitudeExpr.abs_(self.value)

    def __lt__(self, other: Any) -> Any:
        from neuralqx.operator.symbolic.ir.predicates import PredicateExpr

        return PredicateExpr.lt(self.value, other)

    def __le__(self, other: Any) -> Any:
        from neuralqx.operator.symbolic.ir.predicates import PredicateExpr

        return PredicateExpr.le(self.value, other)

    def __gt__(self, other: Any) -> Any:
        from neuralqx.operator.symbolic.ir.predicates import PredicateExpr

        return PredicateExpr.gt(self.value, other)

    def __ge__(self, other: Any) -> Any:
        from neuralqx.operator.symbolic.ir.predicates import PredicateExpr

        return PredicateExpr.ge(self.value, other)

    def __eq__(self, other: Any) -> Any:  # type: ignore[override]
        from neuralqx.operator.symbolic.ir.predicates import PredicateExpr

        return PredicateExpr.eq(self.value, other)

    def __ne__(self, other: Any) -> Any:  # type: ignore[override]
        from neuralqx.operator.symbolic.ir.predicates import PredicateExpr

        return PredicateExpr.ne(self.value, other)

    def __getattr__(self, name: str) -> AmplitudeExpr:
        """Delegates unknown attribute access to :meth:`attr`."""
        return self.attr(name)

    def __repr__(self) -> str:
        return f"SiteSelector(label={self._label!r}, namespace={self._namespace!r})"


#
#
#   Public factory functions


def site(label: str | StaticSite, *, component: int = 0) -> SiteSelector:
    """
    Returns a symbolic site selector.

    Args:
        label: Bound iterator label, flat site index, graph entity or layout coordinate.
        component: Component of a graph edge or vertex, starting at zero.

    Returns:
        Site selector handle.

    Example:
        >>> from neuralqx.operator.symbolic.dsl import site
        >>> s = site("i")
        >>> print(s.value)  # AmplitudeExpr, x[i]
        x[i]
        >>> print(s.index)  # AmplitudeExpr, i (float)
        i
        >>> print(s.value < 3)  # PredicateExpr, x[i] < 3
        (x[i] < 3)
        >>> print(s.value + 1)  # AmplitudeExpr, x[i] + 1
        (x[i] + 1)
    """
    return SiteSelector(label, namespace="site", component=component)


def emitted(label: str | StaticSite, *, component: int = 0) -> SiteSelector:
    """
    Read a bound label or fixed site from the completed target configuration.
    For a graph edge or vertex, ``component`` selects its scalar coordinate.

    Example:
        >>> from neuralqx.operator.symbolic.dsl import emitted
        >>> e = emitted("i")
        >>> print(e.value)  # AmplitudeExpr, x'[i]
        x'[i]
        >>> print(e.index)  # AmplitudeExpr, i
        i
    """
    return SiteSelector(label, namespace="emit", component=component)


def symbol(
    name: str,
    *,
    default: Any = _UNSET_SYMBOL_DEFAULT,
    doc: str = "",
    dtype: Any | None = None,
) -> AmplitudeExpr:
    """
    Returns a free symbolic amplitude expression by name.

    Free symbols are not bound to any site iterator. They can optionally
    declare a default value and documentation. When a default is provided,
    compiled operators can evaluate without external symbol bindings.

    Args:
        name: Symbol name.
        default: Optional default value.
        doc: Optional symbol documentation string.
        dtype: Optional NumPy-compatible dtype declaration. If not provided and
            ``default`` is supplied, dtype is inferred from ``default``.

    Returns:
        Symbolic amplitude expression.
    """
    if default is not _UNSET_SYMBOL_DEFAULT:
        return AmplitudeExpr.symbol(name, default=default, doc=doc, dtype=dtype)
    return AmplitudeExpr.symbol(name, doc=doc, dtype=dtype)


def _fixed_address(
    ref: StaticSite | SiteSelector, component: int = 0, *, allow_negative: bool = False
) -> int | SiteAddress:
    if isinstance(ref, SiteSelector):
        if component:
            raise NeuralqxValueError(
                "Select the component once, on the graph edge or vertex."
            )
        return ref._fixed_address()
    return static_address(ref, component, allow_negative=allow_negative)


def source_index(
    flat_index: StaticSite | SiteSelector, *, component: int = 0
) -> AmplitudeExpr:
    """
    Returns a static source-configuration read ``x[flat_index]``.

    This is a user-facing alias for
    :meth:`neuralqx.operator.symbolic.ir.expressions.AmplitudeExpr.static_index`.

    Args:
        flat_index: Flat index, graph entity or layout coordinate.
        component: Scalar component of a graph edge or vertex.

    Returns:
        Static-index amplitude expression.
    """
    return AmplitudeExpr(
        op="static_index", args=(_fixed_address(flat_index, component),)
    )


def target_index(
    flat_index: StaticSite | SiteSelector, *, component: int = 0
) -> AmplitudeExpr:
    """
    Returns a static emitted/target-configuration read ``x'[flat_index]``.

    This is a user-facing alias for
    :meth:`neuralqx.operator.symbolic.ir.expressions.AmplitudeExpr.static_emitted_index`.

    Args:
        flat_index: Flat index, graph entity or layout coordinate.
        component: Scalar component of a graph edge or vertex.

    Returns:
        Static-emitted-index amplitude expression.
    """
    return AmplitudeExpr(
        op="static_emitted_index", args=(_fixed_address(flat_index, component),)
    )


__all__ = [
    "SiteSelector",
    "emitted",
    "site",
    "source_index",
    "symbol",
    "target_index",
]
