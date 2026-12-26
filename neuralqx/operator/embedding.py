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

"""Operator restrictions and residuals of zero-extended wavefunctions."""

from collections.abc import Sequence

import jax.numpy as jnp

from neuralqx.hilbert.embedding import BasisEmbedding
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field

from .abstract import AbstractOperator
from .computational import ComputationalOperator
from .discrete import DiscreteOperator
from .wrappers.squared import Squared
from .wrappers.sum_of_squares import SumOfSquares


def _source(wrapper):
    return wrapper.embedding.source


def _action(operator):
    return operator.operator if isinstance(operator, Squared) else operator


def _validate(operator, embedding):
    if not isinstance(embedding, BasisEmbedding):
        raise NeuralqxTypeError("embedding must be a BasisEmbedding.")
    if not isinstance(operator, DiscreteOperator):
        raise NeuralqxTypeError(
            "The action must be a discrete operator with matrix-row connectivity."
        )
    if operator.hilbert != embedding.target:
        raise NeuralqxValueError(
            "The action must be defined on the embedding's target Hilbert space."
        )


class EmbeddedOperator(ComputationalOperator):
    r"""Restrict a larger linear operator to $E^\dagger A E$.

    Input configurations and returned connections belong to the source
    Hilbert space. Matrix rows are evaluated in the target space and columns
    outside the embedding are removed. The original operator supplies all
    physics, including its cutoff and boundary convention.

    Squaring this restriction gives $E^\dagger A^\dagger P A E$, with
    $P=EE^\dagger$. It excludes outgoing action. Use ``FullResidual(A,
    embedding)`` for $E^\dagger A^\dagger A E$, or ``embed_operator`` to
    pull back an existing ``Squared`` objective before restricting it.
    """

    hilbert: object = field(static=True, init=False, derived=_source)
    """Source Hilbert space on which the restricted operator acts."""

    operator: DiscreteOperator
    """Linear operator evaluated in the target space."""

    embedding: BasisEmbedding
    """Identification of source configurations inside the target basis."""

    def __post_init__(self):
        """Validate the operator's domain without enumerating either basis."""
        _validate(self.operator, self.embedding)
        super().__post_init__()

    @property
    def dtype(self):
        """Matrix-element dtype of the target operator."""
        return self.operator.dtype

    @property
    def max_conn_size(self):
        """The target operator's row capacity, including masked columns."""
        return self.operator.max_conn_size

    @property
    def is_hermitian(self):
        """Restriction preserves known Hermiticity."""
        return self.operator.is_hermitian

    @property
    def is_diagonal(self):
        """Restriction preserves a known diagonal action."""
        return self.operator.is_diagonal

    @property
    def adjoint(self):
        r"""Return $E^\dagger A^\dagger E$."""
        return EmbeddedOperator(self.operator.adjoint, self.embedding)

    def residual_output_support(self):
        """Project the parent output cover back into the source basis, preserving its draw weights."""
        from .residual_proposal import EmbeddedSupport
        from .residual_proposal import OutputSupport
        from .residual_proposal import ReciprocalSupport

        p = self.operator.residual_output_support()
        if isinstance(p, ReciprocalSupport):
            return p
        return (
            EmbeddedSupport(p, self.embedding) if isinstance(p, OutputSupport) else None
        )

    def _get_conn_padded_kernel(self, state):
        """Return one restricted matrix row."""
        x, m = self._get_conn_padded_batch_kernel(state[None])
        return x[0], m[0]

    def _get_conn_padded_batch_kernel(self, states):
        """Map rows to the target, then mask columns outside the source image."""
        targets, mels = self.operator.get_conn_padded(
            self.embedding.embed(states), use_streaming=False
        )
        projected, valid = self.embedding.project(targets)
        mels = jnp.where(valid, mels, 0)
        return jnp.where((mels != 0)[..., None], projected, states[:, None]), mels

    def get_conn_compact(self, states):
        """Retain a parent's compact connection path when one is available."""
        compact = getattr(self.operator, "get_conn_compact", None)
        packed = None if compact is None else compact(self.embedding.embed(states))
        if packed is None:
            return None
        targets, mels, owners = packed
        projected, valid = self.embedding.project(targets)
        mels = jnp.where(valid, mels, 0)
        return jnp.where((mels != 0)[:, None], projected, states[owners]), mels, owners


class FullResidual(AbstractOperator):
    r"""Measure the squared norm of an operator acting on a zero-extended state.

    Let $E$ inject the source basis into a target Hilbert space and let $A$
    act there. For source amplitudes $\psi$, the full expectation is
    $\|AE\psi\|^2/\|\psi\|^2$. The coherent sum over inputs is taken before
    squaring at each output. An output with zero wavefunction amplitude can
    therefore contribute to the residual.

    Args:
        operator: Target-space action $A$, or `Squared(A)`. Both give the
            same residual. Passing `Squared(H.adjoint)` measures the
            ordering $H H^\dagger$.
        embedding: Basis injection $E$. Use `BasisEmbedding(h, h)` when the
            state and operator use the same basis.
        part: Select all outputs with `"all"`, outputs in the image of $E$
            with `"retained"`, or its complement with `"outgoing"`. The
            last two contributions add to the full expectation.
        n_probes: Number of output draws per sampled source ket, with
            replacement. The default is one. Increasing this reduces the
            noise from selecting outputs. `None` sums a complete cover and
            still uses the supplied source samples. An opaque action needs
            an explicit cover for this option unless its reverse-row capacity
            already covers the entire ambient domain.
        connection_chunk_size: Maximum number of source rows prepared in a
            block. The automatic setting bounds work using the row width and
            available execution path. The model's evaluation chunk size is
            set separately on the variational state.
        output_proposal: Optional `OutputSupport`, `ReciprocalSupport` or
            `DefensiveProposal`. By default the action supplies its coverage
            rule. An action without one uses a defensive mixture.

    On a structural or defensive draw, all contributions for the chosen
    output $y$ come from the physical row $A[y,:]$. Its coherent square is
    shared among source occurrences in proportion to
    $|A[y,E(x)]\psi(x)|^2$. Shares sum to one wherever the row has nonzero
    mass. The inverse proposal probability recovers the sum over outputs.
    A certified reciprocal action can instead use its adjoint connectivity
    directly. Neither path requires a finite basis matrix.

    Values and gradients are available through the usual variational state
    methods. Source and auxiliary draws are held fixed while differentiating
    the normalized estimator. Fixed matrix elements are assumed.

    Examples:
        ```python
        embedding = nqx.hilbert.BasisEmbedding(state.hilbert, state.hilbert)
        objective = nqx.operator.FullResidual(action, embedding, n_probes=2)
        estimate, gradient = state.expect_and_grad(objective)
        ```
    """

    hilbert: object = field(static=True, init=False, derived=_source)
    """Source space in which the variational state and optimizer live."""

    operator: DiscreteOperator = field(converter=_action)
    """Target-space action, with one outer Squared marker removed if present."""

    embedding: BasisEmbedding
    """Isometric basis injection used to extend the state by zero."""

    part: str = field(static=True, default="all")
    """Output region: 'all', 'retained', or 'outgoing'."""

    n_probes: int | None = field(static=True, default=1)
    """Output draws per source sample, or None to sum all reachable outputs."""

    connection_chunk_size: int | None = field(static=True, default=None)
    """Source rows per preparation block, or a device-aware automatic bound.

    Automatic compact preparation uses larger CPU blocks when the declared
    connection width permits them. Covered accelerator plans start with up to
    128 source rows and reduce the block size for wide connections. This
    controls operator work independently of the model's evaluation chunk size.
    """

    output_proposal: object = field(default=None)
    """Override the action's output rule. The default binds its rule when the residual is built."""

    _bound_proposal: object = field(init=False, default=None, repr=False)

    @property
    def resolved_output_proposal(self):
        """Return the proposal bound to the current action and embedding, including automatic choices."""
        return (
            self.output_proposal
            if self._bound_proposal is None
            else self._bound_proposal
        )

    def replace(self, **updates):
        """Construct a residual with updated options and resolve its output coverage again.

        Supply constructor fields as keyword arguments. Replacing the action
        or probe budget can select a different output rule. For example,
        `objective.replace(n_probes=4)` keeps the embedding and output region.
        """
        constructor = {
            name: getattr(self, name)
            for name, spec in type(self).__struct_fields__.items()
            if spec.init
        }
        if unknown := updates.keys() - constructor.keys():
            raise NeuralqxTypeError(
                f"Only constructor fields can be replaced: {sorted(unknown)}"
            )
        return type(self)(**(constructor | updates))

    def __post_init__(self):
        """Bind the auxiliary output proposal without enumerating the Hilbert space."""
        _validate(self.operator, self.embedding)
        if self.part not in ("all", "retained", "outgoing"):
            raise NeuralqxValueError("part must be 'all', 'retained', or 'outgoing'.")
        if self.n_probes is not None and (
            type(self.n_probes) is not int or self.n_probes < 1
        ):
            raise NeuralqxValueError("n_probes must be a positive integer or None.")
        if self.connection_chunk_size is not None and (
            type(self.connection_chunk_size) is not int
            or self.connection_chunk_size < 1
        ):
            raise NeuralqxValueError(
                "connection_chunk_size must be a positive integer or None."
            )
        from .residual_proposal import DefensiveProposal
        from .residual_proposal import OutputSupport
        from .residual_proposal import ReciprocalSupport
        from .residual_proposal import SiteSupport
        from .residual_proposal import _BoundMixture

        p = self.output_proposal
        if p is None:
            p = self.operator.residual_output_support()
        if (
            p is None
            and self.part == "outgoing"
            and self.embedding.encode is None
            and self.embedding.source == self.embedding.target
        ):
            from .residual_proposal import DiagonalSupport

            p = DiagonalSupport()
        if p is None:
            p = DefensiveProposal()
        if isinstance(p, DefensiveProposal):
            reverse = None
            if p.fraction < 1:
                try:
                    reverse = self.operator.adjoint
                except NotImplementedError:
                    pass
                if reverse is not None:
                    _validate(reverse, self.embedding)
            if self.n_probes is None:
                dim = self.embedding.target.unconstrained_dimension
                if reverse is None or dim > reverse.max_conn_size:
                    raise NeuralqxValueError(
                        "Exhaustive FullResidual needs a complete output cover. Supply an "
                        "OutputSupport, certify reciprocal numerical support, or use finite n_probes."
                    )
                p = SiteSupport(
                    self.embedding.target, (tuple(range(self.embedding.target.size)),)
                )
            else:
                p = _BoundMixture(self.embedding.target, reverse, p.fraction)
        elif isinstance(p, ReciprocalSupport):
            _validate(self.operator.adjoint, self.embedding)
        elif not isinstance(p, (OutputSupport, _BoundMixture)):
            raise NeuralqxTypeError(
                "output_proposal must describe structural, reciprocal or defensive coverage."
            )
        if isinstance(p, OutputSupport):
            if self.n_probes is None and p.capacity > 2**31 - 1:
                raise NeuralqxValueError(
                    "The exhaustive candidate count exceeds int32 indexing. Use finite n_probes."
                )
            if (
                self.output_proposal is None
                and self.n_probes is not None
                and type(p).draw is OutputSupport.draw
            ):
                # The generic row adapter must materialize its stencil even for one draw.
                # A product proposal covers arbitrarily wide custom or composed stencils.
                row_bytes = p.capacity * (
                    self.embedding.target.size
                    * jnp.dtype(self.embedding.target.dtype).itemsize
                    + 8
                )
                if row_bytes > 32 * 1024**2:
                    p = SiteSupport(
                        self.embedding.target,
                        (tuple(range(self.embedding.target.size)),),
                    )
        if getattr(p, "hilbert", self.embedding.target) != self.embedding.target:
            raise NeuralqxValueError(
                "The output proposal must use the action's target Hilbert space."
            )
        object.__setattr__(
            self, "_bound_proposal", None if p is self.output_proposal else p
        )
        super().__post_init__()

    @property
    def dtype(self):
        """Real dtype of this nonnegative quadratic objective."""
        return jnp.empty((), self.operator.dtype).real.dtype

    @property
    def is_hermitian(self):
        """Every projected action norm is a Hermitian quadratic form."""
        return True

    @property
    def adjoint(self):
        """Return this positive, self-adjoint objective."""
        return self


def embed_operator(operator, embedding, **residual_options):
    r"""Pull an operator or quadratic objective back through a basis embedding.

    Pass the target-space objective itself. For ``Q = Squared(A)``, the
    result represents $E^\dagger Q E=E^\dagger A^\dagger A E$, including
    the action that leaves the source space. The recorded factor $A$ permits
    an efficient norm estimator without expanding $Q$ or squaring it again.
    A ``SumOfSquares`` or explicit sequence is mapped term by term, preserving
    separate local squares. In particular, a target objective built from
    ``Squared(H.adjoint)`` retains the ordering $H H^\dagger$.

    Ordinary linear operators are restricted as $E^\dagger A E$. Options
    such as ``n_probes`` apply to quadratic markers. The returned objective
    already includes both retained and outgoing contributions and can be
    passed directly to ``state.expect`` or the VMC driver.

    Example:
        ``full = embed_operator(large_quadratic, embedding, n_probes=2)``
    """
    if "part" in residual_options:
        raise NeuralqxTypeError(
            "embed_operator includes the full objective. Use outgoing_residual for leakage."
        )
    if isinstance(operator, SumOfSquares) or isinstance(operator, (tuple, list)):
        return tuple(
            embed_operator(op, embedding, **residual_options) for op in operator
        )
    if isinstance(operator, Squared):
        if (
            isinstance(operator.operator, DiscreteOperator)
            and operator.operator.is_diagonal
        ):
            # Diagonal action has no outgoing component or nodal contribution.
            # Preserve the ordinary one-row estimator for this exact case.
            if residual_options:
                FullResidual(operator, embedding, **residual_options)
            return Squared(EmbeddedOperator(operator.operator, embedding))
        return FullResidual(operator, embedding, **residual_options)
    if residual_options:
        raise NeuralqxTypeError(
            "Residual options require a Squared objective or a sum of squares."
        )
    return EmbeddedOperator(operator, embedding)


def outgoing_residual(operator, embedding, **options):
    r"""Extract the outgoing contribution of a target-space quadratic objective.

    For ``Q = Squared(A)``, this represents
    $E^\dagger A^\dagger(I-EE^\dagger)AE$. Its expectation is the part of
    $\langle E\psi|Q|E\psi\rangle/\|\psi\|^2$ contributed by outputs of
    $A$ outside the source image. For ``Squared(H.adjoint)``, those outputs
    belong to $H^\dagger E\psi$. The squared objective is not treated as a
    new linear action to be squared again.

    ``SumOfSquares`` and explicit sequences retain separate residual terms.
    Every term must retain its ``Squared`` marker. An expanded quadratic
    matrix has lost its factorization and is rejected. For a bare linear
    action use ``FullResidual(A, embedding, part='outgoing')`` explicitly.

    This contribution may be measured independently or combined with a
    retained objective. Adding it to ``embed_operator(Q, embedding)`` would
    count outgoing action a second time.

    Example:
        ``leakage = outgoing_residual(large_quadratic, embedding, n_probes=2)``
    """
    if isinstance(operator, SumOfSquares) or isinstance(operator, (tuple, list)):
        return tuple(outgoing_residual(op, embedding, **options) for op in operator)
    if not isinstance(operator, Squared):
        raise NeuralqxTypeError(
            "outgoing_residual requires a Squared objective or a sum of squared objectives. "
            "Keep the original factorization. For a linear action A use "
            "FullResidual(A, embedding, part='outgoing')."
        )
    return FullResidual(operator, embedding, part="outgoing", **options)


def contains_residual(operator):
    """Recognize auxiliary-output estimators inside supported objective trees."""
    from .wrappers.cost import PenaltyCost

    if isinstance(operator, FullResidual):
        return True
    if isinstance(operator, PenaltyCost):
        return contains_residual(operator.cost_operator)
    if isinstance(operator, SumOfSquares) or (
        isinstance(operator, Sequence)
        and not isinstance(operator, (str, bytes, AbstractOperator))
    ):
        return any(contains_residual(op) for op in operator)
    return False


__all__ = ["EmbeddedOperator", "FullResidual", "embed_operator", "outgoing_residual"]
