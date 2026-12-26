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


"""3+1 Euclidean SU(2) model with the common LQX operator interface."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from neuralqx.hilbert.su2 import SU2PeterWeylHilbert
from neuralqx.lqx.base import LQXModel
from neuralqx.operator import SumOperator
from neuralqx.operator.prebuilt import su2
from neuralqx.operator.prebuilt.su2._tables import real_positive
from neuralqx.operator.prebuilt.su2._tables import require_su2
from neuralqx.operator.prebuilt.su2._volume_compile import VolumeEvaluation
from neuralqx.operator.prebuilt.wcl import IdentityOperator
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError


class LqxSU2(LQXModel):
    r"""SU(2) geometric operators and Euclidean constraints on a fixed embedded graph.

    The default Euclidean component is the linear sum $H_E=\sum_v H_v^E$ of
    the fixed-graph Thiemann vertex constraints. No Lorentzian correction is
    supplied, so `constraint` defaults to this sum. The quadratic property
    gives $\sum_v H_v^E (H_v^E)^\dagger$, with each vertex squared separately.
    `thiemann_quadratic_constraint` provides the corresponding local products
    $H_v^E(H_v^E)^\dagger$ as a list for the expectation engine.

    The flux scale is $8\pi|\gamma|\ell_P^2$, or one in dimensionless units.
    Area contributions scale linearly with it and vertex volumes scale as its
    three-halves power. Area and volume construction require an explicit
    surface or vertex. Wilson-loop holonomies require an explicit loop.
    A mass operator is not supplied. The separate `curvature_constraint`
    property supplies the average fundamental Wilson-loop flatness objective.

    The Euclidean term can be constructed for any Immirzi parameter encoded in
    the scales. It is the full Euclidean-gravity scalar constraint only at
    $\gamma=\pm1$. The vertex operator documents the fixed-graph regulator,
    its normalization, and how the mathematical adjoint is evaluated.

    Args:
        hilbert (GaugeInvariantSU2Hilbert): Gauge invariant spin network Hilbert space.
        graph (AbstractGraph | None): Optional graph, identical to `hilbert.graph`.
        flux_scale (float): Positive flux unit shared by area and volume operators.
        hamiltonian_prefactor (complex): Overall vertex-constraint coefficient.
        lapses (dict | None): Optional lapse values keyed by vertex or vertex position.
        budget (CompilationBudget | None): Bounds on precomputed operator data.
        volume_method (str): Volume evaluation method, auto, spectral, or srq.
        spectral_max_dimension (int): Largest local dimension for automatic spectral evaluation.
        srq_order (int): Quadrature order for sparse square-root evaluation.
        srq_step (float): Quadrature spacing for sparse square-root evaluation.
        srq_solve_rtol (float): Relative tolerance for shifted linear solves.
        srq_maxiter (int): Maximum iterations per shifted solve.
        hamiltonian_backend (str): Auto, sector, or table evaluation of vertex constraints.
    """

    model_name = "(3+1)-Euclidean SU(2) LQG"
    """Name of the fixed-graph Euclidean SU(2) model."""

    flux_scale: float
    r"""Positive flux unit $8\pi|\gamma|\ell_P^2$ shared by geometric operators."""

    hamiltonian_prefactor: complex
    """Overall coefficient multiplying every Euclidean vertex constraint."""

    lapses: dict[Any, float]
    """Optional vertex or vertex-position lapse values used when apply_lapse is true."""

    budget: su2.CompilationBudget
    """Resource limits passed to compiled geometric and constraint operators."""

    volume_evaluation: VolumeEvaluation
    """Shared spectral or sparse square-root configuration for vertex volumes."""

    hamiltonian_backend: str
    """Auto, sector, or table backend used to construct Euclidean constraints."""

    def __init__(
        self,
        hilbert,
        graph=None,
        *,
        flux_scale=1.0,
        hamiltonian_prefactor=1j,
        lapses=None,
        budget=None,
        volume_method="auto",
        spectral_max_dimension=64,
        srq_order=96,
        srq_step=0.75,
        srq_solve_rtol=1e-12,
        srq_maxiter=256,
        hamiltonian_backend="auto",
    ):
        """Validate the SU(2) space and store the shared operator-construction settings."""
        require_su2(hilbert)
        super().__init__(hilbert, graph)
        self.flux_scale = real_positive(flux_scale, "flux_scale")
        self.hamiltonian_prefactor = complex(hamiltonian_prefactor)
        self.lapses = {} if lapses is None else dict(lapses)
        self.budget = su2.CompilationBudget() if budget is None else budget
        self.volume_evaluation = VolumeEvaluation(
            volume_method,
            srq_order,
            srq_step,
            srq_solve_rtol,
            srq_maxiter,
            spectral_max_dimension,
        )
        if hamiltonian_backend not in ("auto", "sector", "table"):
            raise NeuralqxValueError(
                "hamiltonian_backend must be 'auto', 'sector', or 'table'."
            )
        self.hamiltonian_backend = hamiltonian_backend

    @property
    def gauge_dimensions(self) -> int:
        """Dimension of the su(2) Lie algebra, equal to three."""
        return 3

    @property
    def admissible_vertices(self):
        """Graph vertices included in the Euclidean sum, in graph vertex order."""
        return tuple(self.graph.vertices)

    def get_area(self, surface=None, *, squared: bool = False):
        r"""Construct the puncture area $A(S)=a_0\sum_{e\in S}\sqrt{j_e(j_e+1)}$.

        Args:
            surface (Iterable | None): Explicit selection of puncturing edges.
            squared: Square the total selected area when true.

        Returns:
            result (su2.AreaOperator): A diagonal area operator in the model's flux units.
        """
        if surface is None:
            self._not_implemented("area", "Select a surface with get_area(surface).")
        return su2.AreaOperator(
            self.hilbert,
            tuple(surface),
            area_scale=self.flux_scale,
            power=2 if squared else 1,
        )

    def get_volume(self, vertex=None, **kwargs: Any):
        """Construct the Ashtekar-Lewandowski volume at an explicitly selected vertex.

        Args:
            vertex (Any): Vertex or vertex position. An explicit vertex is required.
            **kwargs: Overrides for VolumeOperator evaluation options, such as
                method, spectral_max_dimension, srq_order, and solve_rtol.

        Returns:
            result (ComputationalOperator): The selected volume in flux_scale**1.5 units.
        """
        if vertex is None:
            self._not_implemented("volume", "Select a vertex with get_volume(vertex).")
        config = self.volume_evaluation
        options = dict(
            method=config.method,
            spectral_max_dimension=config.spectral_max_dimension,
            srq_order=config.order,
            srq_step=config.step,
            solve_rtol=config.rtol,
            solve_maxiter=config.maxiter,
        )
        options.update(kwargs)
        return su2.VolumeOperator(
            self.hilbert,
            vertex,
            volume_scale=self.flux_scale**1.5,
            budget=self.budget,
            **options,
        )

    def get_holonomy(self, loop=None, *, adjoint: bool = False):
        """Construct a fundamental Wilson-loop holonomy on the invariant Hilbert space.

        Args:
            loop (Any): Loop specification accepted by HolonomyOperator. An explicit
                loop is required because the model has no preferred loop.
            adjoint: Return the mathematical adjoint of the loop operator.

        Returns:
            result (su2.HolonomyOperator): A gauge invariant closed-loop operator.
        """
        if loop is None:
            self._not_implemented("holonomy", "Select a loop with get_holonomy(loop).")
        operator = su2.HolonomyOperator(self.hilbert, loop, budget=self.budget)
        return operator.adjoint if adjoint else operator

    minimal_loop_holonomy = get_holonomy
    """Alias for get_holonomy, retained for callers using the minimal-loop factories."""

    loop_holonomy = get_holonomy
    """Alias for get_holonomy for an explicitly selected closed loop."""

    def get_curvature_constraint(
        self, loops: Iterable[Any] | None = None, *, normalize: bool = True
    ):
        r"""Construct $F_C=N^{-1}\sum_\alpha(I-W_{\alpha,C}/2)$.

        Here $W_{\alpha,C}=P_C\operatorname{tr}_{1/2}(U_\alpha)P_C$ uses
        the unnormalised fundamental trace, whose flat value is two. The
        objective is the projection of
        $\sum_\alpha\operatorname{tr}[(U_\alpha-I_2)(U_\alpha^\dagger-I_2)]/(4N)$.
        It is already a squared holonomy defect and can be minimized directly.
        Projection is applied after simplifying the full holonomy product.

        Args:
            loops: Closed loops accepted by get_holonomy. None selects all
                distinct dressed minimal loops of the graph.
            normalize: Average over loops when true. False returns the sum.

        Returns:
            result (ComputationalOperator): A Hermitian positive semidefinite
                operator. An empty loop selection gives the zero operator.
        """
        if not isinstance(normalize, bool):
            raise NeuralqxTypeError("normalize must be a bool.")
        selected = tuple(self.graph.dressed_minimal_loops() if loops is None else loops)
        if not selected:
            return IdentityOperator(self.hilbert, 0.0)
        scale = 1.0 / len(selected) if normalize else 1.0
        return SumOperator(
            (
                IdentityOperator(self.hilbert),
                *(self.get_holonomy(loop) for loop in selected),
            ),
            coefficients=(scale * len(selected), *(-0.5 * scale for _ in selected)),
        )

    def edge_holonomy(self, edge, *, two_a=1, two_b=1, adjoint=False):
        """Construct an open matrix component on the companion Peter-Weyl space.

        This operator acts on a different basis from the invariant model.
        Use its gauge_projection method with the model Hilbert space before
        assigning it to a model property or using it in invariant expectations.
        That projection vanishes for distinct endpoints by the Gauss law.

        Args:
            edge (Any): Edge carrying the fundamental matrix component.
            two_a (int): Twice the outgoing magnetic label, either -1 or +1.
            two_b (int): Twice the incoming magnetic label, either -1 or +1.
            adjoint (bool): Return the mathematical adjoint of the open component.

        Returns:
            result (su2.EdgeHolonomyOperator): An operator on SU2PeterWeylHilbert.
        """
        operator = su2.EdgeHolonomyOperator(
            SU2PeterWeylHilbert(self.graph, two_j_max=self.hilbert.two_j_max),
            edge,
            two_a=two_a,
            two_b=two_b,
        )
        return operator.adjoint if adjoint else operator

    def get_euclidean_constraint(
        self, vertex=None, *, adjoint: bool = False, apply_lapse: bool = False
    ):
        r"""Construct one Euclidean vertex term or the linear sum $H_E=\sum_v H_v^E$.

        Args:
            vertex (Any): Vertex or vertex position. None selects all admissible vertices.
            adjoint: Return the mathematical adjoint of the selected linear constraint.
            apply_lapse: Include the configured lapse at each selected vertex.

        Returns:
            result (ComputationalOperator): A vertex operator or their linear sum.
        """
        vertices = self.admissible_vertices if vertex is None else (vertex,)
        return self.sum_constraint_terms(
            {
                self.hilbert.layout.vertex_ids[
                    self.hilbert.layout.vertex_position(v)
                ]: self.thiemann_regularized_constraint(
                    v, adjoint=adjoint, apply_lapse=apply_lapse
                )
                for v in vertices
            }
        )

    def thiemann_regularized_constraint(
        self, vertex, *, adjoint=False, apply_lapse=False
    ):
        """Construct the fixed-graph Euclidean Thiemann constraint at one vertex.

        Args:
            vertex (Any): Vertex identifier or its position in the Hilbert space layout.
            adjoint (bool): Return the mathematical conjugate transpose.
            apply_lapse (bool): Use the configured vertex lapse, falling back to its
                positional entry and then to one when no entry is present.

        Returns:
            result (su2.EuclideanVertexConstraint): A local constraint using the
                model's shared normalization, volume settings, and backend.
        """
        position = self.hilbert.layout.vertex_position(vertex)
        vertex_id = self.hilbert.layout.vertex_ids[position]
        lapse = (
            self.lapses.get(vertex_id, self.lapses.get(position, 1.0))
            if apply_lapse
            else 1.0
        )
        config = self.volume_evaluation
        return su2.EuclideanVertexConstraint(
            self.hilbert,
            vertex_id,
            prefactor=self.hamiltonian_prefactor,
            lapse=lapse,
            volume_scale=self.flux_scale**1.5,
            budget=self.budget,
            adjoint_flag=adjoint,
            volume_method=config.method,
            spectral_max_dimension=config.spectral_max_dimension,
            srq_order=config.order,
            srq_step=config.step,
            srq_solve_rtol=config.rtol,
            srq_maxiter=config.maxiter,
            backend=self.hamiltonian_backend,
        )

    vertex_constraint = thiemann_regularized_constraint
    """Alias for the local Thiemann constraint factory."""

    def thiemann_quadratic_constraint(
        self, *, alternative: bool = False, apply_lapse: bool = False
    ):
        r"""Construct the local quadratic constraints as a list for the expectation engine.

        The default entries are $H_v H_v^\dagger$. With alternative=True,
        they are $H_v^\dagger H_v$. This list represents a sum of local
        products and has no cross terms between different vertices. The shared
        `quadratic_constraint` property represents the same sum for the
        currently selected components, combining any Lorentzian contribution
        at each vertex before taking its square.

        Args:
            alternative: Select $H_v^\dagger H_v$ for each local entry.
            apply_lapse: Include the vertex lapse before constructing its square.

        Returns:
            result (list[Squared]): One lazy quadratic constraint per admissible vertex.
        """
        return [
            self._quadratic_of(
                self.vertex_constraint(v, apply_lapse=apply_lapse),
                alternative=alternative,
            )
            for v in self.admissible_vertices
        ]

    def __repr__(self) -> str:
        """Return the concrete model name, its Hilbert space, and its geometric scale."""
        return f"{type(self).__name__}(hilbert={self.hilbert!r}, flux_scale={self.flux_scale})"


LqxEuclideanSU2 = LqxSU2
"""Alias for the SU(2) model whose implemented linear component is Euclidean."""
