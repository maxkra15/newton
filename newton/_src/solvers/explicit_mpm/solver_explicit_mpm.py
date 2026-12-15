# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Explicit MPM solver for elastoplastic geomaterials."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from enum import IntEnum
from typing import Literal

import numpy as np
import warp as wp

from ...core.types import override
from ...exceptions import NewtonWarning
from ...geometry import GeoType, ParticleFlags, ShapeFlags
from ...sim import Contacts, Control, Model, ModelBuilder, ModelFlags, State, StateFlags
from ...utils.deprecation import external_stacklevel
from ..solver import SolverBase
from .explicit_mpm_kernels import (
    ColliderData,
    GridData,
    collide_grid_with_shapes,
    grid_to_particle,
    initialize_geostatic_stress,
    mark_contact_nodes,
    normalize_grid_momentum,
    particle_to_grid,
    particle_to_grid_momentum,
    reset_particle_history,
    update_grid_velocity,
    update_particle_stress,
)

__all__ = ["SolverExplicitMPM"]

_NAMESPACE = "explicit_mpm"

_MATERIAL_ATTRIBUTES = (
    "young_modulus",
    "poisson_ratio",
    "friction_angle",
    "dilatancy_angle",
    "cohesion",
    "tensile_strength",
    "viscosity",
    "material_model",
)

_STATE_ATTRIBUTES = (
    ("particle_stress", wp.mat33),
    ("particle_plastic_strain", wp.float32),
    ("particle_qd_grad", wp.mat33),
    ("particle_volume_ratio", wp.float32),
)

_GRID_STABILITY_FACTOR = 0.7
"""Stable time step of the quadratic B-spline grid relative to the Courant time step ``voxel_size / c_p``."""

_MAX_FRICTION_ANGLE = math.radians(70.0)
"""Largest accepted friction angle [rad].

The float32 return mapping loses accuracy as ``(1 + sin(phi)) / (1 - sin(phi))``
grows; at 75 degrees and above it fails the Kuhn-Tucker conditions for some
trial stresses.
"""

_COLLIDER_TYPES = frozenset(
    (
        GeoType.PLANE,
        GeoType.SPHERE,
        GeoType.CAPSULE,
        GeoType.ELLIPSOID,
        GeoType.CYLINDER,
        GeoType.BOX,
        GeoType.MESH,
        GeoType.CONE,
        GeoType.CONVEX_MESH,
    )
)
"""Shape types that particles collide with."""

_SHAPE_FLAGS = ModelFlags.SHAPE_PROPERTIES | ModelFlags.SHAPE_TYPE_AND_SOURCE


class SolverExplicitMPM(SolverBase):
    """Explicit Material Point Method solver for elastoplastic geomaterials such as dry soil.

    Particles carry mass, velocity, Cauchy stress, and history variables; a
    dense background grid with quadratic B-spline shape functions solves the
    momentum balance with explicit (symplectic Euler) time integration,
    following the material point method of Sulsky, Chen & Schreyer (1994) with
    smooth B-spline shape functions as in Steffen, Kirby & Berzins (2008),
    which avoid cell-crossing noise. Each call to :meth:`step` performs as
    many substeps as needed to keep each substep below
    ``Config.courant_number`` times :attr:`critical_time_step`, which is
    ``0.7 * voxel_size / c_p`` for the largest P-wave speed ``c_p = sqrt(M / rho)``
    of the particles, from their constrained modulus
    ``M = E (1 - nu) / ((1 + nu) (1 - 2 nu))`` and density, unless
    :attr:`Config.substep_dt` fixes the substep.

    Each substep:

    1. Transfers particle mass and momentum to the grid, with the affine
       velocity of APIC (Jiang et al. 2015) or plain PIC, together with the
       internal forces of the particle stresses and the external forces of
       gravity and :attr:`State.particle_f <newton.State.particle_f>`.
    2. Integrates the nodal momentum, with optional local non-viscous damping
       (Cundall 1987) and mass scaling, and applies the domain-face conditions.
    3. Updates particle velocities (PIC/APIC, optionally blended with FLIP)
       and positions from the grid.
    4. Updates the stresses from the grid velocity gradient (update stress
       last, USL). By default, the modified scheme (MUSL; Sulsky, Zhou &
       Schreyer 1995) first maps the updated particle momentum back to the
       grid, which avoids spurious velocities at nodes with little mass.

    The stress update is small-strain incremental: the Hughes-Winget
    increment of the Jaumann rate rotates the stress, a linear elastic
    predictor adds the strain increment, and Mohr-Coulomb particles return to
    the yield surface in principal stresses with non-associated flow and a
    tension cut-off (see :class:`MaterialModel`). Stresses follow the
    continuum-mechanics sign convention: tension is positive and compression
    negative.

    Particles represent the cube of edge ``2 * radius`` centered at their
    position, as in :class:`~newton.solvers.SolverImplicitMPM`: their reference
    volume is ``(2 r)^3`` and their density ``mass / (2 r)^3``. The current
    volume is the reference volume times
    ``explicit_mpm:particle_volume_ratio``.

    Call :meth:`register_custom_attributes` on the
    :class:`~newton.ModelBuilder` before adding particles to declare the
    per-particle material parameters and state variables in the
    ``explicit_mpm`` namespace. :meth:`initialize_geostatic_stress` assigns
    at-rest stresses before the first step.

    The grid is a box between :attr:`Config.domain_lower` and
    :attr:`Config.domain_upper`. Its faces are walls with the conditions of
    :class:`BoundaryCondition`, imposed exactly at the faces. Particles cannot
    leave the domain: a particle that would cross a free face stops on it
    (see :attr:`BoundaryCondition.FREE`).

    Set :attr:`Config.plane_strain_axis` for plane-strain analyses with a
    single particle across a thin slab; without it, a slab needs at least one
    particle per cell across.

    Particles also collide with the shapes of the model that set
    :attr:`~newton.ShapeFlags.COLLIDE_PARTICLES` and belong to the particles'
    world or the global world: planes, spheres, capsules, ellipsoids,
    cylinders, boxes, cones, and meshes. Once particles come within 1.5
    radii of a shape, the grid nodes they touch that lie within one cell of
    the shape cannot move into it relative to the shape, and their tangential
    velocity meets Coulomb friction with the shape's
    :attr:`~newton.Model.shape_material_mu`. Unlike the walls at the domain
    faces, this grid contact is approximate within about a cell of the
    shape: particles rest about half a radius off the surface, and the
    stresses of the adjacent particle layer can deviate strongly from the
    continuum solution, so model supports that need accurate stresses with
    domain faces. Shapes of bodies move rigidly with the pose and velocity of
    ``state_in``, advanced through the substeps of a step; the solver
    neither moves bodies nor applies forces to them, so the coupling is
    one-way. ``contacts`` and ``control`` are ignored.

    Particles with zero mass are kinematic, as in
    :class:`~newton.solvers.SolverImplicitMPM`: they keep the velocity given
    to them, move with it, and impose it with their affine velocity on the
    grid nodes they touch, as if their mass were infinite. Use them for
    prescribed motions such as clamped or driven parts of a body.

    :meth:`step` launches kernels only, without host synchronization or
    allocation, so it can be captured in a CUDA graph for a fixed ``dt``.
    Atomic accumulation on the grid makes results nondeterministic at the
    level of floating-point round-off.

    .. experimental::

        :class:`SolverExplicitMPM` is experimental; its API and behavior may
        change without prior notice. It requires all particles to belong to
        one world (or to the global world), supports neither
        :attr:`~newton.ParticleFlags.KINEMATIC` particles nor coupling with
        rigid bodies beyond one-way collisions, and allocates a dense grid
        over the whole domain.

    References:
        - D. Sulsky, Z. Chen, H. L. Schreyer (1994). A particle method for
          history-dependent materials. Computer Methods in Applied Mechanics
          and Engineering 118(1-2), 179-196.
        - D. Sulsky, S.-J. Zhou, H. L. Schreyer (1995). Application of a
          particle-in-cell method to solid mechanics. Computer Physics
          Communications 87(1-2), 236-252.
        - M. Steffen, R. M. Kirby, M. Berzins (2008). Analysis and reduction of
          quadrature errors in the material point method (MPM). International
          Journal for Numerical Methods in Engineering 76(6), 922-948.
        - C. Jiang, C. Schroeder, A. Selle, J. Teran, A. Stomakhin (2015). The
          affine particle-in-cell method. ACM Transactions on Graphics 34(4), 51.
        - P. A. Cundall (1987). Distinct element models of rock and soil
          structure. In: E. T. Brown (ed.), Analytical and Computational
          Methods in Engineering Rock Mechanics, 129-163. Allen & Unwin.
        - J. Clausen, L. Damkilde, L. Andersen (2007). An efficient return
          algorithm for non-associated plasticity with linear yield criteria
          in principal stress space. Computers & Structures 85(23-24),
          1795-1807.

    Args:
        model: The model to simulate. Its particles must have nonnegative
            mass, positive radius, and lie inside the domain; particles with
            zero mass are kinematic (see above).
        config: Solver configuration.

    Raises:
        ValueError: If the configuration is invalid, the model lacks the
            ``explicit_mpm`` attributes, or a simulated particle has invalid
            mass, radius, material parameters, or position.
        NotImplementedError: If the model has kinematic particles, particles
            in more than one world, or particle-colliding shapes of other
            types, such as heightfields.

    Example:

        .. code-block:: python

            builder = newton.ModelBuilder()
            SolverExplicitMPM.register_custom_attributes(builder)
            builder.add_particle_grid(...)
            model = builder.finalize()
            config = SolverExplicitMPM.Config(
                domain_lower=(0.0, 0.0, 0.0),
                domain_upper=(2.0, 0.1, 1.0),
                voxel_size=0.05,
                boundary_lower=(
                    SolverExplicitMPM.BoundaryCondition.SLIP,
                    SolverExplicitMPM.BoundaryCondition.SLIP,
                    SolverExplicitMPM.BoundaryCondition.FRICTION,
                ),
                boundary_friction_lower=(0.0, 0.0, 0.5),
            )
            solver = SolverExplicitMPM(model, config)
            state_0, state_1 = model.state(), model.state()
            for _ in range(frame_count):
                solver.step(state_0, state_1, None, None, frame_dt)
                state_0, state_1 = state_1, state_0
    """

    class BoundaryCondition(IntEnum):
        """Velocity condition at a face of the simulation domain.

        Conditions act on the grid nodes of the face, whose velocity is the
        material velocity at the face.
        """

        FREE = 0
        """No condition on the grid. Keep the material away from free faces.

        The grid ends at the face, so material cannot flow out: particles that
        reach the face stop on it and lose their outward velocity, and the
        material next to the face is no longer represented accurately. Use a
        :attr:`FRICTION` face with a zero coefficient where material may arrive.
        """

        FIXED = 1
        """No-slip wall: zero velocity."""

        SLIP = 2
        """Frictionless roller: zero normal velocity, also away from the wall."""

        FRICTION = 3
        """Unilateral contact with Coulomb friction.

        Material moving into the wall loses its normal velocity and up to the
        friction coefficient times that normal velocity of its tangential
        velocity; material may separate from the wall freely.
        """

    class MaterialModel(IntEnum):
        """Constitutive model of a particle, stored in ``explicit_mpm:material_model``."""

        LINEAR_ELASTIC = 0
        """Isotropic linear elasticity with Young's modulus and Poisson ratio."""

        MOHR_COULOMB = 1
        """Linear elasticity with Mohr-Coulomb plasticity.

        The yield surface is the Mohr-Coulomb hexagonal pyramid of the friction
        angle and cohesion, cut off by the tensile strength. Plastic flow is
        non-associated, with the plastic potential of the dilatancy angle on
        the pyramid and associated flow on the tension cut-off. The return in
        principal stresses handles the planes, the edges of triaxial
        compression and extension, and the apex. A tensile strength at or
        above the apex ``c cot(phi)``, for example ``inf``, disables the
        cut-off.
        """

    @dataclass(kw_only=True)
    class Config:
        """Configuration of :class:`SolverExplicitMPM`.

        Per-particle material parameters are custom attributes of the model;
        see :meth:`SolverExplicitMPM.register_custom_attributes`.
        """

        domain_lower: tuple[float, float, float]
        """Lower corner of the simulation domain [m]."""

        domain_upper: tuple[float, float, float]
        """Upper corner of the simulation domain [m].

        Each extent ``domain_upper - domain_lower`` must be a multiple of
        :attr:`voxel_size` of at least two cells.
        """

        voxel_size: float = 0.1
        """Edge length of the cubic grid cells [m]."""

        boundary_lower: tuple[
            SolverExplicitMPM.BoundaryCondition,
            SolverExplicitMPM.BoundaryCondition,
            SolverExplicitMPM.BoundaryCondition,
        ] = dataclass_field(default_factory=lambda: (SolverExplicitMPM.BoundaryCondition.SLIP,) * 3)
        """Conditions of the faces at :attr:`domain_lower` along x, y, and z; slip walls by default."""

        boundary_upper: tuple[
            SolverExplicitMPM.BoundaryCondition,
            SolverExplicitMPM.BoundaryCondition,
            SolverExplicitMPM.BoundaryCondition,
        ] = dataclass_field(default_factory=lambda: (SolverExplicitMPM.BoundaryCondition.SLIP,) * 3)
        """Conditions of the faces at :attr:`domain_upper` along x, y, and z; slip walls by default."""

        boundary_friction_lower: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Coulomb friction coefficients of the lower faces with :attr:`BoundaryCondition.FRICTION`."""

        boundary_friction_upper: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Coulomb friction coefficients of the upper faces with :attr:`BoundaryCondition.FRICTION`."""

        transfer_scheme: Literal["apic", "pic"] = "apic"
        """Particle-grid transfer: ``"apic"`` transfers each particle's affine velocity, ``"pic"`` only its velocity.

        Plain PIC smooths the velocity field at every substep and strongly damps
        motion that varies over a few cells, the more so the more substeps a
        step takes; combine it with a :attr:`flip_fraction` close to one.
        """

        flip_fraction: float = 0.0
        """Fraction of the FLIP velocity update in the particle velocity, between 0 and 1.

        Particles take ``(1 - flip_fraction)`` times the interpolated grid
        velocity plus ``flip_fraction`` times their previous velocity
        incremented by the interpolated grid velocity change. Zero gives PIC or
        APIC, one gives FLIP with :attr:`transfer_scheme` ``"pic"``.
        """

        update_scheme: Literal["usl", "musl"] = "musl"
        """Stress update: ``"usl"`` takes the velocity gradient of the integrated grid velocities,
        ``"musl"`` of the grid velocities remapped from the updated particle momentum."""

        courant_number: float = 0.7
        """Ratio of the substep to :attr:`SolverExplicitMPM.critical_time_step`, in ``(0, 1]``.

        The critical time step uses the reference density and ignores the
        particle velocities; leave room in this number for both the velocities
        and the faster waves in dilated material, whose density is lower.
        """

        substep_dt: float | None = None
        """Largest substep [s], or ``None`` to derive it from :attr:`courant_number`.

        :meth:`SolverExplicitMPM.step` divides its ``dt`` into the fewest equal
        substeps that do not exceed this value. The solver does not check this
        value against the critical time step.
        """

        local_damping: float = 0.0
        """Cundall's local damping coefficient, between 0 and 1.

        Each component of the unbalanced nodal force is reduced by this
        fraction of its magnitude against the nodal velocity. It damps
        the motion toward a static equilibrium without changing it; values of
        about 0.7 suit quasi-static problems, zero leaves dynamics undamped.
        Components normal to slip and fixed faces, and nodes on friction faces
        or in contact with shapes are not damped, since damping their forces
        would change the Coulomb friction limits.
        """

        mass_scaling: float = 1.0
        """Factor on the inertial mass of the grid nodes, which lengthens the critical time step by its square root.

        Gravity and other external forces still act on the true mass, so
        static equilibria are unchanged while dynamics slow down. Use values
        above one only for quasi-static problems.
        """

        max_volume_ratio: float = 1.5
        """Largest particle volume ratio ``explicit_mpm:particle_volume_ratio``, at least one.

        A particle's internal force scales with its current volume, so a
        dilated particle acts stiffer, with a wave speed that grows with the
        square root of its volume ratio, while the substep follows the
        reference density. Unbounded dilation, as where material separates or
        slides past a sharp collider edge, would therefore break the stability
        of the explicit integration. Volumes stop growing at this ratio, which
        keeps the effective wave speed within the stability margin of the
        default :attr:`courant_number`; ``(0.72 / (0.7 * courant_number))^2``
        bounds stable values. Use ``inf`` to remove the bound.
        """

        plane_strain_axis: int | None = None
        """Axis (0, 1, or 2) normal to the plane of a plane-strain analysis, or ``None`` for 3D.

        The grid velocity along this axis, the velocity gradients involving
        it, and the matching parts of the APIC affine velocities are zero, so
        the out-of-plane strain rate vanishes exactly and the out-of-plane
        stress follows from the in-plane strains. Model the plane as a slab of
        one or more cells along the axis with a single particle across; the
        faces normal to the axis must be :attr:`BoundaryCondition.SLIP` or
        :attr:`BoundaryCondition.FREE`. Velocities, forces, and gravity along
        the axis have no effect.

        Without this option, a slab between slip faces needs at least one
        particle per cell across: particles on the mid-plane of a two-cell
        slab carry no mass to the face nodes, so nothing resists the
        out-of-plane motion of the interior nodes, and spurious out-of-plane
        strain corrupts the stresses.
        """

    @classmethod
    @override
    def register_custom_attributes(cls, builder: ModelBuilder) -> None:
        """Register the per-particle attributes of this solver in the ``explicit_mpm`` namespace.

        Register them before adding particles. All attributes apply to
        :attr:`~newton.Model.AttributeFrequency.PARTICLE` entities. Edit the
        model attributes in place and call
        :meth:`notify_model_changed` with
        :attr:`~newton.ModelFlags.PARTICLE_PROPERTIES` afterward.

        Model attributes (material parameters):
            - ``explicit_mpm:young_modulus``: Young's modulus [Pa], default 1e7.
            - ``explicit_mpm:poisson_ratio``: Poisson ratio, in ``(-1, 0.5)``, default 0.3.
            - ``explicit_mpm:friction_angle``: Mohr-Coulomb friction angle
              [rad], at most 70 degrees, default 30 degrees.
            - ``explicit_mpm:dilatancy_angle``: Dilatancy angle [rad], between
              zero and the friction angle, default 0.
            - ``explicit_mpm:cohesion``: Cohesion [Pa], default 0.
            - ``explicit_mpm:tensile_strength``: Tension cut-off on the major
              principal stress [Pa], default 0; values at or above the apex
              ``c cot(phi)`` disable the cut-off.
            - ``explicit_mpm:viscosity``: Viscosity of plastic flow [Pa s],
              default 0. Positive values relax the stress toward the yield
              surface over the time ``viscosity / G`` (Duvaut-Lions), a
              Bingham overstress of about ``2 viscosity`` times the plastic
              strain rate; with zero friction angle and cohesion, a Maxwell
              fluid with this viscosity. Ignored by elastic particles.
            - ``explicit_mpm:material_model``: :class:`MaterialModel` value,
              default :attr:`MaterialModel.MOHR_COULOMB`.

        State attributes:
            - ``explicit_mpm:particle_stress``: Cauchy stress, tension
              positive [Pa], default zero.
            - ``explicit_mpm:particle_plastic_strain``: Accumulated equivalent
              deviatoric plastic strain, the sum of ``sqrt(2/3 de:de)`` over
              the deviatoric plastic strain increments ``de``.
            - ``explicit_mpm:particle_qd_grad``: Affine velocity of the APIC
              transfer, an approximation of the velocity gradient [1/s].
            - ``explicit_mpm:particle_volume_ratio``: Current over reference
              particle volume, default one.

        Args:
            builder: The model builder to register the attributes with.
        """
        material_defaults = (
            ("young_modulus", wp.float32, 1.0e7),
            ("poisson_ratio", wp.float32, 0.3),
            ("friction_angle", wp.float32, math.radians(30.0)),
            ("dilatancy_angle", wp.float32, 0.0),
            ("cohesion", wp.float32, 0.0),
            ("tensile_strength", wp.float32, 0.0),
            ("viscosity", wp.float32, 0.0),
            ("material_model", wp.int32, int(cls.MaterialModel.MOHR_COULOMB)),
        )
        for name, dtype, default in material_defaults:
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name=name,
                    notify_flags=ModelFlags.PARTICLE_PROPERTIES,
                    frequency=Model.AttributeFrequency.PARTICLE,
                    assignment=Model.AttributeAssignment.MODEL,
                    dtype=dtype,
                    default=default,
                    namespace=_NAMESPACE,
                )
            )
        state_defaults = {
            "particle_stress": wp.mat33(0.0),
            "particle_plastic_strain": 0.0,
            "particle_qd_grad": wp.mat33(0.0),
            "particle_volume_ratio": 1.0,
        }
        for name, dtype in _STATE_ATTRIBUTES:
            builder.add_custom_attribute(
                ModelBuilder.CustomAttribute(
                    name=name,
                    frequency=Model.AttributeFrequency.PARTICLE,
                    assignment=Model.AttributeAssignment.STATE,
                    dtype=dtype,
                    default=state_defaults[name],
                    namespace=_NAMESPACE,
                )
            )

    def __init__(self, model: Model, config: Config):
        super().__init__(model)
        self._raise_if_kinematic_particles()
        self._particle_count = int(model.particle_count)
        if self._particle_count == 0:
            raise ValueError("SolverExplicitMPM requires at least one particle.")
        attributes = getattr(model, _NAMESPACE, None)
        missing = [name for name in _MATERIAL_ATTRIBUTES if getattr(attributes, name, None) is None]
        if missing:
            raise ValueError(
                f"The model lacks the explicit_mpm attributes {missing}; call "
                "SolverExplicitMPM.register_custom_attributes(builder) before adding particles."
            )
        particle_worlds = np.unique(model.particle_world.numpy())
        if np.count_nonzero(particle_worlds >= 0) > 1:
            raise NotImplementedError(
                "SolverExplicitMPM shares one grid among all particles and cannot isolate worlds; "
                "put the particles of the model in a single world."
            )

        self._particle_world = int(particle_worlds.max())
        self._collider_model = model
        self._configure(config)
        self._validate_particles()
        self._critical_time_step = self._compute_critical_time_step()
        self._collider_shapes = self._find_collider_shapes()

        device = model.device
        shape = tuple(int(n) + 2 for n in self._grid.cell_counts)
        with wp.ScopedDevice(device):
            self._grid_mass = wp.zeros(shape, dtype=float)
            self._grid_momentum = wp.zeros(shape, dtype=wp.vec3)
            self._grid_force = wp.zeros(shape, dtype=wp.vec3)
            self._grid_velocity = wp.zeros(shape, dtype=wp.vec3)
            self._grid_velocity_new = wp.zeros(shape, dtype=wp.vec3)
            # Flags of the nodes that carry particles touching a collider shape.
            self._grid_contact = wp.zeros(shape, dtype=wp.int32)
            self._particle_q_new = wp.zeros(self._particle_count, dtype=wp.vec3)
            self._grid_impulse = wp.zeros(shape, dtype=wp.vec3)
            self._grid_impulse_shape = wp.full(shape, -1, dtype=wp.int32)
            self._grid_node_position = wp.array(self._node_positions(), dtype=wp.vec3)
        self._allocate_kinematic_grid()

    def _node_positions(self) -> np.ndarray:
        """World positions of the grid nodes; the outer layers hold the extra nodes of the clamped basis."""
        h = self._grid.cell_size
        axes = []
        for axis in range(3):
            n = int(self._grid.cell_counts[axis])
            coordinate = np.arange(n + 2, dtype=np.float64) - 0.5
            coordinate[0], coordinate[-1] = 0.0, float(n)
            axes.append(self._domain_lower[axis] + h * coordinate)
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).astype(np.float32)

    def _allocate_kinematic_grid(self) -> None:
        """Allocate the grid arrays of kinematic particles if the model has any, else drop them."""
        simulated = self._simulated_particles()
        has_kinematic = bool(np.any(self.model.particle_mass.numpy()[simulated] <= 0.0))
        if not has_kinematic:
            self._grid_kinematic_weight = None
            self._grid_kinematic_velocity = None
        elif getattr(self, "_grid_kinematic_weight", None) is None:
            shape = self._grid_mass.shape
            self._grid_kinematic_weight = wp.zeros(shape, dtype=float, device=self.model.device)
            self._grid_kinematic_velocity = wp.zeros(shape, dtype=wp.vec3, device=self.model.device)

    def _configure(self, config: Config) -> None:
        """Validate the configuration and derive the grid geometry."""
        h = float(config.voxel_size)
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError(f"voxel_size must be positive and finite, got {config.voxel_size}.")
        lower = np.asarray(config.domain_lower, dtype=np.float64)
        upper = np.asarray(config.domain_upper, dtype=np.float64)
        if lower.shape != (3,) or upper.shape != (3,) or not np.all(np.isfinite(lower) & np.isfinite(upper)):
            raise ValueError("domain_lower and domain_upper must be finite 3D points.")
        plane_strain_axis = config.plane_strain_axis
        if plane_strain_axis is not None and (
            isinstance(plane_strain_axis, bool) or plane_strain_axis not in (0, 1, 2)
        ):
            raise ValueError(f"plane_strain_axis must be 0, 1, 2, or None, got {plane_strain_axis!r}.")
        extent = upper - lower
        cell_counts = np.rint(extent / h).astype(np.int64)
        # A plane-strain slab may be one cell thick; other axes need two cells for the clamped basis.
        min_cells = np.full(3, 2)
        if plane_strain_axis is not None:
            min_cells[plane_strain_axis] = 1
        if np.any(cell_counts < min_cells) or np.any(np.abs(cell_counts * h - extent) > 1.0e-6 * np.maximum(extent, h)):
            raise ValueError(
                f"Each domain extent must be a multiple of voxel_size of at least two cells, or one along "
                f"plane_strain_axis; got extents {extent.tolist()} for voxel_size {h}."
            )

        conditions = []
        for name in ("boundary_lower", "boundary_upper"):
            values = tuple(getattr(config, name))
            if len(values) != 3:
                raise ValueError(f"{name} must have one condition per axis, got {values}.")
            conditions.append(tuple(SolverExplicitMPM.BoundaryCondition(value) for value in values))
        frictions = []
        for name, condition in zip(("boundary_friction_lower", "boundary_friction_upper"), conditions, strict=True):
            values = tuple(float(value) for value in getattr(config, name))
            if len(values) != 3 or any(not math.isfinite(value) or value < 0.0 for value in values):
                raise ValueError(f"{name} must hold three finite, nonnegative coefficients, got {values}.")
            ignored = [
                axis
                for axis in range(3)
                if values[axis] != 0.0 and condition[axis] != SolverExplicitMPM.BoundaryCondition.FRICTION
            ]
            if ignored:
                warnings.warn(
                    f"{name} sets friction on axes {ignored} whose faces are not FRICTION walls; "
                    "the coefficients have no effect.",
                    NewtonWarning,
                    stacklevel=external_stacklevel(),
                )
            frictions.append(values)

        if plane_strain_axis is not None:
            allowed = (SolverExplicitMPM.BoundaryCondition.SLIP, SolverExplicitMPM.BoundaryCondition.FREE)
            faces = (conditions[0][plane_strain_axis], conditions[1][plane_strain_axis])
            if any(condition not in allowed for condition in faces):
                raise ValueError(
                    f"The faces normal to plane_strain_axis {plane_strain_axis} must be SLIP or FREE, got "
                    f"{[condition.name for condition in faces]}; they would act on the in-plane velocity."
                )

        if config.transfer_scheme not in ("apic", "pic"):
            raise ValueError(f"transfer_scheme must be 'apic' or 'pic', got {config.transfer_scheme!r}.")
        if config.update_scheme not in ("usl", "musl"):
            raise ValueError(f"update_scheme must be 'usl' or 'musl', got {config.update_scheme!r}.")
        if not 0.0 <= config.flip_fraction <= 1.0:
            raise ValueError(f"flip_fraction must be between 0 and 1, got {config.flip_fraction}.")
        if not 0.0 < config.courant_number <= 1.0:
            raise ValueError(f"courant_number must be in (0, 1], got {config.courant_number}.")
        if config.substep_dt is not None and not (math.isfinite(config.substep_dt) and config.substep_dt > 0.0):
            raise ValueError(f"substep_dt must be positive and finite or None, got {config.substep_dt}.")
        if not 0.0 <= config.local_damping <= 1.0:
            raise ValueError(f"local_damping must be between 0 and 1, got {config.local_damping}.")
        if not (math.isfinite(config.mass_scaling) and config.mass_scaling > 0.0):
            raise ValueError(f"mass_scaling must be positive and finite, got {config.mass_scaling}.")
        if math.isnan(config.max_volume_ratio) or config.max_volume_ratio < 1.0:
            raise ValueError(f"max_volume_ratio must be at least one, got {config.max_volume_ratio}.")

        self._domain_lower = lower
        self._domain_upper = lower + cell_counts * h
        self._grid = GridData()
        self._grid.lower = wp.vec3(*lower)
        self._grid.cell_size = h
        self._grid.inv_cell_size = 1.0 / h
        self._grid.cell_counts = wp.vec3i(*(int(n) for n in cell_counts))
        self._condition_lower = wp.vec3i(*(int(value) for value in conditions[0]))
        self._condition_upper = wp.vec3i(*(int(value) for value in conditions[1]))
        self._friction_lower = wp.vec3(*frictions[0])
        self._friction_upper = wp.vec3(*frictions[1])
        self._apic = int(config.transfer_scheme == "apic")
        self._musl = config.update_scheme == "musl"
        self._flip_fraction = float(config.flip_fraction)
        self._courant_number = float(config.courant_number)
        self._substep_dt = None if config.substep_dt is None else float(config.substep_dt)
        self._local_damping = float(config.local_damping)
        self._mass_scaling = float(config.mass_scaling)
        self._max_volume_ratio = min(float(config.max_volume_ratio), 3.0e38)
        self._plane_strain_axis = -1 if plane_strain_axis is None else int(plane_strain_axis)
        # Local damping and FLIP need the nodal forces apart from the momentum.
        self._forces_in_momentum = self._local_damping == 0.0 and self._flip_fraction == 0.0

    def _find_collider_shapes(self) -> wp.array[wp.int32] | None:
        """Return the shapes that particles collide with, or ``None`` if there are none."""
        model = self._collider_model
        if not model.shape_count:
            return None
        flags = model.shape_flags.numpy()
        world = model.shape_world.numpy()
        colliding = ((flags & int(ShapeFlags.COLLIDE_PARTICLES)) != 0) & (
            (world == -1) | (self._particle_world < 0) | (world == self._particle_world)
        )
        shapes = np.flatnonzero(colliding)
        types = model.shape_type.numpy()[shapes]
        unsupported = [
            int(shape) for shape, geo_type in zip(shapes, types, strict=True) if geo_type not in _COLLIDER_TYPES
        ]
        if unsupported:
            raise NotImplementedError(
                f"SolverExplicitMPM cannot collide particles with shapes {unsupported} of types "
                f"{sorted({GeoType(int(geo_type)).name for geo_type in model.shape_type.numpy()[unsupported]})}; "
                "clear their ShapeFlags.COLLIDE_PARTICLES flag."
            )
        if shapes.size == 0:
            return None
        return wp.array(shapes, dtype=wp.int32, device=model.device)

    def _simulated_particles(self) -> np.ndarray:
        return (self.model.particle_flags.numpy() & int(ParticleFlags.ACTIVE)) != 0

    def _validate_particles(self) -> None:
        """Check the simulated particles' mass, radius, position, and material on the host."""
        model = self.model
        if int(model.particle_count) != self._particle_count:
            raise RuntimeError(
                f"SolverExplicitMPM model.particle_count changed after construction: expected "
                f"{self._particle_count}, got {model.particle_count}. Construct a new solver."
            )
        simulated = self._simulated_particles()
        if not np.any(simulated):
            return

        def values(name: str) -> np.ndarray:
            return getattr(getattr(model, _NAMESPACE), name).numpy()[simulated]

        mass = model.particle_mass.numpy()[simulated]
        radius = model.particle_radius.numpy()[simulated]
        position = model.particle_q.numpy()[simulated]
        checks = (
            ("particle_mass", mass, np.isfinite(mass) & (mass >= 0.0), "nonnegative"),
            ("particle_radius", radius, np.isfinite(radius) & (radius > 0.0), "positive"),
        )
        young = values("young_modulus")
        poisson = values("poisson_ratio")
        friction = values("friction_angle")
        dilatancy = values("dilatancy_angle")
        cohesion = values("cohesion")
        tensile = values("tensile_strength")
        viscosity = values("viscosity")
        material = values("material_model")
        checks += (
            ("explicit_mpm:young_modulus", young, np.isfinite(young) & (young > 0.0), "positive and finite"),
            ("explicit_mpm:poisson_ratio", poisson, (poisson > -1.0) & (poisson < 0.5), "in (-1, 0.5)"),
            (
                "explicit_mpm:friction_angle",
                friction,
                (friction >= 0.0) & (friction <= _MAX_FRICTION_ANGLE),
                "between 0 and 70 degrees",
            ),
            (
                "explicit_mpm:dilatancy_angle",
                dilatancy,
                (dilatancy >= 0.0) & (dilatancy <= friction),
                "between 0 and the friction angle",
            ),
            ("explicit_mpm:cohesion", cohesion, np.isfinite(cohesion) & (cohesion >= 0.0), "nonnegative and finite"),
            ("explicit_mpm:tensile_strength", tensile, tensile >= 0.0, "nonnegative"),
            (
                "explicit_mpm:viscosity",
                viscosity,
                np.isfinite(viscosity) & (viscosity >= 0.0),
                "nonnegative and finite",
            ),
            (
                "explicit_mpm:material_model",
                material,
                np.isin(material, [int(value) for value in SolverExplicitMPM.MaterialModel]),
                "a SolverExplicitMPM.MaterialModel value",
            ),
        )
        for name, array, valid, requirement in checks:
            if not np.all(valid):
                raise ValueError(f"{name} of simulated particles must be {requirement}; got {array[~valid][0]}.")
        # Allow float32 round-off of particles placed exactly on a face.
        slack = 1.0e-6 * float(np.max(self._domain_upper - self._domain_lower))
        outside = np.any((position < self._domain_lower - slack) | (position > self._domain_upper + slack), axis=1)
        if np.any(outside):
            raise ValueError(
                f"Simulated particle at {position[outside][0].tolist()} lies outside the domain "
                f"[{self._domain_lower.tolist()}, {self._domain_upper.tolist()}]."
            )

    def _compute_critical_time_step(self) -> float:
        """Return the stable time step ``0.7 * voxel_size / c_p`` of the stiffest simulated particle [s]."""
        model = self.model
        # Kinematic (zero-mass) particles carry no stress and do not limit the time step.
        simulated = self._simulated_particles() & (model.particle_mass.numpy() > 0.0)
        if not np.any(simulated):
            return math.inf
        attributes = getattr(model, _NAMESPACE)
        young = attributes.young_modulus.numpy()[simulated].astype(np.float64)
        poisson = attributes.poisson_ratio.numpy()[simulated].astype(np.float64)
        mass = model.particle_mass.numpy()[simulated].astype(np.float64)
        radius = model.particle_radius.numpy()[simulated].astype(np.float64)
        constrained_modulus = young * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        density = mass / (2.0 * radius) ** 3
        wave_speed = np.sqrt(constrained_modulus / (density * self._mass_scaling))
        return float(_GRID_STABILITY_FACTOR * self._grid.cell_size / np.max(wave_speed))

    @property
    def critical_time_step(self) -> float:
        """Stable time step ``0.7 * voxel_size / c_p`` of the stiffest particle [s], including mass scaling.

        ``c_p = sqrt(M / (mass_scaling * rho))`` is the P-wave speed of a
        particle's constrained modulus ``M`` and reference density ``rho``.
        The factor 0.7 on the Courant time step ``voxel_size / c_p`` covers the
        grid nodes on the domain faces, which carry about a third of the mass
        of interior nodes: with material on free faces, explicit integration
        becomes unstable above about 0.72 times the Courant time step with
        the USL update. Substeps are :attr:`Config.courant_number` times this
        value unless :attr:`Config.substep_dt` is set. Updated by
        :meth:`notify_model_changed`.
        """
        return self._critical_time_step

    def _substep_count(self, dt: float) -> int:
        limit = self._substep_dt if self._substep_dt is not None else self._courant_number * self._critical_time_step
        # The relative slack keeps dt that is a multiple of the limit from gaining a substep through round-off.
        return max(1, math.ceil(dt / limit * (1.0 - 1.0e-9)))

    @override
    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control | None,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """Advance the particles by ``dt`` in substeps below the critical time step.

        Args:
            state_in: Input state. :attr:`State.particle_f <newton.State.particle_f>`,
                if allocated, adds external forces [N] on the particles during
                every substep, and the body poses and velocities move the
                collider shapes of bodies.
            state_out: Output state, which may be ``state_in``. Its particle
                arrays and ``explicit_mpm`` state attributes are overwritten.
            control: Ignored.
            contacts: Ignored; the solver detects its shape contacts on its grid.
            dt: Time step [s], positive.
            observables: Optional solver observable arrays allocated by
                :meth:`~newton.solvers.SolverBase.observables`. This solver
                declares no observables, so only an empty container is accepted.

        Raises:
            ValueError: If ``dt`` is not positive or a state lacks the
                ``explicit_mpm`` attributes.
        """
        self.validate_observables(observables, contacts)
        if not dt > 0.0:
            raise ValueError(f"dt must be positive, got {dt}.")
        attributes_in = self._state_attributes(state_in)
        attributes_out = self._state_attributes(state_out)
        if state_out is not state_in:
            state_out.particle_q.assign(state_in.particle_q)
            state_out.particle_qd.assign(state_in.particle_qd)
            for name, _dtype in _STATE_ATTRIBUTES:
                getattr(attributes_out, name).assign(getattr(attributes_in, name))

        substep_count = self._substep_count(dt)
        substep_dt = dt / substep_count
        colliders = None if self._collider_shapes is None else self._colliders(state_in)
        if colliders is not None:
            self._grid_impulse.zero_()
            self._grid_impulse_shape.fill_(-1)
        for substep in range(substep_count):
            self._substep(state_in, state_out, attributes_out, colliders, substep_dt, substep * substep_dt)

    @staticmethod
    def _state_attributes(state: State):
        attributes = getattr(state, _NAMESPACE, None)
        if attributes is None or any(getattr(attributes, name, None) is None for name, _ in _STATE_ATTRIBUTES):
            raise ValueError(
                "The state lacks the explicit_mpm attributes; call "
                "SolverExplicitMPM.register_custom_attributes(builder) before finalizing the model."
            )
        return attributes

    def _colliders(self, state_in: State) -> ColliderData:
        model = self._collider_model
        colliders = ColliderData()
        colliders.shapes = self._collider_shapes
        colliders.shape_body = model.shape_body
        colliders.shape_transform = model.shape_transform
        colliders.shape_type = model.shape_type
        colliders.shape_scale = model.shape_scale
        colliders.shape_source_ptr = model.shape_source_ptr
        colliders.shape_mesh_properties = model._shape_mesh_properties
        colliders.shape_collision_radius = model.shape_collision_radius
        colliders.shape_material_mu = model.shape_material_mu
        colliders.body_q = state_in.body_q if model.body_count else model.body_q
        colliders.body_qd = state_in.body_qd if model.body_count else model.body_qd
        colliders.body_com = model.body_com
        return colliders

    def _collide_with_shapes(
        self, colliders: ColliderData, velocity: wp.array3d[wp.vec3], elapsed: float, friction_scale: float
    ) -> None:
        """Apply the shape contacts to grid velocities, with body poses advanced by ``elapsed`` [s].

        The frictional pass (``friction_scale`` one) accumulates the contact impulses.
        """
        impulses = (self._grid_impulse, self._grid_impulse_shape) if friction_scale > 0.0 else (None, None)
        wp.launch(
            collide_grid_with_shapes,
            dim=self._grid_mass.shape,
            inputs=[
                self._grid,
                self._grid_mass,
                self._grid_contact,
                colliders,
                elapsed,
                friction_scale,
                self._plane_strain_axis,
            ],
            outputs=[velocity, *impulses],
            device=self.model.device,
        )

    def set_collider_model(self, model: Model | None) -> None:
        """Collide the particles with the shapes of ``model`` instead of their own model's.

        The shapes are selected as described in the class documentation, from
        ``model``'s shape flags, worlds, and types. Their bodies move with the
        ``body_q`` and ``body_qd`` of the states passed to :meth:`step`, which
        must then have one entry per body of ``model``. This couples particles
        of one model with the rigid bodies of another, with the reaction
        impulses of :meth:`collect_collider_impulses`. ``None`` restores the
        particles' own model.

        Args:
            model: Model whose shapes particles collide with, on the same device.

        Raises:
            NotImplementedError: If ``model`` has particle-colliding shapes of
                unsupported types.
        """
        self._collider_model = self.model if model is None else model
        self._collider_shapes = self._find_collider_shapes()

    @property
    def collider_body_index(self) -> wp.array[wp.int32]:
        """Body of each shape of the collider model, ``-1`` for static shapes; indexed by the shape ids of
        :meth:`collect_collider_impulses`."""
        return self._collider_model.shape_body

    def collect_collider_impulses(self, state: State | None = None):
        """Return the impulses that the material exerted on the collider shapes during the last :meth:`step`.

        One entry per grid node: the impulse [N s] that the node exerted on
        the shapes it touched, summed over the substeps of the step, the
        node's world position, and the shape of its last contact, or ``-1``
        for nodes without contact. Dividing the impulses by the step's ``dt``
        gives mean forces; their moments about a body's center of mass follow
        from the positions. Returns views of internal arrays that the next
        step overwrites, without host synchronization.

        Args:
            state: Ignored; for interface compatibility with
                :meth:`SolverImplicitMPM.collect_collider_impulses`.

        Returns:
            Tuple of impulses (``wp.array`` of ``wp.vec3``), positions
            (``wp.array`` of ``wp.vec3``), and shape indices (``wp.array`` of
            ``wp.int32``) of equal length.
        """
        return (
            self._grid_impulse.flatten(),
            self._grid_node_position.flatten(),
            self._grid_impulse_shape.flatten(),
        )

    def _substep(
        self, state_in: State, state: State, attributes, colliders: ColliderData | None, dt: float, elapsed: float
    ) -> None:
        """Advance ``state`` by one substep that starts ``elapsed`` seconds into the step from ``state_in``."""
        model = self.model
        particle_f = state_in.particle_f
        material = getattr(model, _NAMESPACE)
        device = model.device
        grid = self._grid
        grid_shape = self._grid_mass.shape
        boundaries = (self._condition_lower, self._condition_upper, self._friction_lower, self._friction_upper)

        self._grid_mass.zero_()
        self._grid_momentum.zero_()
        if not self._forces_in_momentum:
            self._grid_force.zero_()
        kinematic = (self._grid_kinematic_weight, self._grid_kinematic_velocity)
        if self._grid_kinematic_weight is not None:
            self._grid_kinematic_weight.zero_()
            self._grid_kinematic_velocity.zero_()
        if colliders is not None:
            self._grid_contact.zero_()
            wp.launch(
                mark_contact_nodes,
                dim=self._particle_count,
                inputs=[grid, colliders, state.particle_q, model.particle_radius, model.particle_flags, elapsed],
                outputs=[self._grid_contact],
                device=device,
            )
        wp.launch(
            particle_to_grid,
            dim=self._particle_count,
            inputs=[
                grid,
                state.particle_q,
                state.particle_qd,
                attributes.particle_qd_grad,
                model.particle_mass,
                model.particle_radius,
                attributes.particle_volume_ratio,
                attributes.particle_stress,
                model.particle_flags,
                model.particle_world,
                particle_f,
                model.gravity,
                self._apic,
                dt / self._mass_scaling if self._forces_in_momentum else 0.0,
            ],
            outputs=[self._grid_mass, self._grid_momentum, self._grid_force, *kinematic],
            device=device,
        )
        wp.launch(
            update_grid_velocity,
            dim=grid_shape,
            inputs=[
                grid,
                self._grid_mass,
                self._grid_momentum,
                self._grid_force,
                self._grid_contact,
                dt,
                self._local_damping,
                1.0 / self._mass_scaling,
                int(self._forces_in_momentum),
                *boundaries,
                self._plane_strain_axis,
                *kinematic,
            ],
            outputs=[self._grid_velocity, self._grid_velocity_new],
            device=device,
        )
        if colliders is not None:
            self._collide_with_shapes(colliders, self._grid_velocity_new, elapsed, 1.0)
        wp.launch(
            grid_to_particle,
            dim=self._particle_count,
            inputs=[
                grid,
                self._grid_velocity,
                self._grid_velocity_new,
                model.particle_flags,
                model.particle_mass,
                dt,
                self._apic,
                self._flip_fraction,
                self._plane_strain_axis,
            ],
            outputs=[state.particle_q, state.particle_qd, attributes.particle_qd_grad, self._particle_q_new],
            device=device,
        )

        strain_velocity = self._grid_velocity_new
        if self._musl:
            self._grid_momentum.zero_()
            wp.launch(
                particle_to_grid_momentum,
                dim=self._particle_count,
                inputs=[
                    grid,
                    state.particle_q,
                    state.particle_qd,
                    attributes.particle_qd_grad,
                    model.particle_mass,
                    model.particle_flags,
                    self._apic,
                ],
                outputs=[self._grid_momentum],
                device=device,
            )
            # The integrated velocities are no longer needed; reuse their array.
            strain_velocity = self._grid_velocity
            wp.launch(
                normalize_grid_momentum,
                dim=grid_shape,
                inputs=[grid, self._grid_mass, self._grid_momentum, *boundaries, self._plane_strain_axis, *kinematic],
                outputs=[strain_velocity],
                device=device,
            )
            if colliders is not None:
                # Friction already acted on the momentum update that the particles carry.
                self._collide_with_shapes(colliders, strain_velocity, elapsed, 0.0)

        wp.launch(
            update_particle_stress,
            dim=self._particle_count,
            inputs=[
                grid,
                strain_velocity,
                model.particle_flags,
                model.particle_mass,
                material.material_model,
                material.young_modulus,
                material.poisson_ratio,
                material.friction_angle,
                material.dilatancy_angle,
                material.cohesion,
                material.tensile_strength,
                material.viscosity,
                self._particle_q_new,
                dt,
                self._max_volume_ratio,
                self._plane_strain_axis,
            ],
            outputs=[
                state.particle_q,
                state.particle_qd,
                attributes.particle_qd_grad,
                attributes.particle_stress,
                attributes.particle_plastic_strain,
                attributes.particle_volume_ratio,
            ],
            device=device,
        )

    def initialize_geostatic_stress(
        self,
        state: State,
        surface_height: float,
        *,
        k0: float | None = None,
        density: float | None = None,
    ) -> None:
        """Assign at-rest (geostatic) stresses to the simulated particles of ``state``.

        The vertical direction is that of the gravity of each particle's
        world. A particle at depth ``d`` below the horizontal surface, the
        plane at height ``surface_height`` against gravity, receives the
        vertical stress ``sigma_v = -rho |g| d`` (compression negative) and the
        horizontal stress ``sigma_h = K0 sigma_v``, with no shear stress in the
        vertical-horizontal frame. Particles above the surface and particles of
        worlds without gravity receive zero stress. ``rho`` is the bulk
        density of the overburden, uniform above each particle.

        Launches one kernel; it does not modify positions, velocities, or
        other history variables.

        Args:
            state: State whose ``explicit_mpm:particle_stress`` is overwritten.
            surface_height: Height of the ground surface along the direction
                opposite to gravity, measured from the origin [m].
            k0: Coefficient of earth pressure at rest ``sigma_h / sigma_v``.
                ``None`` uses Jaky's ``1 - sin(phi)`` (Jaky 1944) with each
                particle's ``explicit_mpm:friction_angle``.
            density: Bulk density of the overburden [kg/m^3]. ``None`` uses
                each particle's current density, its mass over its current volume.

        Raises:
            ValueError: If ``surface_height`` is not finite, ``k0`` or
                ``density`` is negative or not finite, or the state lacks the
                ``explicit_mpm`` attributes.
        """
        if not math.isfinite(surface_height):
            raise ValueError(f"surface_height must be finite, got {surface_height}.")
        for name, value in (("k0", k0), ("density", density)):
            if value is not None and not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be nonnegative and finite, got {value}.")
        attributes = self._state_attributes(state)
        model = self.model
        wp.launch(
            initialize_geostatic_stress,
            dim=self._particle_count,
            inputs=[
                state.particle_q,
                model.particle_mass,
                model.particle_radius,
                attributes.particle_volume_ratio,
                model.particle_flags,
                model.particle_world,
                getattr(model, _NAMESPACE).friction_angle,
                model.gravity,
                float(surface_height),
                -1.0 if k0 is None else float(k0),
                -1.0 if density is None else float(density),
            ],
            outputs=[attributes.particle_stress],
            device=model.device,
        )

    @override
    def reset(
        self,
        state: State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: StateFlags | int | None = None,
    ) -> None:
        """Clear the particle history of all or selected worlds.

        When ``flags`` is ``None`` or includes :attr:`~newton.StateFlags.PARTICLE_Q`
        or :attr:`~newton.StateFlags.PARTICLE_QD`, sets
        ``explicit_mpm:particle_stress``, ``particle_plastic_strain``, and
        ``particle_qd_grad`` to zero and ``particle_volume_ratio`` to one.
        Positions and velocities are left to the caller. Reassign initial
        stresses afterward, for example with :meth:`initialize_geostatic_stress`.

        Args:
            state: State whose history is modified in place.
            world_mask: Optional boolean mask of shape ``(model.world_count + 1,)``
                selecting the worlds to reset; the final entry selects global
                particles. ``None`` resets all particles.
            flags: Optional :class:`~newton.StateFlags` bitmask.
        """
        world_mask = self._normalize_reset_world_mask(world_mask)
        if flags is not None and not int(flags) & int(StateFlags.PARTICLE):
            return
        attributes = self._state_attributes(state)
        wp.launch(
            reset_particle_history,
            dim=self._particle_count,
            inputs=[self.model.particle_world, world_mask],
            outputs=[
                attributes.particle_stress,
                attributes.particle_plastic_strain,
                attributes.particle_qd_grad,
                attributes.particle_volume_ratio,
            ],
            device=self.model.device,
        )

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        """Validate edited particle data and update the critical time step.

        ``ModelFlags.PARTICLE_PROPERTIES`` revalidates the masses, radii,
        flags, and ``explicit_mpm`` material parameters of the simulated
        particles and recomputes :attr:`critical_time_step`, which sets the
        number of substeps of later steps. ``ModelFlags.SHAPE_PROPERTIES`` and
        ``ModelFlags.SHAPE_TYPE_AND_SOURCE`` reselect the shapes that particles
        collide with from the shape flags, worlds, and types. Both read arrays
        on the host, so they cannot be captured in a CUDA graph. Gravity, shape
        geometry and friction, and other model arrays are read at every step
        and need no notification.

        Raises:
            ValueError: If the edited particle data is invalid.
            RuntimeError: If ``model.particle_count`` changed after construction.
        """
        if flags & ModelFlags.PARTICLE_PROPERTIES:
            self._raise_if_kinematic_particles()
            self._validate_particles()
            self._critical_time_step = self._compute_critical_time_step()
            self._allocate_kinematic_grid()
        if flags & _SHAPE_FLAGS:
            self._collider_shapes = self._find_collider_shapes()

    @override
    def _non_graphable_model_flags(self) -> int:
        return int(ModelFlags.PARTICLE_PROPERTIES | _SHAPE_FLAGS)
