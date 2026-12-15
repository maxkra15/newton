# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Grid and particle kernels of the explicit MPM solver.

The background grid is a dense, uniform box of cells of size ``h``. Velocities
are interpolated with tensor products of quadratic B-splines on a clamped
(open) knot vector whose knots are the cell faces, with three coinciding knots
at each domain face (de Boor 1978; Piegl & Tiller 1997). Along an axis with
``n`` cells this gives ``n + 2`` basis functions: interior ones are the uniform
quadratic B-splines centered at cell centers, and the first and last ones are
interpolatory at the domain faces. The basis is a partition of unity that
reproduces linear fields inside the domain, and the velocity at a face equals
the value of its boundary node, so boundary conditions act exactly at the
walls. Each node's position is its Greville abscissa: the face for boundary
nodes and the cell center otherwise.

References:
    - C. de Boor (1978). A Practical Guide to Splines. Springer.
    - L. Piegl, W. Tiller (1997). The NURBS Book, 2nd ed. Springer.
    - M. Steffen, R. M. Kirby, M. Berzins (2008). Analysis and reduction of
      quadrature errors in the material point method (MPM). International
      Journal for Numerical Methods in Engineering 76(6), 922-948.
    - C. Jiang, C. Schroeder, A. Selle, J. Teran, A. Stomakhin (2015). The
      affine particle-in-cell method. ACM Transactions on Graphics 34(4), 51.
    - P. A. Cundall (1987). Distinct element models of rock and soil
      structure. In: E. T. Brown (ed.), Analytical and Computational Methods
      in Engineering Rock Mechanics, 129-163. Allen & Unwin.
"""

from __future__ import annotations

import warp as wp

from ...geometry import GeoType, ParticleFlags
from ...geometry.kernels import (
    mesh_query_point_sign,
    resolve_mesh_sign_method,
    sdf_box,
    sdf_box_grad,
    sdf_capsule,
    sdf_capsule_grad,
    sdf_cone,
    sdf_cone_grad,
    sdf_cylinder,
    sdf_cylinder_grad,
    sdf_ellipsoid,
    sdf_ellipsoid_grad,
    sdf_sphere,
    sdf_sphere_grad,
)
from ...math import velocity_at_point
from .mohr_coulomb import elastic_trial_stress, return_to_yield_surface, viscoplastic_relaxation

BOUNDARY_FREE = wp.constant(0)
BOUNDARY_FIXED = wp.constant(1)
BOUNDARY_SLIP = wp.constant(2)
BOUNDARY_FRICTION = wp.constant(3)

_MIN_APIC_INERTIA = wp.constant(1.0e-6)
"""Lower bound of the APIC inertia tensor diagonal, relative to the squared cell size."""

_CONTACT_RADIUS_FACTOR = wp.constant(1.5)
"""Particles closer to a collider than this factor times their radius touch it."""

_CONTACT_SUPPORT = wp.constant(1.0)
"""Distance from a collider, in cells, within which grid nodes of touching material take part in its contact.

The contact force of material resting on a shape spreads over the nodes whose
basis functions overlap the shape surface. One cell keeps the stresses of
material placed in equilibrium on a shape within a few percent on average,
while letting the material next to the shape compress under load.
"""


@wp.struct
class GridData:
    """Dense background grid geometry."""

    lower: wp.vec3
    """Lower domain corner [m]."""
    cell_size: float
    """Cell size [m]."""
    inv_cell_size: float
    """Inverse cell size [1/m]."""
    cell_counts: wp.vec3i
    """Number of cells along each axis; the node counts are two larger."""


@wp.func
def _axis_basis(xi: float, cell_count: int):
    """Evaluate the clamped quadratic B-splines that are nonzero at grid coordinate ``xi``.

    Args:
        xi: Coordinate along the axis in cell units from the lower domain face.
        cell_count: Number of cells along the axis. A single cell, allowed
            only along the plane-strain axis, uses the quadratic Bernstein
            polynomials of the knots 0, 0, 0, 1, 1, 1.

    Returns:
        The first node index, the three weights, their derivatives with
        respect to ``xi``, and the three node positions in cell units.
    """
    x = wp.clamp(xi, 0.0, float(cell_count))
    c = wp.clamp(int(wp.floor(x)), 0, cell_count - 1)
    t = x - float(c)
    s = 1.0 - t
    if cell_count == 1:
        return 0, wp.vec3(s * s, 2.0 * s * t, t * t), wp.vec3(-2.0 * s, 2.0 * (s - t), 2.0 * t), wp.vec3(0.0, 0.5, 1.0)
    w = wp.vec3(0.5 * s * s, 0.75 - (t - 0.5) * (t - 0.5), 0.5 * t * t)
    dw = wp.vec3(-s, 1.0 - 2.0 * t, t)
    pos = wp.vec3(float(c) - 0.5, float(c) + 0.5, float(c) + 1.5)
    if c == 0:
        # Knots 0, 0, 0, 1: the face node is interpolatory, the next one is modified.
        w[0] = s * s
        w[1] = t * (2.0 - 1.5 * t)
        dw[0] = -2.0 * s
        dw[1] = 2.0 - 3.0 * t
        pos[0] = 0.0
    if c == cell_count - 1:
        w[2] = t * t
        w[1] = s * (2.0 - 1.5 * s)
        dw[2] = 2.0 * t
        dw[1] = 1.0 - 3.0 * t
        pos[2] = float(cell_count)
    return c, w, dw, pos


@wp.func
def _grid_coordinates(grid: GridData, x: wp.vec3):
    return (x - grid.lower) * grid.inv_cell_size


@wp.func
def _node_coordinate(node: int, cell_count: int):
    """Greville abscissa of a node along an axis, in cell units."""
    if node == 0:
        return 0.0
    if node == cell_count + 1:
        return float(cell_count)
    return float(node) - 0.5


@wp.func
def _plane_strain_vector(v: wp.vec3, axis: int):
    """Zero the component of a velocity along the plane-strain axis; a negative axis leaves it unchanged."""
    if axis >= 0:
        v[axis] = 0.0
    return v


@wp.func
def _plane_strain_matrix(m: wp.mat33, axis: int):
    """Zero the row and column of a velocity gradient along the plane-strain axis.

    The row holds the gradient of the out-of-plane velocity, the column the
    out-of-plane derivatives of the in-plane velocity; both vanish in plane strain.
    """
    if axis >= 0:
        for k in range(3):
            m[axis, k] = 0.0
            m[k, axis] = 0.0
    return m


@wp.func
def particle_volume(radius: float, volume_ratio: float):
    """Current particle volume [m^3] of a particle that fills a cube of edge ``2 * radius``."""
    edge = 2.0 * radius
    return edge * edge * edge * volume_ratio


@wp.func
def _is_simulated(flags: wp.int32):
    return (flags & ParticleFlags.ACTIVE) != 0


@wp.kernel
def particle_to_grid(
    grid: GridData,
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
    particle_qd_grad: wp.array[wp.mat33],
    particle_mass: wp.array[float],
    particle_radius: wp.array[float],
    particle_volume_ratio: wp.array[float],
    particle_stress: wp.array[wp.mat33],
    particle_flags: wp.array[wp.int32],
    particle_world: wp.array[wp.int32],
    particle_f: wp.array[wp.vec3],
    gravity: wp.array[wp.vec3],
    apic: int,
    impulse_dt: float,
    grid_mass: wp.array3d[float],
    grid_momentum: wp.array3d[wp.vec3],
    grid_force: wp.array3d[wp.vec3],
    grid_kinematic_weight: wp.array3d[float],
    grid_kinematic_velocity: wp.array3d[wp.vec3],
):
    """Scatter particle mass, momentum, and internal and external forces to the grid.

    A positive ``impulse_dt`` adds the force impulse over that time to the
    momentum instead of scattering the forces, which saves three of seven
    atomic additions per node when no step needs the forces separately.
    Kinematic (zero-mass) particles scatter their weighted velocity to the
    kinematic arrays instead, which are empty when the model has none.
    """
    p = wp.tid()
    if not _is_simulated(particle_flags[p]):
        return

    xi = _grid_coordinates(grid, particle_q[p])
    cx, wx, dwx, px = _axis_basis(xi[0], grid.cell_counts[0])
    cy, wy, dwy, py = _axis_basis(xi[1], grid.cell_counts[1])
    cz, wz, dwz, pz = _axis_basis(xi[2], grid.cell_counts[2])

    mass = particle_mass[p]
    velocity = particle_qd[p]
    affine = wp.mat33(0.0)
    if apic != 0:
        affine = particle_qd_grad[p]
    if mass <= 0.0:
        if grid_kinematic_weight:
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        w = wx[i] * wy[j] * wz[k]
                        offset = wp.vec3(px[i] - xi[0], py[j] - xi[1], pz[k] - xi[2]) * grid.cell_size
                        wp.atomic_add(grid_kinematic_weight, cx + i, cy + j, cz + k, w)
                        wp.atomic_add(grid_kinematic_velocity, cx + i, cy + j, cz + k, w * (velocity + affine * offset))
        return
    # Internal force -V sigma grad(N) and the external force distributed with N.
    stress_volume = particle_stress[p] * (
        -particle_volume(particle_radius[p], particle_volume_ratio[p]) * grid.inv_cell_size
    )
    external = mass * gravity[particle_world[p]]
    if particle_f:
        external += particle_f[p]

    for i in range(3):
        for j in range(3):
            for k in range(3):
                w = wx[i] * wy[j] * wz[k]
                grad = wp.vec3(dwx[i] * wy[j] * wz[k], wx[i] * dwy[j] * wz[k], wx[i] * wy[j] * dwz[k])
                offset = wp.vec3(px[i] - xi[0], py[j] - xi[1], pz[k] - xi[2]) * grid.cell_size
                momentum = (w * mass) * (velocity + affine * offset)
                force = w * external + stress_volume * grad
                wp.atomic_add(grid_mass, cx + i, cy + j, cz + k, w * mass)
                if impulse_dt > 0.0:
                    wp.atomic_add(grid_momentum, cx + i, cy + j, cz + k, momentum + impulse_dt * force)
                else:
                    wp.atomic_add(grid_momentum, cx + i, cy + j, cz + k, momentum)
                    wp.atomic_add(grid_force, cx + i, cy + j, cz + k, force)


@wp.func
def _face_condition(
    node: wp.vec3i,
    axis: int,
    cell_counts: wp.vec3i,
    condition_lower: wp.vec3i,
    condition_upper: wp.vec3i,
):
    """Condition of the domain face along ``axis`` that contains a node, and its inward normal sign."""
    if node[axis] == 0:
        return condition_lower[axis], 1.0
    if node[axis] == cell_counts[axis] + 1:
        return condition_upper[axis], -1.0
    return BOUNDARY_FREE, 0.0


@wp.func
def apply_domain_boundaries(
    v: wp.vec3,
    node: wp.vec3i,
    cell_counts: wp.vec3i,
    condition_lower: wp.vec3i,
    condition_upper: wp.vec3i,
    friction_lower: wp.vec3,
    friction_upper: wp.vec3,
    friction_scale: float,
):
    """Apply the conditions of all domain faces that contain a node.

    Normal constraints of all faces apply first. Coulomb friction then
    reduces the remaining velocity, tangential to the walls in contact, by the
    sum of their friction coefficients times the removed normal velocities, so
    that edge and corner nodes do not depend on the order of the faces.
    ``friction_scale`` zero applies the normal constraints only.
    """
    fixed = bool(False)
    friction_capacity = float(0.0)
    for axis in range(3):
        condition, inward = _face_condition(node, axis, cell_counts, condition_lower, condition_upper)
        vn = inward * v[axis]
        if condition == BOUNDARY_FIXED:
            fixed = True
        elif condition == BOUNDARY_SLIP:
            v[axis] = 0.0
        elif condition == BOUNDARY_FRICTION and vn < 0.0:
            v[axis] = 0.0
            friction = friction_lower[axis]
            if inward < 0.0:
                friction = friction_upper[axis]
            friction_capacity += friction * (-vn)
    if fixed:
        return wp.vec3(0.0)
    speed = wp.length(v)
    if friction_capacity > 0.0 and speed > 0.0:
        v = v * wp.max(0.0, 1.0 - friction_scale * friction_capacity / speed)
    return v


@wp.func
def _kinematic_velocity(
    grid_kinematic_weight: wp.array3d[float],
    grid_kinematic_velocity: wp.array3d[wp.vec3],
    i: int,
    j: int,
    k: int,
    plane_strain_axis: int,
    grid_velocity: wp.array3d[wp.vec3],
):
    """Write the prescribed velocity of a node that kinematic particles touch and return whether there is one."""
    prescribed = bool(False)
    if grid_kinematic_weight:
        weight = grid_kinematic_weight[i, j, k]
        if weight > 0.0:
            v = grid_kinematic_velocity[i, j, k] / weight
            grid_velocity[i, j, k] = _plane_strain_vector(v, plane_strain_axis)
            prescribed = True
    return prescribed


@wp.kernel
def update_grid_velocity(
    grid: GridData,
    grid_mass: wp.array3d[float],
    grid_momentum: wp.array3d[wp.vec3],
    grid_force: wp.array3d[wp.vec3],
    grid_contact: wp.array3d[wp.int32],
    dt: float,
    local_damping: float,
    inv_mass_scaling: float,
    forces_in_momentum: int,
    condition_lower: wp.vec3i,
    condition_upper: wp.vec3i,
    friction_lower: wp.vec3,
    friction_upper: wp.vec3,
    plane_strain_axis: int,
    grid_kinematic_weight: wp.array3d[float],
    grid_kinematic_velocity: wp.array3d[wp.vec3],
    grid_velocity: wp.array3d[wp.vec3],
    grid_velocity_new: wp.array3d[wp.vec3],
):
    """Integrate the nodal momentum with local damping and apply the domain-face conditions.

    With ``forces_in_momentum``, the momentum already includes the force
    impulse and the grid force array is not read. Local damping skips the
    components normal to the slip and fixed faces of a node, and nodes on
    friction faces or in contact with shapes: damping their forces would
    change the Coulomb friction limits. Nodes that kinematic particles touch
    take their weighted mean velocity, as if those particles had infinite mass.
    """
    i, j, k = wp.tid()
    if _kinematic_velocity(grid_kinematic_weight, grid_kinematic_velocity, i, j, k, plane_strain_axis, grid_velocity):
        grid_velocity_new[i, j, k] = grid_velocity[i, j, k]
        return
    mass = grid_mass[i, j, k]
    if mass <= 0.0:
        grid_velocity[i, j, k] = wp.vec3(0.0)
        grid_velocity_new[i, j, k] = wp.vec3(0.0)
        return

    node = wp.vec3i(i, j, k)
    v = grid_momentum[i, j, k] / mass
    v_new = v
    if forces_in_momentum == 0:
        f = grid_force[i, j, k]
        damped = local_damping > 0.0 and grid_contact[i, j, k] == 0
        free_axes = wp.vec3(1.0)
        for axis in range(3):
            condition, _inward = _face_condition(node, axis, grid.cell_counts, condition_lower, condition_upper)
            if condition == BOUNDARY_FRICTION:
                damped = False
            elif condition != BOUNDARY_FREE:
                free_axes[axis] = 0.0
        if damped:
            # Cundall's local damping opposes the velocity with a fraction of the unbalanced force.
            for axis in range(3):
                if free_axes[axis] > 0.0 and v[axis] != 0.0:
                    f[axis] = f[axis] - local_damping * wp.abs(f[axis]) * wp.sign(v[axis])
        v_new = v + f * (dt * inv_mass_scaling / mass)
    grid_velocity[i, j, k] = _plane_strain_vector(v, plane_strain_axis)
    v_new = apply_domain_boundaries(
        v_new,
        node,
        grid.cell_counts,
        condition_lower,
        condition_upper,
        friction_lower,
        friction_upper,
        1.0,
    )
    grid_velocity_new[i, j, k] = _plane_strain_vector(v_new, plane_strain_axis)


@wp.func
def _shape_distance(
    geo_type: int, scale: wp.vec3, source: wp.handle, mesh_properties: int, x: wp.vec3, max_distance: float
):
    """Signed distance and outward normal of a point in a shape's frame, positive outside.

    Planes are solid below their surface, within their extent when both
    extents are positive and everywhere otherwise, as in Newton's plane
    distance. Meshes take the inside/outside sign method of Newton's particle
    contacts; points farther than ``max_distance`` from a mesh count as outside.
    """
    d = float(1.0e10)
    n = wp.vec3(0.0, 0.0, 1.0)
    if geo_type == GeoType.PLANE:
        finite = scale[0] > 0.0 and scale[1] > 0.0
        if not finite or (wp.abs(x[0]) <= 0.5 * scale[0] and wp.abs(x[1]) <= 0.5 * scale[1]):
            d = x[2]
    elif geo_type == GeoType.SPHERE:
        d = sdf_sphere(x, scale[0])
        n = sdf_sphere_grad(x, scale[0])
    elif geo_type == GeoType.BOX:
        d = sdf_box(x, scale[0], scale[1], scale[2])
        n = sdf_box_grad(x, scale[0], scale[1], scale[2])
    elif geo_type == GeoType.CAPSULE:
        d = sdf_capsule(x, scale[0], scale[1], 2)
        n = sdf_capsule_grad(x, scale[0], scale[1], 2)
    elif geo_type == GeoType.CYLINDER:
        d = sdf_cylinder(x, scale[0], scale[1], 2, -1.0, scale[2])
        n = sdf_cylinder_grad(x, scale[0], scale[1], 2, -1.0, scale[2])
    elif geo_type == GeoType.CONE:
        d = sdf_cone(x, scale[0], scale[1], 2)
        n = sdf_cone_grad(x, scale[0], scale[1], 2)
    elif geo_type == GeoType.ELLIPSOID:
        d = sdf_ellipsoid(x, scale)
        n = sdf_ellipsoid_grad(x, scale)
    elif geo_type == GeoType.MESH or geo_type == GeoType.CONVEX_MESH:
        min_scale = wp.min(wp.min(wp.abs(scale[0]), wp.abs(scale[1])), wp.abs(scale[2]))
        query = mesh_query_point_sign(
            source, wp.cw_div(x, scale), max_distance / min_scale, resolve_mesh_sign_method(mesh_properties)
        )
        if query.result:
            closest = wp.cw_mul(wp.mesh_eval_position(source, query.face, query.u, query.v), scale)
            delta = x - closest
            d = wp.length(delta) * query.sign
            n = wp.normalize(delta) * query.sign
    return d, n


@wp.struct
class ColliderData:
    """Shapes that particles collide with, and the body state that moves them."""

    shapes: wp.array[wp.int32]
    """Indices of the collider shapes."""
    shape_body: wp.array[wp.int32]
    shape_transform: wp.array[wp.transform]
    shape_type: wp.array[wp.int32]
    shape_scale: wp.array[wp.vec3]
    shape_source_ptr: wp.array[wp.handle]
    shape_mesh_properties: wp.array[wp.int32]
    shape_collision_radius: wp.array[float]
    shape_material_mu: wp.array[float]
    body_q: wp.array[wp.transform]
    body_qd: wp.array[wp.spatial_vector]
    body_com: wp.array[wp.vec3]


@wp.func
def _collider_contact(colliders: ColliderData, collider: int, x: wp.vec3, elapsed: float, margin: float):
    """Signed distance [m], outward world normal, and velocity [m/s] of a collider shape at ``x``.

    Body shapes move rigidly with the body twist about its center of mass,
    advanced ``elapsed`` seconds from the body pose. Points farther than
    ``margin`` outside the shape's bounding sphere report a large distance.
    """
    shape = colliders.shapes[collider]
    body = colliders.shape_body[shape]
    pose = colliders.shape_transform[shape]
    velocity = wp.vec3(0.0)
    if body >= 0:
        body_pose = colliders.body_q[body]
        twist = colliders.body_qd[body]
        angular = wp.spatial_bottom(twist)
        com = wp.transform_point(body_pose, colliders.body_com[body])
        angle = wp.length(angular) * elapsed
        rotation = wp.quat_identity()
        if angle > 0.0:
            rotation = wp.quat_from_axis_angle(wp.normalize(angular), angle)
        new_com = com + wp.spatial_top(twist) * elapsed
        body_pose = wp.transform(
            new_com + wp.quat_rotate(rotation, wp.transform_get_translation(body_pose) - com),
            rotation * wp.transform_get_rotation(body_pose),
        )
        pose = wp.transform_multiply(body_pose, pose)
        velocity = velocity_at_point(twist, x - new_com)
    geo_type = colliders.shape_type[shape]
    radius = colliders.shape_collision_radius[shape]
    # Primitives are centered on their origin; mesh bounding spheres are centered on the mesh's
    # local bounds, so meshes rely on the bounded distance query instead.
    is_mesh = geo_type == GeoType.MESH or geo_type == GeoType.CONVEX_MESH
    if (
        geo_type != GeoType.PLANE
        and not is_mesh
        and wp.length(x - wp.transform_get_translation(pose)) > radius + margin
    ):
        return float(1.0e10), wp.vec3(0.0, 0.0, 1.0), velocity
    local = wp.transform_point(wp.transform_inverse(pose), x)
    d, n = _shape_distance(
        geo_type,
        colliders.shape_scale[shape],
        colliders.shape_source_ptr[shape],
        colliders.shape_mesh_properties[shape],
        local,
        2.0 * radius + margin,
    )
    return d, wp.transform_vector(pose, n), velocity


@wp.kernel
def mark_contact_nodes(
    grid: GridData,
    colliders: ColliderData,
    particle_q: wp.array[wp.vec3],
    particle_radius: wp.array[float],
    particle_flags: wp.array[wp.int32],
    elapsed: float,
    grid_contact: wp.array3d[wp.int32],
):
    """Flag the grid nodes that carry particles touching a collider shape."""
    p = wp.tid()
    if not _is_simulated(particle_flags[p]):
        return
    x = particle_q[p]
    reach = _CONTACT_RADIUS_FACTOR * particle_radius[p]
    touching = bool(False)
    for c in range(colliders.shapes.shape[0]):
        d, _normal, _velocity = _collider_contact(colliders, c, x, elapsed, reach)
        if d < reach:
            touching = True
    if not touching:
        return
    xi = _grid_coordinates(grid, x)
    cx, _wx, _dwx, _px = _axis_basis(xi[0], grid.cell_counts[0])
    cy, _wy, _dwy, _py = _axis_basis(xi[1], grid.cell_counts[1])
    cz, _wz, _dwz, _pz = _axis_basis(xi[2], grid.cell_counts[2])
    for i in range(3):
        for j in range(3):
            for k in range(3):
                grid_contact[cx + i, cy + j, cz + k] = 1


@wp.kernel
def collide_grid_with_shapes(
    grid: GridData,
    grid_mass: wp.array3d[float],
    grid_contact: wp.array3d[wp.int32],
    colliders: ColliderData,
    elapsed: float,
    friction_scale: float,
    plane_strain_axis: int,
    grid_velocity: wp.array3d[wp.vec3],
    grid_impulse: wp.array3d[wp.vec3],
    grid_impulse_shape: wp.array3d[wp.int32],
):
    """Stop grid nodes of touching material from moving into collider shapes, with Coulomb friction.

    Only nodes flagged by :func:`mark_contact_nodes` and within
    ``_CONTACT_SUPPORT`` cells of the shape surface take part. Detecting
    contact from the particles keeps approaching material from stopping
    before it reaches the shape; including nodes outside the shape spreads the
    contact force of resting material over the nodes whose basis functions
    overlap the surface. ``friction_scale`` zero applies the normal constraint only.

    Non-empty ``grid_impulse`` accumulates the impulse that each node exerts
    on the shapes, the nodal mass times the velocity the contacts remove, and
    ``grid_impulse_shape`` records the shape of the node's last contact.
    """
    i, j, k = wp.tid()
    if grid_mass[i, j, k] <= 0.0 or grid_contact[i, j, k] == 0:
        return
    x = grid.lower + grid.cell_size * wp.vec3(
        _node_coordinate(i, grid.cell_counts[0]),
        _node_coordinate(j, grid.cell_counts[1]),
        _node_coordinate(k, grid.cell_counts[2]),
    )
    v = grid_velocity[i, j, k]
    band = _CONTACT_SUPPORT * grid.cell_size
    for c in range(colliders.shapes.shape[0]):
        d, normal, shape_velocity = _collider_contact(colliders, c, x, elapsed, band)
        if d >= band:
            continue
        relative = v - shape_velocity
        vn = wp.dot(relative, normal)
        if vn < 0.0:
            vt = relative - vn * normal
            vt_norm = wp.length(vt)
            if vt_norm > 0.0:
                vt = vt * wp.max(
                    0.0, 1.0 + friction_scale * colliders.shape_material_mu[colliders.shapes[c]] * vn / vt_norm
                )
            v_contact = shape_velocity + vt
            if grid_impulse:
                grid_impulse[i, j, k] += grid_mass[i, j, k] * (v - v_contact)
                grid_impulse_shape[i, j, k] = colliders.shapes[c]
            v = v_contact
    grid_velocity[i, j, k] = _plane_strain_vector(v, plane_strain_axis)


@wp.kernel
def grid_to_particle(
    grid: GridData,
    grid_velocity: wp.array3d[wp.vec3],
    grid_velocity_new: wp.array3d[wp.vec3],
    particle_flags: wp.array[wp.int32],
    particle_mass: wp.array[float],
    dt: float,
    apic: int,
    flip_fraction: float,
    plane_strain_axis: int,
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
    particle_qd_grad: wp.array[wp.mat33],
    particle_q_new: wp.array[wp.vec3],
):
    """Gather particle velocities and affine velocities and advect the particle positions.

    Kinematic (zero-mass) particles keep their velocity and move with it.
    """
    p = wp.tid()
    if not _is_simulated(particle_flags[p]):
        return

    x = particle_q[p]
    if particle_mass[p] <= 0.0:
        particle_q_new[p] = x + dt * particle_qd[p]
        return
    xi = _grid_coordinates(grid, x)
    cx, wx, _dwx, px = _axis_basis(xi[0], grid.cell_counts[0])
    cy, wy, _dwy, py = _axis_basis(xi[1], grid.cell_counts[1])
    cz, wz, _dwz, pz = _axis_basis(xi[2], grid.cell_counts[2])

    v_pic = wp.vec3(0.0)
    dv = wp.vec3(0.0)
    b = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                w = wx[i] * wy[j] * wz[k]
                v_node = grid_velocity_new[cx + i, cy + j, cz + k]
                offset = wp.vec3(px[i] - xi[0], py[j] - xi[1], pz[k] - xi[2]) * grid.cell_size
                v_pic += w * v_node
                dv += w * (v_node - grid_velocity[cx + i, cy + j, cz + k])
                b += wp.outer(w * v_node, offset)

    if apic != 0:
        # B D^-1 with the diagonal inertia D of the tensor-product basis (Jiang et al. 2015).
        inertia = wp.vec3(0.0)
        for i in range(3):
            inertia[0] += wx[i] * (px[i] - xi[0]) * (px[i] - xi[0])
            inertia[1] += wy[i] * (py[i] - xi[1]) * (py[i] - xi[1])
            inertia[2] += wz[i] * (pz[i] - xi[2]) * (pz[i] - xi[2])
        h2 = grid.cell_size * grid.cell_size
        inv_inertia = wp.vec3(
            1.0 / (wp.max(inertia[0], _MIN_APIC_INERTIA) * h2),
            1.0 / (wp.max(inertia[1], _MIN_APIC_INERTIA) * h2),
            1.0 / (wp.max(inertia[2], _MIN_APIC_INERTIA) * h2),
        )
        particle_qd_grad[p] = _plane_strain_matrix(b * wp.diag(inv_inertia), plane_strain_axis)

    particle_qd[p] = _plane_strain_vector(
        (1.0 - flip_fraction) * v_pic + flip_fraction * (particle_qd[p] + dv), plane_strain_axis
    )
    particle_q_new[p] = x + dt * v_pic


@wp.kernel
def particle_to_grid_momentum(
    grid: GridData,
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
    particle_qd_grad: wp.array[wp.mat33],
    particle_mass: wp.array[float],
    particle_flags: wp.array[wp.int32],
    apic: int,
    grid_momentum: wp.array3d[wp.vec3],
):
    """Scatter the updated particle momentum to the grid for the modified update-stress-last scheme."""
    p = wp.tid()
    if not _is_simulated(particle_flags[p]):
        return

    xi = _grid_coordinates(grid, particle_q[p])
    cx, wx, _dwx, px = _axis_basis(xi[0], grid.cell_counts[0])
    cy, wy, _dwy, py = _axis_basis(xi[1], grid.cell_counts[1])
    cz, wz, _dwz, pz = _axis_basis(xi[2], grid.cell_counts[2])

    mass = particle_mass[p]
    velocity = particle_qd[p]
    affine = wp.mat33(0.0)
    if apic != 0:
        affine = particle_qd_grad[p]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                w = wx[i] * wy[j] * wz[k]
                offset = wp.vec3(px[i] - xi[0], py[j] - xi[1], pz[k] - xi[2]) * grid.cell_size
                wp.atomic_add(grid_momentum, cx + i, cy + j, cz + k, (w * mass) * (velocity + affine * offset))


@wp.kernel
def normalize_grid_momentum(
    grid: GridData,
    grid_mass: wp.array3d[float],
    grid_momentum: wp.array3d[wp.vec3],
    condition_lower: wp.vec3i,
    condition_upper: wp.vec3i,
    friction_lower: wp.vec3,
    friction_upper: wp.vec3,
    plane_strain_axis: int,
    grid_kinematic_weight: wp.array3d[float],
    grid_kinematic_velocity: wp.array3d[wp.vec3],
    grid_velocity: wp.array3d[wp.vec3],
):
    """Convert remapped nodal momentum to velocity and apply the normal constraints of the domain faces.

    Friction already acted on the momentum update that the particles carry,
    so it is not applied to the remapped velocities again. Nodes that
    kinematic particles touch keep the prescribed velocity.
    """
    i, j, k = wp.tid()
    if _kinematic_velocity(grid_kinematic_weight, grid_kinematic_velocity, i, j, k, plane_strain_axis, grid_velocity):
        return
    mass = grid_mass[i, j, k]
    if mass <= 0.0:
        grid_velocity[i, j, k] = wp.vec3(0.0)
        return
    v = apply_domain_boundaries(
        grid_momentum[i, j, k] / mass,
        wp.vec3i(i, j, k),
        grid.cell_counts,
        condition_lower,
        condition_upper,
        friction_lower,
        friction_upper,
        0.0,
    )
    grid_velocity[i, j, k] = _plane_strain_vector(v, plane_strain_axis)


@wp.kernel
def update_particle_stress(
    grid: GridData,
    grid_velocity: wp.array3d[wp.vec3],
    particle_flags: wp.array[wp.int32],
    particle_mass: wp.array[float],
    material_model: wp.array[wp.int32],
    young_modulus: wp.array[float],
    poisson_ratio: wp.array[float],
    friction_angle: wp.array[float],
    dilatancy_angle: wp.array[float],
    cohesion: wp.array[float],
    tensile_strength: wp.array[float],
    viscosity: wp.array[float],
    particle_q_new: wp.array[wp.vec3],
    dt: float,
    max_volume_ratio: float,
    plane_strain_axis: int,
    particle_q: wp.array[wp.vec3],
    particle_qd: wp.array[wp.vec3],
    particle_qd_grad: wp.array[wp.mat33],
    particle_stress: wp.array[wp.mat33],
    particle_plastic_strain: wp.array[float],
    particle_volume_ratio: wp.array[float],
):
    """Update stress and volume from the grid velocity gradient, then move the particles.

    Volume ratios stop growing at ``max_volume_ratio``, which bounds the
    stiffness of dilated particles (see ``SolverExplicitMPM.Config.max_volume_ratio``).

    Particles that would leave the domain stay on its faces and lose their
    outward velocity component, including the matching row of their affine
    velocity, so that they do not keep driving the face nodes outward.
    """
    p = wp.tid()
    if not _is_simulated(particle_flags[p]):
        return
    if particle_mass[p] <= 0.0:
        particle_q[p] = particle_q_new[p]
        return

    xi = _grid_coordinates(grid, particle_q[p])
    cx, wx, dwx, _px = _axis_basis(xi[0], grid.cell_counts[0])
    cy, wy, dwy, _py = _axis_basis(xi[1], grid.cell_counts[1])
    cz, wz, dwz, _pz = _axis_basis(xi[2], grid.cell_counts[2])

    velocity_gradient = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                grad = wp.vec3(dwx[i] * wy[j] * wz[k], wx[i] * dwy[j] * wz[k], wx[i] * wy[j] * dwz[k])
                velocity_gradient += wp.outer(grid_velocity[cx + i, cy + j, cz + k], grad)
    velocity_gradient = _plane_strain_matrix(velocity_gradient * grid.inv_cell_size, plane_strain_axis)

    trial = elastic_trial_stress(particle_stress[p], velocity_gradient, dt, young_modulus[p], poisson_ratio[p])
    returned, plastic_strain = return_to_yield_surface(
        trial,
        material_model[p],
        young_modulus[p],
        poisson_ratio[p],
        friction_angle[p],
        dilatancy_angle[p],
        cohesion[p],
        tensile_strength[p],
    )
    stress, plastic_strain = viscoplastic_relaxation(
        trial, returned, plastic_strain, dt, viscosity[p], young_modulus[p], poisson_ratio[p]
    )
    particle_stress[p] = stress
    particle_plastic_strain[p] += plastic_strain
    identity = wp.identity(n=3, dtype=float)
    volume_ratio = particle_volume_ratio[p] * wp.max(wp.determinant(identity + dt * velocity_gradient), 1.0e-6)
    particle_volume_ratio[p] = wp.min(volume_ratio, wp.max(max_volume_ratio, particle_volume_ratio[p]))

    upper = (
        grid.lower
        + wp.vec3(float(grid.cell_counts[0]), float(grid.cell_counts[1]), float(grid.cell_counts[2])) * grid.cell_size
    )
    x = particle_q_new[p]
    v = particle_qd[p]
    affine = particle_qd_grad[p]
    clamped = bool(False)
    for axis in range(3):
        outward = 0.0
        if x[axis] < grid.lower[axis]:
            x[axis] = grid.lower[axis]
            outward = -1.0
        elif x[axis] > upper[axis]:
            x[axis] = upper[axis]
            outward = 1.0
        if outward != 0.0 and outward * v[axis] > 0.0:
            clamped = True
            v[axis] = 0.0
            for column in range(3):
                affine[axis, column] = 0.0
    particle_q[p] = x
    if clamped:
        particle_qd[p] = v
        particle_qd_grad[p] = affine


@wp.kernel
def initialize_geostatic_stress(
    particle_q: wp.array[wp.vec3],
    particle_mass: wp.array[float],
    particle_radius: wp.array[float],
    particle_volume_ratio: wp.array[float],
    particle_flags: wp.array[wp.int32],
    particle_world: wp.array[wp.int32],
    friction_angle: wp.array[float],
    gravity: wp.array[wp.vec3],
    surface_height: float,
    k0: float,
    density: float,
    particle_stress: wp.array[wp.mat33],
):
    """Assign at-rest stresses below a horizontal surface; negative ``k0`` or ``density`` select per-particle values."""
    p = wp.tid()
    if not _is_simulated(particle_flags[p]):
        return
    g = gravity[particle_world[p]]
    g_norm = wp.length(g)
    if g_norm <= 0.0:
        particle_stress[p] = wp.mat33(0.0)
        return
    down = g / g_norm
    depth = wp.max(surface_height + wp.dot(particle_q[p], down), 0.0)
    rho = density
    if rho < 0.0:
        rho = particle_mass[p] / particle_volume(particle_radius[p], particle_volume_ratio[p])
    ratio = k0
    if ratio < 0.0:
        # Jaky (1944)
        ratio = 1.0 - wp.sin(friction_angle[p])
    vertical = -rho * g_norm * depth
    horizontal = ratio * vertical
    particle_stress[p] = horizontal * wp.identity(n=3, dtype=float) + (vertical - horizontal) * wp.outer(down, down)


@wp.kernel
def reset_particle_history(
    particle_world: wp.array[wp.int32],
    world_mask: wp.array[wp.bool],
    particle_stress: wp.array[wp.mat33],
    particle_plastic_strain: wp.array[float],
    particle_qd_grad: wp.array[wp.mat33],
    particle_volume_ratio: wp.array[float],
):
    """Clear the stress and deformation history of the particles in the selected worlds."""
    p = wp.tid()
    if world_mask:
        world = particle_world[p]
        if world < 0:
            world = world_mask.shape[0] - 1
        if not world_mask[world]:
            return
    particle_stress[p] = wp.mat33(0.0)
    particle_plastic_strain[p] = 0.0
    particle_qd_grad[p] = wp.mat33(0.0)
    particle_volume_ratio[p] = 1.0
