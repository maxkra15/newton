# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Quasi-static and dynamic simulations with the explicit MPM solver."""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverExplicitMPM
from newton.tests.unittest_utils import add_function_test, get_test_devices

_BC = SolverExplicitMPM.BoundaryCondition
_GRAVITY = 9.81
_DENSITY = 2000.0
_YOUNG_MODULUS = 1.0e7
_POISSON_RATIO = 0.3
_CONSTRAINED_MODULUS = _YOUNG_MODULUS * (1.0 - _POISSON_RATIO) / ((1.0 + _POISSON_RATIO) * (1.0 - 2.0 * _POISSON_RATIO))


def _build_block(device, *, size, spacing, gravity=(0.0, 0.0, -_GRAVITY), density=_DENSITY, origin=(0.0, 0.0, 0.0)):
    """Build a regular block of particles that fill cubes of edge ``spacing``."""
    builder = newton.ModelBuilder(gravity=gravity)
    SolverExplicitMPM.register_custom_attributes(builder)
    counts = [round(extent / spacing) for extent in size]
    builder.add_particle_grid(
        pos=wp.vec3(*(o + 0.5 * spacing for o in origin)),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=counts[0],
        dim_y=counts[1],
        dim_z=counts[2],
        cell_x=spacing,
        cell_y=spacing,
        cell_z=spacing,
        mass=density * spacing**3,
        jitter=0.0,
        radius_mean=0.5 * spacing,
    )
    model = builder.finalize(device=device)
    model.explicit_mpm.young_modulus.fill_(_YOUNG_MODULUS)
    model.explicit_mpm.poisson_ratio.fill_(_POISSON_RATIO)
    return model


def _column_solver(model, *, height, voxel_size=0.1, mass_scaling=1.0):
    """Solver for a column of two by two cells with roller walls, a fixed base, and a free top."""
    return SolverExplicitMPM(
        model,
        SolverExplicitMPM.Config(
            domain_lower=(0.0, 0.0, 0.0),
            domain_upper=(2.0 * voxel_size, 2.0 * voxel_size, height + 2.0 * voxel_size),
            voxel_size=voxel_size,
            boundary_lower=(_BC.SLIP, _BC.SLIP, _BC.FIXED),
            boundary_upper=(_BC.SLIP, _BC.SLIP, _BC.FREE),
            local_damping=0.7,
            mass_scaling=mass_scaling,
        ),
    )


def _kinetic_energy(model, state):
    velocity = state.particle_qd.numpy()
    return 0.5 * float(np.sum(model.particle_mass.numpy() * np.sum(velocity * velocity, axis=1)))


def _simulate(solver, state, duration, frame_count):
    for _ in range(frame_count):
        solver.step(state, state, None, None, duration / frame_count)


def test_oedometer(test, device):
    """Compress an elastic column under a surcharge to the strain of the constrained modulus.

    A pressure on the top particles of a column between roller walls on a
    fixed base, without gravity, settles under local damping to the
    one-dimensional compression ``sigma_v = M eps_v`` with lateral stress
    ``nu / (1 - nu) sigma_v``. Particle stresses oscillate about the mean
    below the loaded particle layer, decaying with depth, so stress and
    strain are compared in the lower half of the column. The strain comes from
    the particle displacements and agrees to two percent: the transfers of
    the cells next to the fixed base keep only part of the affine velocity,
    and the particles there drift by about one percent of their settlement
    while the column settles. Mass scaling by four doubles the critical time
    step and reaches the same equilibrium.
    """
    voxel_size, spacing, height, pressure = 0.1, 0.05, 0.6, 1.0e5
    critical_time_steps = []
    for mass_scaling in (1.0, 4.0):
        model = _build_block(device, size=(0.2, 0.2, height), spacing=spacing, gravity=(0.0, 0.0, 0.0))
        model.explicit_mpm.material_model.fill_(int(SolverExplicitMPM.MaterialModel.LINEAR_ELASTIC))
        solver = _column_solver(model, height=height, voxel_size=voxel_size, mass_scaling=mass_scaling)
        state = model.state()
        z0 = state.particle_q.numpy()[:, 2].copy()
        force = np.zeros((model.particle_count, 3), dtype=np.float32)
        force[z0 > height - spacing, 2] = -pressure * spacing * spacing
        state.particle_f.assign(force)
        critical_time_steps.append(solver.critical_time_step)

        _simulate(solver, state, duration=0.4, frame_count=40)

        message = f"mass scaling {mass_scaling}"
        test.assertLess(_kinetic_energy(model, state), 1.0e-9, msg=message)
        stress = state.explicit_mpm.particle_stress.numpy()
        lower = z0 < 0.5 * height
        vertical = stress[lower, 2, 2]
        test.assertAlmostEqual(vertical.mean() / -pressure, 1.0, delta=0.005, msg=message)
        np.testing.assert_allclose(vertical, -pressure, rtol=0.03, err_msg=message)
        dz = state.particle_q.numpy()[:, 2] - z0
        z_lo, z_hi = z0[lower].min(), z0[lower].max()
        strain = (dz[np.isclose(z0, z_hi)].mean() - dz[np.isclose(z0, z_lo)].mean()) / (z_hi - z_lo)
        test.assertAlmostEqual(_CONSTRAINED_MODULUS * strain / vertical.mean(), 1.0, delta=0.02, msg=message)
        np.testing.assert_allclose(
            stress[:, 0, 0] / stress[:, 2, 2], _POISSON_RATIO / (1.0 - _POISSON_RATIO), rtol=1.0e-3, err_msg=message
        )
        np.testing.assert_allclose(stress[:, 0, 0], stress[:, 1, 1], rtol=1.0e-4, err_msg=message)
    test.assertAlmostEqual(critical_time_steps[1] / critical_time_steps[0], 2.0, delta=1.0e-9)


def test_geostatic_gravity_loading(test, device):
    """Settle a column loaded by gravity to geostatic stresses with K0 = nu / (1 - nu).

    The Mohr-Coulomb column stays elastic since ``nu / (1 - nu)`` exceeds the
    active ratio of its friction angle. The vertical stress matches the
    overburden ``rho g d`` away from a boundary layer at the free surface,
    the base included, and the top settles by ``rho g H^2 / (2 M)``.
    """
    height = 1.0
    model = _build_block(device, size=(0.2, 0.2, height), spacing=0.05)
    solver = _column_solver(model, height=height)
    state = model.state()
    z0 = state.particle_q.numpy()[:, 2].copy()

    _simulate(solver, state, duration=0.5, frame_count=20)

    test.assertLess(_kinetic_energy(model, state), 1.0e-6)
    stress = state.explicit_mpm.particle_stress.numpy()
    depth = height - z0
    below_surface = depth > 0.15
    overburden = -_DENSITY * _GRAVITY * depth
    np.testing.assert_allclose(stress[below_surface, 2, 2], overburden[below_surface], rtol=0.02)
    np.testing.assert_allclose(stress[:, 0, 0] / stress[:, 2, 2], _POISSON_RATIO / (1.0 - _POISSON_RATIO), rtol=1.0e-3)
    settlement = z0.max() - state.particle_q.numpy()[np.argmax(z0), 2]
    test.assertAlmostEqual(
        settlement / (_DENSITY * _GRAVITY * height**2 / (2.0 * _CONSTRAINED_MODULUS)), 1.0, delta=0.01
    )


def test_geostatic_initial_stress(test, device):
    """Keep at-rest stresses assigned with Jaky's K0 = 1 - sin(phi) in equilibrium under gravity."""
    height = 1.0
    model = _build_block(device, size=(0.2, 0.2, height), spacing=0.05)
    solver = _column_solver(model, height=height)
    state = model.state()
    z0 = state.particle_q.numpy()[:, 2].copy()
    solver.initialize_geostatic_stress(state, height)
    depth = height - z0
    overburden = -_DENSITY * _GRAVITY * depth
    k0 = 1.0 - math.sin(math.radians(30.0))
    stress = state.explicit_mpm.particle_stress.numpy()
    np.testing.assert_allclose(stress[:, 2, 2], overburden, rtol=1.0e-5)
    np.testing.assert_allclose(stress[:, 0, 0], k0 * overburden, rtol=1.0e-5)

    _simulate(solver, state, duration=0.2, frame_count=10)

    stress = state.explicit_mpm.particle_stress.numpy()
    below_surface = depth > 0.15
    np.testing.assert_allclose(stress[below_surface, 2, 2], overburden[below_surface], rtol=0.02)
    np.testing.assert_allclose(stress[below_surface, 0, 0] / stress[below_surface, 2, 2], k0, rtol=2.0e-3)
    test.assertLess(np.abs(state.particle_q.numpy()[:, 2] - z0).max(), 1.0e-5)


def test_plane_strain(test, device):
    """Support a plane-strain Mohr-Coulomb column with a single particle across a thin slab.

    The column stands between roller walls on a fixed base. Its particles lie
    on the mid-plane of a slab two cells thick, where they carry no mass to
    the slab faces, or across a slab one cell thick. With
    ``Config.plane_strain_axis``, the column carries its weight with the
    oedometric out-of-plane stress ``nu / (1 - nu) sigma_v`` and keeps its
    volume. Without it, the slab's interior nodes moved apart unresisted:
    the base carried 70 % of the weight and particle volumes grew by 20 %.
    """
    voxel_size, spacing, width, height = 0.1, 0.05, 0.2, 1.0
    for slab_cells in (2, 1):
        depth = slab_cells * voxel_size
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
        SolverExplicitMPM.register_custom_attributes(builder)
        volume = spacing * depth * spacing
        builder.add_particle_grid(
            pos=wp.vec3(0.5 * spacing, 0.5 * depth, 0.5 * spacing),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=round(width / spacing),
            dim_y=1,
            dim_z=round(height / spacing),
            cell_x=spacing,
            cell_y=depth,
            cell_z=spacing,
            mass=_DENSITY * volume,
            jitter=0.0,
            radius_mean=0.5 * volume ** (1.0 / 3.0),
        )
        model = builder.finalize(device=device)
        model.explicit_mpm.young_modulus.fill_(_YOUNG_MODULUS)
        model.explicit_mpm.poisson_ratio.fill_(_POISSON_RATIO)
        solver = SolverExplicitMPM(
            model,
            SolverExplicitMPM.Config(
                domain_lower=(0.0, 0.0, 0.0),
                domain_upper=(width, depth, height + 2.0 * voxel_size),
                voxel_size=voxel_size,
                boundary_lower=(_BC.SLIP, _BC.SLIP, _BC.FIXED),
                boundary_upper=(_BC.SLIP, _BC.SLIP, _BC.FREE),
                local_damping=0.7,
                plane_strain_axis=1,
            ),
        )
        state = model.state()
        z0 = state.particle_q.numpy()[:, 2].copy()

        _simulate(solver, state, duration=0.3, frame_count=15)

        message = f"slab of {slab_cells} cells"
        stress = state.explicit_mpm.particle_stress.numpy()
        base = np.isclose(z0, z0.min())
        test.assertAlmostEqual(
            stress[base, 2, 2].mean() / (-_DENSITY * _GRAVITY * (height - z0.min())), 1.0, delta=0.02, msg=message
        )
        np.testing.assert_allclose(state.explicit_mpm.particle_volume_ratio.numpy(), 1.0, atol=0.01, err_msg=message)
        np.testing.assert_allclose(
            stress[:, 1, 1] / stress[:, 2, 2], _POISSON_RATIO / (1.0 - _POISSON_RATIO), rtol=0.01, err_msg=message
        )
        np.testing.assert_allclose(state.particle_q.numpy()[:, 1], 0.5 * depth, atol=1.0e-6, err_msg=message)


def test_affine_velocity_transfer(test, device):
    """Carry an affine velocity field through the grid and back exactly, away from the boundary cells.

    The particles fill the cells next to the boundary cells, so their basis functions include the
    modified boundary ones.
    """
    rng = np.random.default_rng(42)
    voxel_size = 0.1
    lower = np.array((-0.2, 0.1, 0.0))
    upper = lower + voxel_size * np.array((4.0, 3.0, 5.0))
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverExplicitMPM.register_custom_attributes(builder)
    positions = lower + voxel_size + rng.random((2000, 3)) * (upper - lower - 2.0 * voxel_size)
    builder.add_particles(
        pos=[tuple(p) for p in positions],
        vel=[(0.0, 0.0, 0.0)] * len(positions),
        mass=[1.0e-3] * len(positions),
        radius=[5.0e-3] * len(positions),
    )
    model = builder.finalize(device=device)
    solver = SolverExplicitMPM(
        model,
        SolverExplicitMPM.Config(
            domain_lower=tuple(lower),
            domain_upper=tuple(upper),
            voxel_size=voxel_size,
            boundary_lower=(_BC.FREE,) * 3,
            boundary_upper=(_BC.FREE,) * 3,
            substep_dt=1.0e-9,
            update_scheme="usl",
        ),
    )
    gradient = rng.normal(size=(3, 3)).astype(np.float32)
    offset = np.array((0.3, -0.2, 0.5), dtype=np.float32)
    state = model.state()
    state.particle_qd.assign((offset + positions @ gradient.T).astype(np.float32))
    state.explicit_mpm.particle_qd_grad.assign(np.repeat(gradient[None], len(positions), axis=0))

    solver.step(state, state, None, None, 1.0e-9)

    q = state.particle_q.numpy()
    np.testing.assert_allclose(state.particle_qd.numpy(), offset + q @ gradient.T, atol=1.0e-5)
    np.testing.assert_allclose(
        state.explicit_mpm.particle_qd_grad.numpy(), np.repeat(gradient[None], len(positions), axis=0), atol=1.0e-3
    )


def test_transfer_energy_at_walls(test, device):
    """Stop particles that flow into a slip wall without hiding kinetic energy in their affine velocity.

    Particles within a twentieth of a cell of the face flow into it at a
    uniform speed. One substep too short for forces to act removes the normal
    velocity of the face nodes, which carry nearly all of these particles'
    weight, so the particles must come nearly to rest. Their kinetic energy
    counts the affine velocity with the interior inertia h^2 / 4, which it
    carries once a particle moves away from the wall. Dividing by the
    vanishing inertia of the clamped boundary basis instead returned most of
    the incoming energy as a steep affine velocity, which grew particles that
    left a wall faster with every visit.
    """
    rng = np.random.default_rng(7)
    voxel_size, speed, count = 0.1, 2.0, 500
    lower = np.zeros(3)
    upper = voxel_size * np.array((4.0, 4.0, 4.0))
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverExplicitMPM.register_custom_attributes(builder)
    positions = lower + voxel_size + rng.random((count, 3)) * (upper - lower - 2.0 * voxel_size)
    positions[:, 0] = lower[0] + 0.05 * voxel_size * rng.random(count)
    builder.add_particles(
        pos=[tuple(p) for p in positions],
        vel=[(-speed, 0.0, 0.0)] * count,
        mass=[1.0e-3] * count,
        radius=[5.0e-3] * count,
    )
    model = builder.finalize(device=device)
    solver = SolverExplicitMPM(
        model,
        SolverExplicitMPM.Config(
            domain_lower=tuple(lower),
            domain_upper=tuple(upper),
            voxel_size=voxel_size,
            boundary_lower=(_BC.SLIP, _BC.FREE, _BC.FREE),
            boundary_upper=(_BC.FREE,) * 3,
            substep_dt=1.0e-9,
            update_scheme="usl",
        ),
    )
    state = model.state()

    solver.step(state, state, None, None, 1.0e-9)

    velocity = state.particle_qd.numpy()
    affine = state.explicit_mpm.particle_qd_grad.numpy()
    energy = np.sum(velocity**2, axis=1) + 0.25 * voxel_size**2 * np.sum(affine**2, axis=(1, 2))
    test.assertLess(energy.max(), 0.1 * speed**2)
    np.testing.assert_allclose(velocity[:, 1:], 0.0, atol=1.0e-5)


def test_column_collapse(test, device):
    """Collapse a dry granular column on a rough base until it comes to rest.

    A cohesionless Mohr-Coulomb column of aspect ratio two between roller
    walls (plane strain) spreads on a frictional base. The kinetic energy
    must stay finite, peak, and decay to a small fraction of its peak; the
    column must lose height, run out, and yield. On CUDA the frame step is
    replayed from a captured graph. Finally, resetting clears the history.
    """
    voxel_size, spacing = 0.025, 0.0125
    model = _build_block(device, size=(0.1, 2.0 * voxel_size, 0.2), spacing=spacing, density=1800.0)
    model.explicit_mpm.young_modulus.fill_(2.0e6)
    solver = SolverExplicitMPM(
        model,
        SolverExplicitMPM.Config(
            domain_lower=(0.0, 0.0, 0.0),
            domain_upper=(0.5, 2.0 * voxel_size, 0.25),
            voxel_size=voxel_size,
            boundary_lower=(_BC.SLIP, _BC.SLIP, _BC.FRICTION),
            boundary_upper=(_BC.SLIP, _BC.SLIP, _BC.FREE),
            boundary_friction_lower=(0.0, 0.0, 0.5),
        ),
    )
    state_0, state_1 = model.state(), model.state()
    mass = model.particle_mass.numpy()
    frame_dt = 0.02

    def advance():
        solver.step(state_0, state_1, None, None, frame_dt)
        solver.step(state_1, state_0, None, None, frame_dt)

    graph = None
    if wp.get_device(device).is_cuda:
        advance()
        with wp.ScopedCapture(device=device) as capture:
            advance()
        graph = capture.graph

    energies = []
    potential_start = float(np.sum(mass * state_0.particle_q.numpy()[:, 2])) * _GRAVITY
    for _ in range(15):
        if graph is None:
            advance()
        else:
            wp.capture_launch(graph)
        energies.append(_kinetic_energy(model, state_0))

    q = state_0.particle_q.numpy()
    test.assertTrue(np.all(np.isfinite(q)))
    test.assertTrue(np.all(np.isfinite(state_0.explicit_mpm.particle_stress.numpy())))
    test.assertTrue(np.all(np.isfinite(energies)))
    peak = max(energies)
    test.assertGreater(peak, 1.0e-3)
    test.assertLess(energies[-1], 0.02 * peak)
    test.assertGreater(q[:, 0].max(), 0.18)
    test.assertLess(q[:, 2].max(), 0.15)
    test.assertLess(float(np.sum(mass * q[:, 2])) * _GRAVITY, potential_start - 0.1)
    test.assertGreater(state_0.explicit_mpm.particle_plastic_strain.numpy().max(), 0.1)

    solver.reset(state_0)
    test.assertEqual(np.abs(state_0.explicit_mpm.particle_stress.numpy()).max(), 0.0)
    test.assertEqual(state_0.explicit_mpm.particle_plastic_strain.numpy().max(), 0.0)
    np.testing.assert_array_equal(state_0.explicit_mpm.particle_volume_ratio.numpy(), 1.0)


def test_shape_collisions(test, device):
    """Rest soil on static shapes and push it with a moving kinematic box.

    A column between roller walls settles on a ground plane inside the
    domain, whose bottom face is free, with the geostatic vertical stress at
    its base and without sinking into the plane by more than half a cell. It
    rests the same way on a box mesh whose origin lies far outside its
    bounds, beyond the radius of its bounding sphere. A kinematic box driven into a cohesive
    block through its body pose and velocity displaces the soil ahead of it,
    and no particle stays deep inside the box.
    """
    voxel_size, spacing, depth = 0.025, 0.0125, 0.05
    plane_height, block = 0.1, (0.1, depth, 0.1)
    for support in ("plane", "mesh"):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
        SolverExplicitMPM.register_custom_attributes(builder)
        if support == "plane":
            builder.add_ground_plane(height=plane_height)
        else:
            # A slab wider than the domain, with its mesh origin 0.4 m away from its bounds.
            slab = newton.Mesh.create_box(0.15, 0.075, 0.5 * plane_height, compute_inertia=False)
            vertices = np.asarray(slab.vertices) + np.array((0.45, 0.5 * depth, 0.5 * plane_height))
            builder.add_shape_mesh(
                -1,
                xform=wp.transform((-0.4, 0.0, 0.0), wp.quat_identity()),
                mesh=newton.Mesh(vertices, slab.indices, compute_inertia=False),
            )
        builder.add_particle_grid(
            pos=wp.vec3(0.5 * spacing, 0.5 * spacing, plane_height + 0.5 * spacing),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=round(block[0] / spacing),
            dim_y=round(block[1] / spacing),
            dim_z=round(block[2] / spacing),
            cell_x=spacing,
            cell_y=spacing,
            cell_z=spacing,
            mass=_DENSITY * spacing**3,
            jitter=0.0,
            radius_mean=0.5 * spacing,
        )
        model = builder.finalize(device=device)
        solver = SolverExplicitMPM(
            model,
            SolverExplicitMPM.Config(
                domain_lower=(0.0, 0.0, 0.0),
                domain_upper=(block[0], depth, 0.3),
                voxel_size=voxel_size,
                boundary_lower=(_BC.SLIP, _BC.SLIP, _BC.FREE),
                boundary_upper=(_BC.SLIP, _BC.SLIP, _BC.FREE),
                local_damping=0.7,
            ),
        )
        state = model.state()
        solver.initialize_geostatic_stress(state, plane_height + block[2])
        _simulate(solver, state, duration=0.2, frame_count=10)
        q = state.particle_q.numpy()
        test.assertGreater(q[:, 2].min(), plane_height - 0.5 * voxel_size, msg=support)
        test.assertLess(_kinetic_energy(model, state), 1.0e-6, msg=support)
        base = q[:, 2] < plane_height + spacing
        test.assertAlmostEqual(
            state.explicit_mpm.particle_stress.numpy()[base, 2, 2].mean()
            / (-_DENSITY * _GRAVITY * (block[2] - 0.5 * spacing)),
            1.0,
            delta=0.05,
            msg=support,
        )

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    SolverExplicitMPM.register_custom_attributes(builder)
    half = 0.05
    body = builder.add_body(xform=wp.transform((0.1 - half, 0.5 * depth, half), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(body, hx=half, hy=depth, hz=half)
    builder.add_particle_grid(
        pos=wp.vec3(0.1 + 0.5 * spacing, 0.5 * spacing, 0.5 * spacing),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=round(0.2 / spacing),
        dim_y=round(depth / spacing),
        dim_z=round(0.1 / spacing),
        cell_x=spacing,
        cell_y=spacing,
        cell_z=spacing,
        mass=_DENSITY * spacing**3,
        jitter=0.0,
        radius_mean=0.5 * spacing,
    )
    model = builder.finalize(device=device)
    model.explicit_mpm.cohesion.fill_(5.0e3)
    solver = SolverExplicitMPM(
        model,
        SolverExplicitMPM.Config(
            domain_lower=(0.0, 0.0, 0.0),
            domain_upper=(0.5, depth, 0.2),
            voxel_size=voxel_size,
            boundary_lower=(_BC.SLIP, _BC.SLIP, _BC.FIXED),
            boundary_upper=(_BC.SLIP, _BC.SLIP, _BC.FREE),
        ),
    )
    state = model.state()
    solver.initialize_geostatic_stress(state, 0.1)
    x0 = state.particle_q.numpy()[:, 0].copy()
    speed, frame_dt = 0.5, 0.01
    state.body_qd.assign(np.array([[speed, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    box_x = 0.1 - half
    for _ in range(10):
        solver.step(state, state, None, None, frame_dt)
        box_x += speed * frame_dt
        state.body_q.assign(np.array([[box_x, 0.5 * depth, half, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    q = state.particle_q.numpy()
    test.assertTrue(np.all(np.isfinite(q)))
    test.assertLess(np.count_nonzero((q[:, 0] < box_x + half - voxel_size) & (q[:, 2] < 2.0 * half - voxel_size)), 1)
    ahead = (x0 < 0.15) & (q[:, 2] < half)
    test.assertGreater((q[ahead, 0] - x0[ahead]).mean(), 0.5 * speed * 10 * frame_dt)


def test_friction_wall(test, device):
    """Slide an elastic block on a Coulomb friction face at the acceleration g (sin(a) - mu cos(a)).

    Gravity tilted by the angle ``a`` loads a block resting on the bottom face.
    Below the friction angle (16.7 degrees) the block sticks, also with local
    damping, which must not let it creep; above it, the block slides with the
    Coulomb acceleration, also with PIC transfers blended with FLIP, whose
    undamped velocity noise needs a looser tolerance.
    """
    friction, spacing = 0.3, 0.0125
    for angle, transfer_scheme, flip_fraction, local_damping, tolerance in (
        (10.0, "apic", 0.0, 0.0, 0.01),
        (14.0, "apic", 0.0, 0.7, 0.01),
        (30.0, "apic", 0.0, 0.0, 0.01),
        (30.0, "pic", 0.99, 0.0, 0.05),
    ):
        tilt = math.radians(angle)
        gravity = (_GRAVITY * math.sin(tilt), 0.0, -_GRAVITY * math.cos(tilt))
        model = _build_block(device, size=(0.1, 0.05, 0.05), spacing=spacing, gravity=gravity, origin=(0.05, 0.0, 0.0))
        model.explicit_mpm.material_model.fill_(int(SolverExplicitMPM.MaterialModel.LINEAR_ELASTIC))
        solver = SolverExplicitMPM(
            model,
            SolverExplicitMPM.Config(
                domain_lower=(0.0, 0.0, 0.0),
                domain_upper=(1.0, 0.05, 0.2),
                voxel_size=0.025,
                boundary_lower=(_BC.FREE, _BC.SLIP, _BC.FRICTION),
                boundary_upper=(_BC.FREE, _BC.SLIP, _BC.FREE),
                boundary_friction_lower=(0.0, 0.0, friction),
                transfer_scheme=transfer_scheme,
                flip_fraction=flip_fraction,
                local_damping=local_damping,
            ),
        )
        state = model.state()
        velocities = []
        for _ in range(20):
            solver.step(state, state, None, None, 0.01)
            velocities.append(float(state.particle_qd.numpy()[:, 0].mean()))
        acceleration = np.polyfit(0.01 * np.arange(5, 20), velocities[5:], 1)[0]
        expected = max(0.0, _GRAVITY * (math.sin(tilt) - friction * math.cos(tilt)))
        message = f"{angle} deg, {transfer_scheme}, flip {flip_fraction}, damping {local_damping}"
        test.assertAlmostEqual(acceleration, expected, delta=tolerance, msg=message)
        if expected == 0.0:
            test.assertLess(abs(velocities[-1]), 1.0e-5, msg=message)


def test_critical_time_step(test, device):
    """Stay stable at a Courant number of one with all domain faces free, the least stable grid.

    The interpolatory boundary nodes of free faces carry a third of the
    interior mass; :attr:`SolverExplicitMPM.critical_time_step` must cover
    them for both update schemes, so random velocities must not grow.
    """
    voxel_size, spacing = 0.1, 0.05
    rng = np.random.default_rng(3)
    for update_scheme in ("usl", "musl"):
        model = _build_block(device, size=(0.4, 0.4, 0.4), spacing=spacing, gravity=(0.0, 0.0, 0.0))
        model.explicit_mpm.material_model.fill_(int(SolverExplicitMPM.MaterialModel.LINEAR_ELASTIC))
        solver = SolverExplicitMPM(
            model,
            SolverExplicitMPM.Config(
                domain_lower=(0.0, 0.0, 0.0),
                domain_upper=(0.4, 0.4, 0.4),
                voxel_size=voxel_size,
                boundary_lower=(_BC.FREE,) * 3,
                boundary_upper=(_BC.FREE,) * 3,
                courant_number=1.0,
                update_scheme=update_scheme,
            ),
        )
        state = model.state()
        state.particle_qd.assign((1.0e-4 * rng.normal(size=(model.particle_count, 3))).astype(np.float32))
        initial = _kinetic_energy(model, state)
        solver.step(state, state, None, None, 400 * solver.critical_time_step)
        test.assertLess(_kinetic_energy(model, state), initial, msg=update_scheme)


def test_free_face(test, device):
    """Stop material that reaches a free face without corrupting its stress or volume.

    A cohesionless block thrown at a free face stops at it; the particles that
    reach the face lose their outward velocity, so the block stays inside the
    domain and rebounds only slowly, which keeps the stresses small and the
    particle volumes close to their initial values.
    """
    voxel_size, spacing = 0.025, 0.0125
    model = _build_block(
        device, size=(0.1, 0.05, 0.05), spacing=spacing, gravity=(0.0, 0.0, 0.0), origin=(0.1, 0.0, 0.0)
    )
    state = model.state()
    state.particle_qd.fill_(wp.vec3(1.0, 0.0, 0.0))
    solver = SolverExplicitMPM(
        model,
        SolverExplicitMPM.Config(
            domain_lower=(0.0, 0.0, 0.0),
            domain_upper=(0.3, 0.05, 0.05),
            voxel_size=voxel_size,
            boundary_lower=(_BC.FREE, _BC.SLIP, _BC.SLIP),
            boundary_upper=(_BC.FREE, _BC.SLIP, _BC.SLIP),
        ),
    )
    _simulate(solver, state, duration=0.2, frame_count=4)
    q = state.particle_q.numpy()
    test.assertTrue(np.all(np.isfinite(q)))
    test.assertLessEqual(q[:, 0].max(), 0.3)
    test.assertGreater(q[:, 0].max(), 0.3 - 0.25 * voxel_size)
    test.assertLess(np.abs(state.particle_qd.numpy()[:, 0]).max(), 0.1)
    test.assertLess(np.abs(state.explicit_mpm.particle_stress.numpy()).max(), 1.0e3)
    volume_ratio = state.explicit_mpm.particle_volume_ratio.numpy()
    test.assertLess(volume_ratio.max(), 1.5)
    test.assertGreater(volume_ratio.min(), 0.5)


def test_invalid_configuration(test, device):
    """Reject domains, settings, and materials that the solver cannot simulate."""
    model = _build_block(device, size=(0.2, 0.2, 0.2), spacing=0.05)

    def config(**kwargs):
        options = {"domain_lower": (0.0, 0.0, 0.0), "domain_upper": (0.4, 0.4, 0.4), "voxel_size": 0.1}
        options.update(kwargs)
        return SolverExplicitMPM.Config(**options)

    for kwargs in (
        {"domain_upper": (0.4, 0.4, 0.45)},
        {"domain_upper": (0.1, 0.4, 0.4)},
        {"courant_number": 1.5},
        {"local_damping": -0.1},
        {"update_scheme": "usf"},
        {"domain_lower": (0.1, 0.0, 0.0), "domain_upper": (0.5, 0.4, 0.4)},
        {"plane_strain_axis": 3},
        {"plane_strain_axis": 1, "boundary_lower": (_BC.SLIP, _BC.FIXED, _BC.SLIP)},
        {"plane_strain_axis": 0, "domain_upper": (0.4, 0.1, 0.4)},
    ):
        with test.subTest(**{key: str(value) for key, value in kwargs.items()}):
            with test.assertRaises(ValueError):
                SolverExplicitMPM(model, config(**kwargs))
    with test.assertWarns(newton.NewtonWarning):
        SolverExplicitMPM(model, config(boundary_friction_lower=(0.0, 0.0, 0.5)))

    solver = SolverExplicitMPM(model, config())
    model.explicit_mpm.dilatancy_angle.fill_(math.radians(40.0))
    with test.assertRaises(ValueError):
        solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)


class TestExplicitMPMQuasiStatic(unittest.TestCase):
    pass


class TestExplicitMPMDynamic(unittest.TestCase):
    pass


devices = get_test_devices()
for name, func in (
    ("test_oedometer", test_oedometer),
    ("test_geostatic_gravity_loading", test_geostatic_gravity_loading),
    ("test_geostatic_initial_stress", test_geostatic_initial_stress),
    ("test_plane_strain", test_plane_strain),
):
    add_function_test(TestExplicitMPMQuasiStatic, name, func, devices=devices)
add_function_test(TestExplicitMPMQuasiStatic, "test_invalid_configuration", test_invalid_configuration, devices=["cpu"])
for name, func in (
    ("test_affine_velocity_transfer", test_affine_velocity_transfer),
    ("test_transfer_energy_at_walls", test_transfer_energy_at_walls),
    ("test_column_collapse", test_column_collapse),
    ("test_critical_time_step", test_critical_time_step),
    ("test_free_face", test_free_face),
    ("test_friction_wall", test_friction_wall),
    ("test_shape_collisions", test_shape_collisions),
):
    add_function_test(TestExplicitMPMDynamic, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
