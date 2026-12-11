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


def _column_solver(model, *, height, voxel_size=0.1):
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
    strain are compared in the lower half of the column; the strain comes from
    the particle displacements.
    """
    voxel_size, spacing, height, pressure = 0.1, 0.05, 0.6, 1.0e5
    model = _build_block(device, size=(0.2, 0.2, height), spacing=spacing, gravity=(0.0, 0.0, 0.0))
    model.explicit_mpm.material_model.fill_(int(SolverExplicitMPM.MaterialModel.LINEAR_ELASTIC))
    solver = _column_solver(model, height=height, voxel_size=voxel_size)
    state = model.state()
    z0 = state.particle_q.numpy()[:, 2].copy()
    force = np.zeros((model.particle_count, 3), dtype=np.float32)
    force[z0 > height - spacing, 2] = -pressure * spacing * spacing
    state.particle_f.assign(force)

    _simulate(solver, state, duration=0.3, frame_count=30)

    test.assertLess(_kinetic_energy(model, state), 1.0e-9)
    stress = state.explicit_mpm.particle_stress.numpy()
    lower = z0 < 0.5 * height
    vertical = stress[lower, 2, 2]
    test.assertAlmostEqual(vertical.mean() / -pressure, 1.0, delta=0.005)
    np.testing.assert_allclose(vertical, -pressure, rtol=0.03)
    dz = state.particle_q.numpy()[:, 2] - z0
    z_lo, z_hi = z0[lower].min(), z0[lower].max()
    strain = (dz[np.isclose(z0, z_hi)].mean() - dz[np.isclose(z0, z_lo)].mean()) / (z_hi - z_lo)
    test.assertAlmostEqual(_CONSTRAINED_MODULUS * strain / vertical.mean(), 1.0, delta=0.01)
    np.testing.assert_allclose(stress[:, 0, 0] / stress[:, 2, 2], _POISSON_RATIO / (1.0 - _POISSON_RATIO), rtol=1.0e-3)
    np.testing.assert_allclose(stress[:, 0, 0], stress[:, 1, 1], rtol=1.0e-4)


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


def test_affine_velocity_transfer(test, device):
    """Carry an affine velocity field through the grid and back exactly, also next to the walls."""
    rng = np.random.default_rng(42)
    voxel_size = 0.1
    lower = np.array((-0.2, 0.1, 0.0))
    upper = lower + voxel_size * np.array((4.0, 3.0, 5.0))
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverExplicitMPM.register_custom_attributes(builder)
    # Random particles in cells that touch the walls, kept off the faces where the normal
    # derivative of the velocity is not observable.
    positions = lower + voxel_size * 0.01 + rng.random((2000, 3)) * (upper - lower - voxel_size * 0.02)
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
    """Rest soil on a static ground plane and push it with a moving kinematic box.

    A column between roller walls settles on a ground plane inside the
    domain, whose bottom face is free, with the geostatic vertical stress at
    its base and without sinking into the plane by more than half a cell. A
    kinematic box driven into a cohesive block through its body pose and
    velocity displaces the soil ahead of it, and no particle stays deep inside
    the box.
    """
    voxel_size, spacing, depth = 0.025, 0.0125, 0.05
    plane_height, block = 0.1, (0.1, depth, 0.1)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -_GRAVITY))
    SolverExplicitMPM.register_custom_attributes(builder)
    builder.add_ground_plane(height=plane_height)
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
    test.assertGreater(q[:, 2].min(), plane_height - 0.5 * voxel_size)
    test.assertLess(_kinetic_energy(model, state), 1.0e-6)
    base = q[:, 2] < plane_height + spacing
    test.assertAlmostEqual(
        state.explicit_mpm.particle_stress.numpy()[base, 2, 2].mean()
        / (-_DENSITY * _GRAVITY * (block[2] - 0.5 * spacing)),
        1.0,
        delta=0.05,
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

    Gravity tilted by the angle ``a`` loads a block resting on the bottom face;
    below the friction angle the block sticks, above it the block slides with
    the Coulomb acceleration.
    """
    friction, spacing = 0.3, 0.0125
    for angle in (math.radians(10.0), math.radians(30.0)):
        gravity = (_GRAVITY * math.sin(angle), 0.0, -_GRAVITY * math.cos(angle))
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
            ),
        )
        state = model.state()
        velocities = []
        for _ in range(20):
            solver.step(state, state, None, None, 0.01)
            velocities.append(float(state.particle_qd.numpy()[:, 0].mean()))
        acceleration = np.polyfit(0.01 * np.arange(5, 20), velocities[5:], 1)[0]
        expected = max(0.0, _GRAVITY * (math.sin(angle) - friction * math.cos(angle)))
        test.assertAlmostEqual(acceleration, expected, delta=0.01)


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
):
    add_function_test(TestExplicitMPMQuasiStatic, name, func, devices=devices)
add_function_test(TestExplicitMPMQuasiStatic, "test_invalid_configuration", test_invalid_configuration, devices=["cpu"])
for name, func in (
    ("test_affine_velocity_transfer", test_affine_velocity_transfer),
    ("test_column_collapse", test_column_collapse),
    ("test_friction_wall", test_friction_wall),
    ("test_shape_collisions", test_shape_collisions),
):
    add_function_test(TestExplicitMPMDynamic, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
