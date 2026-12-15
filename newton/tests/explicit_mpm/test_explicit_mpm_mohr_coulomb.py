# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Material point stress paths of the explicit MPM constitutive update against closed-form limits."""

import math
import unittest

import numpy as np
import warp as wp

from newton._src.solvers.explicit_mpm.mohr_coulomb import update_stress
from newton.solvers import SolverExplicitMPM
from newton.tests.unittest_utils import add_function_test, get_test_devices

_YOUNG_MODULUS = 1.0e7
_POISSON_RATIO = 0.3
_FRICTION_ANGLE = math.radians(30.0)
_PRESSURE = 1.0e5
_STEP_COUNT = 400
_STRAIN_STEP = 1.0e-4

_ELASTIC = int(SolverExplicitMPM.MaterialModel.LINEAR_ELASTIC)
_MOHR_COULOMB = int(SolverExplicitMPM.MaterialModel.MOHR_COULOMB)


@wp.kernel
def _drive_stress_paths(
    initial_stress: wp.array[wp.mat33],
    velocity_gradient: wp.array[wp.mat33],
    material_model: wp.array[wp.int32],
    dilatancy_angle: wp.array[float],
    cohesion: wp.array[float],
    tensile_strength: wp.array[float],
    friction_angle: float,
    step_count: int,
    dt: float,
    stress: wp.array[wp.mat33],
    plastic_strain: wp.array[float],
):
    i = wp.tid()
    sigma = initial_stress[i]
    accumulated = float(0.0)
    for _ in range(step_count):
        sigma_new, increment = update_stress(
            sigma,
            velocity_gradient[i],
            dt,
            material_model[i],
            _YOUNG_MODULUS,
            _POISSON_RATIO,
            friction_angle,
            dilatancy_angle[i],
            cohesion[i],
            tensile_strength[i],
        )
        sigma = sigma_new
        accumulated += increment
    stress[i] = sigma
    plastic_strain[i] = accumulated


def _run_paths(device, paths, friction_angle=_FRICTION_ANGLE, step_count=_STEP_COUNT):
    """Integrate stress paths, each a dict with the initial stress and the strain-rate direction.

    The paths take ``step_count`` unit-time steps of the velocity gradient
    ``_STRAIN_STEP * direction``.
    """
    count = len(paths)

    def column(key, default, dtype):
        return wp.array([path.get(key, default) for path in paths], dtype=dtype, device=device)

    stress = wp.zeros(count, dtype=wp.mat33, device=device)
    plastic_strain = wp.zeros(count, dtype=float, device=device)
    wp.launch(
        _drive_stress_paths,
        dim=count,
        inputs=[
            column("initial_stress", np.zeros((3, 3)), wp.mat33),
            wp.array([_STRAIN_STEP * np.asarray(path["direction"]) for path in paths], dtype=wp.mat33, device=device),
            column("material_model", _MOHR_COULOMB, wp.int32),
            column("dilatancy_angle", 0.0, float),
            column("cohesion", 0.0, float),
            column("tensile_strength", 0.0, float),
            friction_angle,
            step_count,
            1.0,
        ],
        outputs=[stress, plastic_strain],
        device=device,
    )
    return stress.numpy().astype(np.float64), plastic_strain.numpy()


def _isotropic(pressure):
    return -pressure * np.eye(3)


def _invariants(stress):
    """Mean pressure p (compression positive) and von Mises deviatoric stress q."""
    p = -np.trace(stress) / 3.0
    deviator = stress + p * np.eye(3)
    return p, math.sqrt(1.5 * np.sum(deviator * deviator))


def test_triaxial_paths_reach_mohr_coulomb_ratio(test, device):
    """Reach q/p = 6 sin(phi) / (3 -+ sin(phi)) on isochoric triaxial compression and extension.

    Axial compression with lateral expansion keeps the two lateral stresses
    equal and least compressive, so the cohesionless material fails on the
    triaxial-compression edge; the reversed path fails on the
    triaxial-extension edge. With zero dilatancy the mean stress stays at its
    initial value; positive dilatancy raises it while q/p stays on the edge.
    A linear elastic particle on the same path keeps deforming elastically.
    """
    compression = np.diag([0.5, 0.5, -1.0])
    sin_phi = math.sin(_FRICTION_ANGLE)
    paths = [
        {"initial_stress": _isotropic(_PRESSURE), "direction": compression},
        {"initial_stress": _isotropic(_PRESSURE), "direction": -compression},
        {"initial_stress": _isotropic(_PRESSURE), "direction": compression, "dilatancy_angle": math.radians(10.0)},
        {"initial_stress": _isotropic(_PRESSURE), "direction": -compression, "dilatancy_angle": math.radians(10.0)},
        {"initial_stress": _isotropic(_PRESSURE), "direction": compression, "material_model": _ELASTIC},
    ]
    stress, plastic_strain = _run_paths(device, paths)
    expected = (6.0 * sin_phi / (3.0 - sin_phi), 6.0 * sin_phi / (3.0 + sin_phi)) * 2
    for index, ratio in enumerate(expected):
        p, q = _invariants(stress[index])
        test.assertAlmostEqual(q / p, ratio, delta=1.0e-4 * ratio, msg=f"path {index}")
        test.assertGreater(plastic_strain[index], 0.01, msg=f"path {index}")
        # Axisymmetric states: the two lateral stresses stay equal.
        test.assertAlmostEqual(stress[index][0, 0], stress[index][1, 1], delta=1.0e-5 * p)
    for index in (0, 1):
        test.assertAlmostEqual(_invariants(stress[index])[0], _PRESSURE, delta=1.0e-4 * _PRESSURE)
    for index in (2, 3):
        test.assertGreater(_invariants(stress[index])[0], 1.05 * _PRESSURE)

    shear_modulus = _YOUNG_MODULUS / (2.0 * (1.0 + _POISSON_RATIO))
    p, q = _invariants(stress[4])
    test.assertAlmostEqual(p, _PRESSURE, delta=1.0e-4 * _PRESSURE)
    test.assertAlmostEqual(q, 3.0 * shear_modulus * _STEP_COUNT * _STRAIN_STEP, delta=1.0e-3 * q)
    test.assertEqual(plastic_strain[4], 0.0)


def test_plane_strain_path_reaches_friction_angle(test, device):
    """Reach (s1 - s3) / -(s1 + s3) = sin(phi) in the plane of a non-dilatant plane-strain path.

    Isochoric shear in the x-z plane with no strain along y keeps the
    out-of-plane stress intermediate and, with zero dilatancy, unchanged
    through yield.
    """
    stress, plastic_strain = _run_paths(
        device, [{"initial_stress": _isotropic(_PRESSURE), "direction": np.diag([1.0, 0.0, -1.0])}]
    )
    s = stress[0]
    test.assertAlmostEqual((s[0, 0] - s[2, 2]) / -(s[0, 0] + s[2, 2]), math.sin(_FRICTION_ANGLE), delta=1.0e-4)
    test.assertAlmostEqual(s[1, 1], -_PRESSURE, delta=1.0e-4 * _PRESSURE)
    test.assertLess(s[2, 2], s[1, 1])
    test.assertLess(s[1, 1], s[0, 0])
    test.assertGreater(plastic_strain[0], 0.01)


def test_apex_return(test, device):
    """Return hydrostatic extension to the Mohr-Coulomb apex c cot(phi), for any dilatancy.

    Without a tension cut-off, cohesive material in hydrostatic extension
    stops at the apex; cohesionless material keeps zero stress.
    """
    cohesion = 2.0e4
    expansion = np.eye(3)
    paths = [
        {"direction": expansion, "cohesion": cohesion, "tensile_strength": math.inf},
        {"direction": expansion, "cohesion": cohesion, "tensile_strength": math.inf, "dilatancy_angle": 0.2},
        {"direction": expansion, "initial_stress": _isotropic(_PRESSURE)},
    ]
    stress, _ = _run_paths(device, paths)
    apex = cohesion / math.tan(_FRICTION_ANGLE)
    np.testing.assert_allclose(stress[0], apex * np.eye(3), atol=1.0e-4 * apex)
    np.testing.assert_allclose(stress[1], apex * np.eye(3), atol=1.0e-4 * apex)
    np.testing.assert_allclose(stress[2], np.zeros((3, 3)), atol=1.0e-6 * _PRESSURE)


def test_tension_cutoff(test, device):
    """Cap the major principal stress at the tensile strength below the apex.

    Uniaxial extension of cohesive material yields on the tension cut-off,
    where associated flow freezes the lateral stresses at their elastic value
    ``nu / (1 - nu)`` times the strength; hydrostatic extension reaches the
    corner where all three principal stresses equal the strength.
    """
    cohesion = 5.0e4
    strength = 1.0e4
    paths = [
        {"direction": np.diag([1.0, 0.0, 0.0]), "cohesion": cohesion, "tensile_strength": strength},
        {"direction": np.eye(3), "cohesion": cohesion, "tensile_strength": strength},
    ]
    stress, _ = _run_paths(device, paths)
    lateral = _POISSON_RATIO / (1.0 - _POISSON_RATIO) * strength
    np.testing.assert_allclose(stress[0], np.diag([strength, lateral, lateral]), atol=1.0e-4 * strength)
    np.testing.assert_allclose(stress[1], strength * np.eye(3), atol=1.0e-4 * strength)


def test_shear_yield_with_large_tension_cutoff(test, device):
    """Yield in shear with zero friction angle under a finite tension cut-off far beyond the stresses.

    With zero friction angle and cohesion, sheared material keeps no deviatoric stress; with cohesion
    ``c``, the principal stress difference stops at ``2 c`` (Tresca). A tensile strength of 1e15 Pa
    stands for material that resists any tension and must not change either.
    """
    cohesion = 1.0e3
    shear = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    confined = _isotropic(_PRESSURE)
    paths = [
        {"direction": shear, "initial_stress": confined, "tensile_strength": 1.0e15},
        {"direction": shear, "initial_stress": confined, "cohesion": cohesion, "tensile_strength": 1.0e15},
    ]
    stress, plastic_strain = _run_paths(device, paths, friction_angle=0.0)
    np.testing.assert_allclose(stress[0], confined, atol=1.0e-5 * _PRESSURE)
    principal = np.linalg.eigvalsh(stress[1])
    test.assertAlmostEqual(principal[-1] - principal[0], 2.0 * cohesion, delta=1.0e-3 * cohesion)
    test.assertAlmostEqual(np.trace(stress[1]) / 3.0, -_PRESSURE, delta=1.0e-5 * _PRESSURE)
    test.assertGreater(plastic_strain[0], 0.01)


def test_spin_rotates_stress(test, device):
    """Rotate the stress with the material under a pure spin, preserving its invariants.

    The confined initial stress lies inside the cohesionless yield surface, so
    the Mohr-Coulomb particle stays elastic like the linear elastic one.
    """
    # A quarter turn about z over the path.
    spin = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]) * (
        0.5 * math.pi / (_STEP_COUNT * _STRAIN_STEP)
    )
    initial = np.diag([-_PRESSURE, -0.5 * _PRESSURE, -0.5 * _PRESSURE])
    paths = [
        {"initial_stress": initial, "direction": spin, "material_model": _ELASTIC},
        {"initial_stress": initial, "direction": spin},
    ]
    stress, plastic_strain = _run_paths(device, paths)
    for s in stress:
        np.testing.assert_allclose(
            s, np.diag([-0.5 * _PRESSURE, -_PRESSURE, -0.5 * _PRESSURE]), atol=1.0e-4 * _PRESSURE
        )
    test.assertEqual(plastic_strain[1], 0.0)


class TestExplicitMPMMohrCoulomb(unittest.TestCase):
    pass


devices = get_test_devices()
for name, func in (
    ("test_triaxial_paths_reach_mohr_coulomb_ratio", test_triaxial_paths_reach_mohr_coulomb_ratio),
    ("test_plane_strain_path_reaches_friction_angle", test_plane_strain_path_reaches_friction_angle),
    ("test_apex_return", test_apex_return),
    ("test_tension_cutoff", test_tension_cutoff),
    ("test_shear_yield_with_large_tension_cutoff", test_shear_yield_with_large_tension_cutoff),
    ("test_spin_rotates_stress", test_spin_rotates_stress),
):
    add_function_test(TestExplicitMPMMohrCoulomb, name, func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
