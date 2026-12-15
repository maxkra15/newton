# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Small-strain elastoplastic stress update of the explicit MPM solver.

Stresses are Cauchy stresses with tension positive. Principal stresses are
ordered ``s1 >= s2 >= s3``, so ``s3`` is the most compressive one.

The Mohr-Coulomb criterion with friction angle ``phi`` and cohesion ``c`` reads,
in principal stresses,

.. math::

    f = k\\,s_1 - s_3 - \\sigma_c \\le 0, \\qquad
    k = \\frac{1 + \\sin\\phi}{1 - \\sin\\phi}, \\qquad
    \\sigma_c = 2 c \\sqrt{k},

and the plastic potential uses the dilatancy angle ``psi`` in place of
``phi``. A Rankine tension cut-off ``s1 <= t`` with associated flow bounds the
tensile stresses. Its strength is capped by the Mohr-Coulomb apex
``c cot(phi)``, so that the apex of the pyramid is always a corner of the
tension cut-off as well; the cut-off then supplies the volumetric flow that the
apex return needs when the dilatancy angle is small.

The return mapping works in principal stress space with the constant isotropic
elastic stiffness, as in Clausen, Damkilde & Andersen (2006, 2007): the trial
stress returns to one yield plane, to an edge where two planes meet, or to a
corner point. Each candidate solves for its plastic multipliers and is accepted
when it satisfies the Kuhn-Tucker conditions, which select exactly one of them
for linear yield planes and potentials with ``psi <= phi``.

References:
    - J. Clausen, L. Damkilde, L. Andersen (2006). Efficient return
      algorithms for associated plasticity with multiple yield planes.
      International Journal for Numerical Methods in Engineering 66(6),
      1036-1059.
    - J. Clausen, L. Damkilde, L. Andersen (2007). An efficient return
      algorithm for non-associated plasticity with linear yield criteria in
      principal stress space. Computers & Structures 85(23-24), 1795-1807.
    - E. A. de Souza Neto, D. Peric, D. R. J. Owen (2008). Computational
      Methods for Plasticity: Theory and Applications, chapter 8. Wiley.
    - T. J. R. Hughes, J. Winget (1980). Finite rotation effects in
      numerical integration of rate constitutive equations arising in
      large-deformation analysis. International Journal for Numerical
      Methods in Engineering 15(12), 1862-1867.
"""

from __future__ import annotations

import warp as wp

MATERIAL_LINEAR_ELASTIC = wp.constant(0)
"""Kernel value of ``SolverExplicitMPM.MaterialModel.LINEAR_ELASTIC``."""

MATERIAL_MOHR_COULOMB = wp.constant(1)
"""Kernel value of ``SolverExplicitMPM.MaterialModel.MOHR_COULOMB``."""

_NO_TENSION_LIMIT = wp.constant(1.0e30)
"""Tensile strength above which no tension cut-off or apex bounds the stress [Pa]."""

_RELATIVE_TOLERANCE = wp.constant(1.0e-5)
"""Tolerance of the Kuhn-Tucker checks, relative to the stress magnitude."""


@wp.func
def _apply_stiffness(b: wp.vec3, lam: float, two_g: float):
    """Apply the isotropic elastic stiffness in principal space to ``b``."""
    return lam * (b[0] + b[1] + b[2]) * wp.vec3(1.0) + two_g * b


@wp.func
def _is_ordered(s: wp.vec3, tol: float):
    return s[0] >= s[1] - tol and s[1] >= s[2] - tol


@wp.func
def _mohr_coulomb_admissible(s: wp.vec3, k: float, sigma_c: float, t: float, tol: float):
    """Check an ordered principal stress against the Mohr-Coulomb planes and the tension cut-off."""
    return k * s[0] - s[2] - sigma_c <= tol and s[0] - t <= tol


@wp.func
def _two_plane_return(
    s: wp.vec3,
    f_a: float,
    a_a: wp.vec3,
    r_a: wp.vec3,
    f_b: float,
    a_b: wp.vec3,
    r_b: wp.vec3,
    tol: float,
):
    """Return to the edge of two yield planes; ``r`` are the stiffness-scaled flow directions."""
    m00 = wp.dot(a_a, r_a)
    m01 = wp.dot(a_a, r_b)
    m10 = wp.dot(a_b, r_a)
    m11 = wp.dot(a_b, r_b)
    det = m00 * m11 - m01 * m10
    if wp.abs(det) <= 1.0e-30:
        return s, False
    x = (f_a * m11 - m01 * f_b) / det
    y = (m00 * f_b - m10 * f_a) / det
    valid = x * wp.length(r_a) >= -tol and y * wp.length(r_b) >= -tol
    return s - x * r_a - y * r_b, valid


@wp.func
def _corner_flow_is_admissible(d: wp.vec3, r_a: wp.vec3, r_b: wp.vec3, r_c: wp.vec3, tol: float):
    """Whether ``d`` lies in the cone spanned by three stiffness-scaled flow directions."""
    basis = wp.matrix_from_cols(r_a, r_b, r_c)
    det = wp.determinant(basis)
    if wp.abs(det) <= 1.0e-30:
        return False
    x = wp.inverse(basis) * d
    return x[0] * wp.length(r_a) >= -tol and x[1] * wp.length(r_b) >= -tol and x[2] * wp.length(r_c) >= -tol


@wp.func
def mohr_coulomb_return(
    s: wp.vec3,
    lam: float,
    two_g: float,
    sin_phi: float,
    sin_psi: float,
    cohesion: float,
    tensile_strength: float,
):
    """Return ordered trial principal stresses to the Mohr-Coulomb pyramid with tension cut-off.

    Args:
        s: Trial principal stresses ordered ``s1 >= s2 >= s3``, tension positive [Pa].
        lam: First Lame parameter [Pa].
        two_g: Twice the shear modulus [Pa].
        sin_phi: Sine of the friction angle.
        sin_psi: Sine of the dilatancy angle, at most ``sin_phi``.
        cohesion: Cohesion [Pa].
        tensile_strength: Tension cut-off [Pa]; values at or above the apex
            ``c cot(phi)`` leave the pure Mohr-Coulomb pyramid.

    Returns:
        The returned principal stresses, still ordered, in the same frame [Pa].
    """
    k = (1.0 + sin_phi) / (1.0 - sin_phi)
    m = (1.0 + sin_psi) / (1.0 - sin_psi)
    sigma_c = 2.0 * cohesion * wp.sqrt(k)

    # The apex c cot(phi) caps the tension cut-off; Tresca (phi = 0) has no apex.
    t = wp.min(tensile_strength, _NO_TENSION_LIMIT)
    if sin_phi > 1.0e-6:
        t = wp.min(t, sigma_c / (k - 1.0))
    has_corners = t < _NO_TENSION_LIMIT

    # The tolerance follows the stresses compared, not the cut-off: near the cut-off |s1| is about t, and a
    # cut-off far beyond the stresses (a material that resists any tension) must not hide yielding.
    scale = wp.max(wp.max(wp.abs(s[0]), wp.abs(s[2])), sigma_c)
    tol = _RELATIVE_TOLERANCE * scale + 1.0e-20

    f1 = k * s[0] - s[2] - sigma_c
    ft = s[0] - t
    if f1 <= tol and ft <= tol:
        return s

    # Yield-plane gradients a and stiffness-scaled flow directions r = D b in the ordered sextant:
    # f1 = k s1 - s3, f2 = k s2 - s3 (s1 = s2 edge), f3 = k s1 - s2 (s2 = s3 edge), and tension planes.
    a1 = wp.vec3(k, 0.0, -1.0)
    a2 = wp.vec3(0.0, k, -1.0)
    a3 = wp.vec3(k, -1.0, 0.0)
    r1 = _apply_stiffness(wp.vec3(m, 0.0, -1.0), lam, two_g)
    r2 = _apply_stiffness(wp.vec3(0.0, m, -1.0), lam, two_g)
    r3 = _apply_stiffness(wp.vec3(m, -1.0, 0.0), lam, two_g)
    e1 = wp.vec3(1.0, 0.0, 0.0)
    e2 = wp.vec3(0.0, 1.0, 0.0)
    q1 = _apply_stiffness(e1, lam, two_g)
    q2 = _apply_stiffness(e2, lam, two_g)

    # Main Mohr-Coulomb plane.
    plane = s - (f1 / wp.dot(a1, r1)) * r1
    if f1 > 0.0 and _is_ordered(plane, tol) and plane[0] - t <= tol:
        return plane

    if has_corners:
        # Tension cut-off plane; its return keeps s2 >= s3.
        sig = s - (ft / q1[0]) * q1
        if ft > 0.0 and sig[0] >= sig[1] - tol and k * sig[0] - sig[2] - sigma_c <= tol:
            return sig

    # Triaxial-compression edge s1 = s2 and triaxial-extension edge s2 = s3.
    f2 = k * s[1] - s[2] - sigma_c
    f3 = k * s[0] - s[1] - sigma_c
    sig, valid = _two_plane_return(s, f1, a1, r1, f2, a2, r2, tol)
    if valid and sig[1] >= sig[2] - tol and sig[0] - t <= tol:
        return sig
    sig, valid = _two_plane_return(s, f1, a1, r1, f3, a3, r3, tol)
    if valid and sig[0] >= sig[1] - tol and sig[0] - t <= tol:
        return sig

    if not has_corners:
        # Only reached through round-off: the Tresca edges cover every trial stress.
        return plane

    # Edge of the Mohr-Coulomb plane and the tension cut-off, and edge of two tension planes.
    sig, valid = _two_plane_return(s, f1, a1, r1, ft, e1, q1, tol)
    if valid and _is_ordered(sig, tol):
        return sig
    sig, valid = _two_plane_return(s, ft, e1, q1, s[1] - t, e2, q2, tol)
    if valid and sig[1] >= sig[2] - tol and _mohr_coulomb_admissible(sig, k, sigma_c, t, tol):
        return sig

    # Corner points. Four planes meet at the triaxial-compression corner, so test the cones of
    # each three of their flow directions (Caratheodory).
    corner = wp.vec3(t, t, k * t - sigma_c)
    d = s - corner
    if (
        _corner_flow_is_admissible(d, r1, r2, q1, tol)
        or _corner_flow_is_admissible(d, r1, r2, q2, tol)
        or _corner_flow_is_admissible(d, r1, q1, q2, tol)
        or _corner_flow_is_admissible(d, r2, q1, q2, tol)
    ):
        return corner
    corner = wp.vec3(t, k * t - sigma_c, k * t - sigma_c)
    if _corner_flow_is_admissible(s - corner, r1, r3, q1, tol):
        return corner

    # Apex of the tension cut-off, which coincides with the Mohr-Coulomb apex without cut-off.
    return wp.vec3(t, t, t)


@wp.func
def _sorted_eigen(q: wp.mat33, d: wp.vec3):
    """Order eigenvalues descending; returns them and the matching unit eigenvectors."""
    vt = wp.transpose(q)
    v0 = vt[0]
    v1 = vt[1]
    v2 = vt[2]
    s0 = d[0]
    s1 = d[1]
    s2 = d[2]
    if s0 < s1:
        tmp = s0
        s0 = s1
        s1 = tmp
        tmpv = v0
        v0 = v1
        v1 = tmpv
    if s1 < s2:
        tmp = s1
        s1 = s2
        s2 = tmp
        tmpv = v1
        v1 = v2
        v2 = tmpv
    if s0 < s1:
        tmp = s0
        s0 = s1
        s1 = tmp
        tmpv = v0
        v0 = v1
        v1 = tmpv
    return wp.vec3(s0, s1, s2), v0, v1, v2


@wp.func
def elastic_moduli(young_modulus: float, poisson_ratio: float):
    """Return the first Lame parameter and twice the shear modulus [Pa]."""
    two_g = young_modulus / (1.0 + poisson_ratio)
    lam = young_modulus * poisson_ratio / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    return lam, two_g


@wp.func
def elastic_trial_stress(
    stress: wp.mat33,
    velocity_gradient: wp.mat33,
    dt: float,
    young_modulus: float,
    poisson_ratio: float,
):
    """Rotate ``stress`` with the Hughes-Winget increment of the Jaumann rate and add the linear elastic
    increment of the strain increment ``dt * sym(L)``."""
    identity = wp.identity(n=3, dtype=float)
    spin = (0.5 * dt) * (velocity_gradient - wp.transpose(velocity_gradient))
    rotation = wp.inverse(identity - 0.5 * spin) * (identity + 0.5 * spin)
    strain = (0.5 * dt) * (velocity_gradient + wp.transpose(velocity_gradient))
    lam, two_g = elastic_moduli(young_modulus, poisson_ratio)
    return rotation * stress * wp.transpose(rotation) + (lam * wp.trace(strain)) * identity + two_g * strain


@wp.func
def return_to_yield_surface(
    trial: wp.mat33,
    material_model: int,
    young_modulus: float,
    poisson_ratio: float,
    friction_angle: float,
    dilatancy_angle: float,
    cohesion: float,
    tensile_strength: float,
):
    """Return a trial stress to the Mohr-Coulomb yield surface for :data:`MATERIAL_MOHR_COULOMB` particles.

    Returns:
        The admissible Cauchy stress [Pa] and the increment of equivalent
        deviatoric plastic strain ``sqrt(2/3 de:de)``.
    """
    if material_model != MATERIAL_MOHR_COULOMB:
        return trial, 0.0

    lam, two_g = elastic_moduli(young_modulus, poisson_ratio)
    q, d = wp.eig3(trial)
    s, v0, v1, v2 = _sorted_eigen(q, d)
    sin_phi = wp.sin(friction_angle)
    k = (1.0 + sin_phi) / (1.0 - sin_phi)
    sigma_c = 2.0 * cohesion * wp.sqrt(k)
    tol = _RELATIVE_TOLERANCE * wp.max(wp.max(wp.abs(s[0]), wp.abs(s[2])), sigma_c)
    if k * s[0] - s[2] - sigma_c <= tol and s[0] - tensile_strength <= tol:
        return trial, 0.0

    # The fixed Jacobi sweeps of eig3 occasionally leave off-diagonal residuals of order 1e-4;
    # a second decomposition of the nearly diagonal matrix removes them.
    q2, d2 = wp.eig3(wp.transpose(q) * trial * q)
    s, v0, v1, v2 = _sorted_eigen(q * q2, d2)
    returned = mohr_coulomb_return(s, lam, two_g, sin_phi, wp.sin(dilatancy_angle), cohesion, tensile_strength)

    # Subtract the plastic correction only, so that decomposition errors scale with it.
    c = s - returned
    corrected = trial - (c[0] * wp.outer(v0, v0) + c[1] * wp.outer(v1, v1) + c[2] * wp.outer(v2, v2))
    c_mean = (c[0] + c[1] + c[2]) / 3.0
    c_dev = c - wp.vec3(c_mean)
    plastic_strain = wp.sqrt(2.0 / 3.0) * wp.length(c_dev) / two_g
    return corrected, plastic_strain


@wp.func
def viscoplastic_relaxation(
    trial: wp.mat33,
    returned: wp.mat33,
    plastic_strain: float,
    dt: float,
    viscosity: float,
    young_modulus: float,
    poisson_ratio: float,
):
    """Relax a trial stress toward its returned stress over the relaxation time ``viscosity / G``.

    The Duvaut-Lions regularization of the plastic return (Simo & Hughes 1998, Computational Inelasticity,
    section 2.7) with backward Euler: ``sigma = (trial + (dt / tau) returned) / (1 + dt / tau)``. The stress
    exceeds the yield surface by about ``2 viscosity`` times the plastic strain rate, a Bingham overstress; with
    zero friction angle and cohesion, the deviatoric stress follows a Maxwell fluid that flows like a Newtonian
    fluid of this viscosity once its elastic shear has relaxed. Zero viscosity returns ``returned``.

    Returns:
        The stress [Pa] and the plastic strain increment scaled by the same weight.
    """
    if viscosity <= 0.0:
        return returned, plastic_strain
    shear_modulus = 0.5 * young_modulus / (1.0 + poisson_ratio)
    ratio = dt * shear_modulus / viscosity
    weight = ratio / (1.0 + ratio)
    return trial + weight * (returned - trial), weight * plastic_strain


@wp.func
def update_stress(
    stress: wp.mat33,
    velocity_gradient: wp.mat33,
    dt: float,
    material_model: int,
    young_modulus: float,
    poisson_ratio: float,
    friction_angle: float,
    dilatancy_angle: float,
    cohesion: float,
    tensile_strength: float,
):
    """Integrate the stress over one step of a velocity gradient.

    Rotates the previous stress with the Hughes-Winget increment of the
    Jaumann rate, adds the linear elastic trial increment of the strain
    increment ``dt * sym(L)``, and returns it to the Mohr-Coulomb yield surface
    for :data:`MATERIAL_MOHR_COULOMB` particles.

    Returns:
        The updated Cauchy stress [Pa] and the increment of equivalent
        deviatoric plastic strain ``sqrt(2/3 de:de)``.
    """
    trial = elastic_trial_stress(stress, velocity_gradient, dt, young_modulus, poisson_ratio)
    return return_to_yield_surface(
        trial, material_model, young_modulus, poisson_ratio, friction_angle, dilatancy_angle, cohesion, tensile_strength
    )
