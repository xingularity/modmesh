# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING


import unittest

import numpy as np

from solvcon.track import kalmanfilter
from solvcon.track.kalmanfilter import (
    WGS84_GM,
    WGS84_J2,
    WGS84_SEMI_MAJOR,
    InertialKalmanFilter,
    quat_identity,
    quat_multiply,
    quat_to_dcm,
    rotvec_to_quat,
)


DT = 0.02
ZERO3 = np.zeros(3, dtype='float64')
EYE3 = np.eye(3, dtype='float64')


def _rest_state():
    state = np.zeros(10, dtype='float64')
    state[0] = WGS84_SEMI_MAJOR
    state[9] = 1.0
    return state


def _two_body_gravity(position):
    position = np.asarray(position, dtype='float64')
    r = float(np.linalg.norm(position))
    return -WGS84_GM * position / r ** 3


class QuaternionMathTC(unittest.TestCase):

    def test_skew_matches_cross_product(self):
        v = np.array([0.3, -1.2, 2.5], dtype='float64')
        u = np.array([-0.7, 0.4, 1.1], dtype='float64')
        np.testing.assert_allclose(
            kalmanfilter._skew(v) @ u, np.cross(v, u), atol=1e-15,
        )

    def test_skew_antisymmetric(self):
        m = kalmanfilter._skew(np.array([1.0, 2.0, 3.0], dtype='float64'))
        np.testing.assert_array_equal(m.T, -m)

    def test_identity_value(self):
        np.testing.assert_array_equal(
            quat_identity(), [0.0, 0.0, 0.0, 1.0],
        )

    def test_multiply_identity_is_neutral(self):
        q = rotvec_to_quat([0.3, -0.5, 0.8])
        np.testing.assert_allclose(
            quat_multiply(q, quat_identity()), q, atol=1e-15,
        )
        np.testing.assert_allclose(
            quat_multiply(quat_identity(), q), q, atol=1e-15,
        )

    def test_multiply_breckenridge_basis_products(self):
        i = [1.0, 0.0, 0.0, 0.0]
        j = [0.0, 1.0, 0.0, 0.0]
        np.testing.assert_allclose(
            quat_multiply(i, j), [0.0, 0.0, -1.0, 0.0], atol=1e-15,
        )
        np.testing.assert_allclose(
            quat_multiply(j, i), [0.0, 0.0, 1.0, 0.0], atol=1e-15,
        )

    def test_multiply_preserves_unit_norm(self):
        q1 = rotvec_to_quat([0.2, 0.1, -0.4])
        q2 = rotvec_to_quat([-0.3, 0.7, 0.5])
        norm = float(np.linalg.norm(quat_multiply(q1, q2)))
        self.assertAlmostEqual(norm, 1.0, places=12)

    def test_multiply_dcm_homomorphism(self):
        q1 = rotvec_to_quat([0.2, 0.1, -0.4])
        q2 = rotvec_to_quat([-0.3, 0.7, 0.5])
        np.testing.assert_allclose(
            quat_to_dcm(quat_multiply(q1, q2)),
            quat_to_dcm(q1) @ quat_to_dcm(q2),
            atol=1e-12,
        )

    def test_dcm_of_identity(self):
        np.testing.assert_array_equal(
            quat_to_dcm(quat_identity()), EYE3,
        )

    def test_dcm_orthonormal_proper(self):
        r = quat_to_dcm(rotvec_to_quat([0.4, -0.9, 1.3]))
        np.testing.assert_allclose(r @ r.T, EYE3, atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(r)), 1.0, places=12)

    def test_dcm_quarter_turn_convention(self):
        q = rotvec_to_quat([0.0, 0.0, np.pi / 2.0])
        np.testing.assert_allclose(
            quat_to_dcm(q) @ [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], atol=1e-15,
        )

    def test_rotvec_zero_gives_identity(self):
        np.testing.assert_array_equal(
            rotvec_to_quat(ZERO3), quat_identity(),
        )

    def test_rotvec_small_angle_series(self):
        theta = np.array([1.0e-13, 0.0, 0.0], dtype='float64')
        q = rotvec_to_quat(theta)
        np.testing.assert_allclose(
            q, [5.0e-14, 0.0, 0.0, 1.0], rtol=1e-6, atol=0.0,
        )

    def test_rotvec_half_turn_about_z(self):
        q = rotvec_to_quat([0.0, 0.0, np.pi])
        np.testing.assert_allclose(
            q, [0.0, 0.0, 1.0, 0.0], atol=1e-15,
        )

    def test_rotvec_dcm_matches_rodrigues(self):
        for theta in ([0.5, 0.0, 0.0], [0.1, -0.7, 0.4], [-1.2, 0.3, 2.1]):
            theta = np.asarray(theta, dtype='float64')
            angle = float(np.linalg.norm(theta))
            axis = theta / angle
            expected = (
                np.cos(angle) * EYE3
                + (1.0 - np.cos(angle)) * np.outer(axis, axis)
                - np.sin(angle) * kalmanfilter._skew(axis)
            )
            np.testing.assert_allclose(
                quat_to_dcm(rotvec_to_quat(theta)), expected, atol=1e-12,
            )


class GravityModelTC(unittest.TestCase):

    def test_two_body_equator_value(self):
        kf = InertialKalmanFilter(_rest_state(), dt=DT, use_j2=False)
        g = kf.gravity([WGS84_SEMI_MAJOR, 0.0, 0.0])
        expected = -WGS84_GM / WGS84_SEMI_MAJOR ** 2
        np.testing.assert_allclose(g, [expected, 0.0, 0.0], rtol=1e-14)

    def test_two_body_general_position(self):
        kf = InertialKalmanFilter(_rest_state(), dt=DT, use_j2=False)
        p = np.array([3.0e6, -4.0e6, 2.5e6], dtype='float64')
        np.testing.assert_allclose(
            kf.gravity(p), _two_body_gravity(p), rtol=1e-14,
        )

    def test_j2_equator_scale(self):
        kf = InertialKalmanFilter(_rest_state(), dt=DT, use_j2=True)
        g = kf.gravity([WGS84_SEMI_MAJOR, 0.0, 0.0])
        expected_x = (
            -WGS84_GM / WGS84_SEMI_MAJOR ** 2 * (1.0 + 1.5 * WGS84_J2)
        )
        np.testing.assert_allclose(
            g, [expected_x, 0.0, 0.0], rtol=1e-12, atol=1e-15,
        )

    def test_j2_pole_scale(self):
        kf = InertialKalmanFilter(_rest_state(), dt=DT, use_j2=True)
        g = kf.gravity([0.0, 0.0, WGS84_SEMI_MAJOR])
        expected_z = (
            -WGS84_GM / WGS84_SEMI_MAJOR ** 2 * (1.0 - 3.0 * WGS84_J2)
        )
        np.testing.assert_allclose(
            g, [0.0, 0.0, expected_z], rtol=1e-12, atol=1e-15,
        )

    def test_zero_position_returns_zero(self):
        kf = InertialKalmanFilter(_rest_state(), dt=DT)
        np.testing.assert_array_equal(kf.gravity(ZERO3), ZERO3)


class FilterConstructionTC(unittest.TestCase):

    def test_rejects_wrong_state_shape(self):
        with self.assertRaisesRegex(
            ValueError, "initial_state must have shape",
        ):
            InertialKalmanFilter(np.zeros(9, dtype='float64'), dt=DT)

    def test_rejects_zero_quaternion(self):
        with self.assertRaisesRegex(ValueError, "zero norm"):
            InertialKalmanFilter(np.zeros(10, dtype='float64'), dt=DT)

    def test_rejects_zero_dt(self):
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            InertialKalmanFilter(_rest_state(), dt=0.0)

    def test_rejects_negative_dt(self):
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            InertialKalmanFilter(_rest_state(), dt=-DT)

    def test_normalizes_initial_quaternion(self):
        state = _rest_state()
        state[6:10] = [0.0, 3.0, 0.0, 4.0]
        kf = InertialKalmanFilter(state, dt=DT)
        np.testing.assert_allclose(
            kf.quaternion, [0.0, 0.6, 0.0, 0.8], rtol=1e-15,
        )

    def test_does_not_mutate_input_state(self):
        state = _rest_state()
        state[6:10] = [0.0, 3.0, 0.0, 4.0]
        before = state.copy()
        InertialKalmanFilter(state, dt=DT)
        np.testing.assert_array_equal(state, before)

    def test_state_roundtrip(self):
        state = np.array(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0],
            dtype='float64',
        )
        kf = InertialKalmanFilter(state, dt=DT)
        np.testing.assert_array_equal(kf.position, [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(kf.velocity, [4.0, 5.0, 6.0])
        np.testing.assert_array_equal(kf.quaternion, [0.0, 0.0, 0.0, 1.0])

    def test_covariance_shape(self):
        kf = InertialKalmanFilter(_rest_state(), dt=DT)
        self.assertEqual(kf.covariance.shape, (10, 10))


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
