"""Hydrodynamic model for underwater robot dynamics.

This module implements hydrodynamic forces and moments including:
- Added mass effects
- Drag forces (linear and quadratic)
- Lift forces
- Coriolis and centripetal effects
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)


class HydrodynamicModel:
    """Hydrodynamic model for underwater robot.

    Implements the standard underwater vehicle dynamics model including
    added mass, drag, and Coriolis effects.

    Attributes:
        mass: Vehicle mass in kg
        volume: Displaced volume in m³
        added_mass: 6x6 added mass matrix
        drag_linear: 6x6 linear drag matrix
        drag_quadratic: 6x6 quadratic drag matrix
        lift_coefficients: Lift force coefficients
    """

    def __init__(
        self,
        mass: float = 50.0,
        volume: float = 0.05,
        added_mass: Optional[npt.NDArray[np.float64]] = None,
        drag_linear: Optional[npt.NDArray[np.float64]] = None,
        drag_quadratic: Optional[npt.NDArray[np.float64]] = None,
    ) -> None:
        """Initialize hydrodynamic model.

        Args:
            mass: Vehicle mass in kg
            volume: Displaced volume in m³
            added_mass: 6x6 added mass matrix
            drag_linear: 6x6 linear drag matrix
            drag_quadratic: 6x6 quadratic drag matrix
        """
        self.mass = mass
        self.volume = volume

        # Default added mass matrix (diagonal approximation)
        if added_mass is None:
            self.added_mass = np.diag([
                mass * 0.1,  # Surge
                mass * 0.1,  # Sway
                mass * 0.1,  # Heave
                mass * 0.01,  # Roll
                mass * 0.01,  # Pitch
                mass * 0.01,  # Yaw
            ])
        else:
            self.added_mass = added_mass.copy()

        # Default linear drag matrix
        if drag_linear is None:
            self.drag_linear = np.diag([
                10.0,  # Surge
                10.0,  # Sway
                10.0,  # Heave
                1.0,   # Roll
                1.0,   # Pitch
                1.0,   # Yaw
            ])
        else:
            self.drag_linear = drag_linear.copy()

        # Default quadratic drag matrix
        if drag_quadratic is None:
            self.drag_quadratic = np.diag([
                50.0,  # Surge
                50.0,  # Sway
                50.0,  # Heave
                5.0,   # Roll
                5.0,   # Pitch
                5.0,   # Yaw
            ])
        else:
            self.drag_quadratic = drag_quadratic.copy()

    def compute_forces(
        self,
        velocity: npt.NDArray[np.float64],
        angular_velocity: npt.NDArray[np.float64],
        rotation_matrix: npt.NDArray[np.float64],
    ) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Compute hydrodynamic forces and moments.

        Args:
            velocity: Linear velocity [vx, vy, vz] in m/s
            angular_velocity: Angular velocity [wx, wy, wz] in rad/s
            rotation_matrix: 3x3 rotation matrix from body to world frame

        Returns:
            Tuple of (hydrodynamic_forces, hydrodynamic_moments) in body frame
        """
        # Combined velocity vector [vx, vy, vz, wx, wy, wz]
        vel_vector = np.concatenate([velocity, angular_velocity])

        # Added mass effects
        added_mass_forces = -self.added_mass @ np.concatenate([
            np.cross(angular_velocity, velocity),  # Linear acceleration due to rotation
            np.cross(angular_velocity, angular_velocity),  # Angular acceleration
        ])

        # Linear drag forces
        linear_drag = -self.drag_linear @ vel_vector

        # Quadratic drag forces
        quadratic_drag = -self.drag_quadratic @ (np.abs(vel_vector) * vel_vector)

        # Total hydrodynamic forces and moments
        total_hydro = added_mass_forces + linear_drag + quadratic_drag

        # Separate forces and moments
        hydro_forces = total_hydro[0:3]
        hydro_moments = total_hydro[3:6]

        return hydro_forces, hydro_moments

    def get_added_mass_matrix(self) -> npt.NDArray[np.float64]:
        """Get the added mass matrix.

        Returns:
            6x6 added mass matrix
        """
        return self.added_mass.copy()

    def get_drag_matrix(self) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Get drag matrices.

        Returns:
            Tuple of (linear_drag_matrix, quadratic_drag_matrix)
        """
        return self.drag_linear.copy(), self.drag_quadratic.copy()

    def update_parameters(
        self,
        added_mass: Optional[npt.NDArray[np.float64]] = None,
        drag_linear: Optional[npt.NDArray[np.float64]] = None,
        drag_quadratic: Optional[npt.NDArray[np.float64]] = None,
    ) -> None:
        """Update hydrodynamic parameters.

        Args:
            added_mass: New 6x6 added mass matrix
            drag_linear: New 6x6 linear drag matrix
            drag_quadratic: New 6x6 quadratic drag matrix
        """
        if added_mass is not None:
            self.added_mass = added_mass.copy()
        if drag_linear is not None:
            self.drag_linear = drag_linear.copy()
        if drag_quadratic is not None:
            self.drag_quadratic = drag_quadratic.copy()
