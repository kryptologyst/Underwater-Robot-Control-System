"""Core underwater robot dynamics and control system.

This module provides the fundamental underwater robot model with hydrodynamics,
buoyancy, and various control algorithms including PID, MPC, and adaptive control.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.integrate import odeint
from scipy.spatial.transform import Rotation

from .utils.hydrodynamics import HydrodynamicModel
from .utils.sensors import SensorModel
from .utils.constants import GRAVITY, WATER_DENSITY, AIR_DENSITY

logger = logging.getLogger(__name__)


class UnderwaterRobot:
    """Underwater robot with 6-DOF dynamics and hydrodynamics.

    This class implements a comprehensive underwater robot model including:
    - 6-DOF rigid body dynamics
    - Hydrodynamic forces and moments
    - Buoyancy and gravity effects
    - Thruster dynamics
    - Sensor models

    Attributes:
        position: 3D position [x, y, z] in meters
        orientation: Quaternion orientation [w, x, y, z]
        velocity: Linear velocity [vx, vy, vz] in m/s
        angular_velocity: Angular velocity [wx, wy, wz] in rad/s
        mass: Total mass in kg
        inertia: 3x3 inertia matrix in kg⋅m²
        center_of_mass: Center of mass [x, y, z] in meters
        center_of_buoyancy: Center of buoyancy [x, y, z] in meters
        volume: Displaced volume in m³
        hydrodynamic_model: Hydrodynamic forces and moments model
        sensor_model: Sensor simulation model
    """

    def __init__(
        self,
        initial_position: npt.NDArray[np.float64] = np.array([0.0, 0.0, 0.0]),
        initial_orientation: npt.NDArray[np.float64] = np.array([1.0, 0.0, 0.0, 0.0]),
        initial_velocity: npt.NDArray[np.float64] = np.array([0.0, 0.0, 0.0]),
        initial_angular_velocity: npt.NDArray[np.float64] = np.array([0.0, 0.0, 0.0]),
        mass: float = 50.0,
        volume: float = 0.05,
        center_of_mass: npt.NDArray[np.float64] = np.array([0.0, 0.0, 0.0]),
        center_of_buoyancy: npt.NDArray[np.float64] = np.array([0.0, 0.0, 0.0]),
        inertia: Optional[npt.NDArray[np.float64]] = None,
        hydrodynamic_model: Optional[HydrodynamicModel] = None,
        sensor_model: Optional[SensorModel] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize the underwater robot.

        Args:
            initial_position: Initial 3D position [x, y, z] in meters
            initial_orientation: Initial quaternion orientation [w, x, y, z]
            initial_velocity: Initial linear velocity [vx, vy, vz] in m/s
            initial_angular_velocity: Initial angular velocity [wx, wy, wz] in rad/s
            mass: Total mass in kg
            volume: Displaced volume in m³
            center_of_mass: Center of mass [x, y, z] in meters
            center_of_buoyancy: Center of buoyancy [x, y, z] in meters
            inertia: 3x3 inertia matrix in kg⋅m²
            hydrodynamic_model: Hydrodynamic forces and moments model
            sensor_model: Sensor simulation model
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)

        # State variables
        self.position = initial_position.copy()
        self.orientation = initial_orientation.copy()
        self.velocity = initial_velocity.copy()
        self.angular_velocity = initial_angular_velocity.copy()

        # Physical properties
        self.mass = mass
        self.volume = volume
        self.center_of_mass = center_of_mass.copy()
        self.center_of_buoyancy = center_of_buoyancy.copy()

        # Inertia matrix (default for ellipsoid)
        if inertia is None:
            self.inertia = np.diag([mass * 0.1, mass * 0.1, mass * 0.05])
        else:
            self.inertia = inertia.copy()

        # Models
        self.hydrodynamic_model = (
            hydrodynamic_model or HydrodynamicModel(mass=mass, volume=volume)
        )
        self.sensor_model = sensor_model or SensorModel()

        # Control inputs
        self.thruster_forces = np.zeros(6)  # 6-DOF thruster forces
        self.external_forces = np.zeros(6)  # External forces and moments

        # State history for logging
        self.state_history: List[Dict[str, Any]] = []

    def get_state(self) -> npt.NDArray[np.float64]:
        """Get current robot state as a 13-element vector.

        Returns:
            State vector [x, y, z, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]
        """
        return np.concatenate([
            self.position,
            self.orientation,
            self.velocity,
            self.angular_velocity,
        ])

    def set_state(self, state: npt.NDArray[np.float64]) -> None:
        """Set robot state from a 13-element vector.

        Args:
            state: State vector [x, y, z, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]
        """
        self.position = state[0:3]
        self.orientation = state[3:7]
        self.velocity = state[7:10]
        self.angular_velocity = state[10:13]

    def get_rotation_matrix(self) -> npt.NDArray[np.float64]:
        """Get rotation matrix from quaternion.

        Returns:
            3x3 rotation matrix
        """
        return Rotation.from_quat(self.orientation[[1, 2, 3, 0]]).as_matrix()

    def get_euler_angles(self) -> npt.NDArray[np.float64]:
        """Get Euler angles (roll, pitch, yaw) from quaternion.

        Returns:
            Euler angles [roll, pitch, yaw] in radians
        """
        return Rotation.from_quat(self.orientation[[1, 2, 3, 0]]).as_euler('xyz')

    def dynamics(
        self,
        state: npt.NDArray[np.float64],
        t: float,
        thruster_forces: npt.NDArray[np.float64],
        external_forces: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Compute state derivatives for underwater robot dynamics.

        Args:
            state: Current state vector [x, y, z, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]
            t: Current time
            thruster_forces: Thruster forces and moments [Fx, Fy, Fz, Mx, My, Mz]
            external_forces: External forces and moments [Fx, Fy, Fz, Mx, My, Mz]

        Returns:
            State derivatives
        """
        # Extract state variables
        position = state[0:3]
        orientation = state[3:7]
        velocity = state[7:10]
        angular_velocity = state[10:13]

        # Normalize quaternion
        orientation = orientation / np.linalg.norm(orientation)

        # Rotation matrix
        R = Rotation.from_quat(orientation[[1, 2, 3, 0]]).as_matrix()

        # Gravity force in body frame
        gravity_body = R.T @ np.array([0, 0, -self.mass * GRAVITY])

        # Buoyancy force in body frame
        buoyancy_body = np.array([0, 0, WATER_DENSITY * GRAVITY * self.volume])

        # Hydrodynamic forces and moments
        hydro_forces, hydro_moments = self.hydrodynamic_model.compute_forces(
            velocity, angular_velocity, R
        )

        # Total forces and moments in body frame
        total_forces = (
            gravity_body
            + buoyancy_body
            + hydro_forces
            + thruster_forces[0:3]
            + external_forces[0:3]
        )
        total_moments = (
            hydro_moments
            + thruster_forces[3:6]
            + external_forces[3:6]
        )

        # Add restoring moments due to center of mass and buoyancy offset
        com_offset = self.center_of_mass - self.center_of_buoyancy
        restoring_moments = np.cross(com_offset, gravity_body + buoyancy_body)
        total_moments += restoring_moments

        # Linear acceleration
        linear_acceleration = total_forces / self.mass

        # Angular acceleration
        angular_acceleration = np.linalg.solve(
            self.inertia,
            total_moments - np.cross(angular_velocity, self.inertia @ angular_velocity)
        )

        # Quaternion derivative
        quat_derivative = 0.5 * np.array([
            -orientation[1] * angular_velocity[0] - orientation[2] * angular_velocity[1] - orientation[3] * angular_velocity[2],
            orientation[0] * angular_velocity[0] + orientation[2] * angular_velocity[2] - orientation[3] * angular_velocity[1],
            orientation[0] * angular_velocity[1] - orientation[1] * angular_velocity[2] + orientation[3] * angular_velocity[0],
            orientation[0] * angular_velocity[2] + orientation[1] * angular_velocity[1] - orientation[2] * angular_velocity[0],
        ])

        # Position derivative (transform velocity to world frame)
        position_derivative = R @ velocity

        return np.concatenate([
            position_derivative,
            quat_derivative,
            linear_acceleration,
            angular_acceleration,
        ])

    def step(
        self,
        dt: float,
        thruster_forces: Optional[npt.NDArray[np.float64]] = None,
        external_forces: Optional[npt.NDArray[np.float64]] = None,
    ) -> None:
        """Integrate robot dynamics for one time step.

        Args:
            dt: Time step in seconds
            thruster_forces: Thruster forces and moments [Fx, Fy, Fz, Mx, My, Mz]
            external_forces: External forces and moments [Fx, Fy, Fz, Mx, My, Mz]
        """
        if thruster_forces is None:
            thruster_forces = self.thruster_forces
        if external_forces is None:
            external_forces = self.external_forces

        # Current state
        current_state = self.get_state()

        # Integrate dynamics
        t_span = np.array([0.0, dt])
        sol = odeint(
            self.dynamics,
            current_state,
            t_span,
            args=(thruster_forces, external_forces),
            rtol=1e-6,
            atol=1e-8,
        )

        # Update state
        self.set_state(sol[-1])

        # Log state
        self.state_history.append({
            'time': len(self.state_history) * dt,
            'position': self.position.copy(),
            'orientation': self.orientation.copy(),
            'velocity': self.velocity.copy(),
            'angular_velocity': self.angular_velocity.copy(),
            'thruster_forces': thruster_forces.copy(),
            'external_forces': external_forces.copy(),
        })

    def get_sensor_measurements(self) -> Dict[str, npt.NDArray[np.float64]]:
        """Get simulated sensor measurements.

        Returns:
            Dictionary of sensor measurements
        """
        return self.sensor_model.get_measurements(
            self.position,
            self.orientation,
            self.velocity,
            self.angular_velocity,
        )

    def reset(
        self,
        position: Optional[npt.NDArray[np.float64]] = None,
        orientation: Optional[npt.NDArray[np.float64]] = None,
        velocity: Optional[npt.NDArray[np.float64]] = None,
        angular_velocity: Optional[npt.NDArray[np.float64]] = None,
    ) -> None:
        """Reset robot to initial state.

        Args:
            position: New position [x, y, z]
            orientation: New orientation quaternion [w, x, y, z]
            velocity: New linear velocity [vx, vy, vz]
            angular_velocity: New angular velocity [wx, wy, wz]
        """
        if position is not None:
            self.position = position.copy()
        if orientation is not None:
            self.orientation = orientation.copy()
        if velocity is not None:
            self.velocity = velocity.copy()
        if angular_velocity is not None:
            self.angular_velocity = angular_velocity.copy()

        # Clear history
        self.state_history.clear()

    def get_energy_consumption(self) -> float:
        """Calculate total energy consumption from thruster forces.

        Returns:
            Total energy consumption in Joules
        """
        if not self.state_history:
            return 0.0

        total_energy = 0.0
        for i in range(1, len(self.state_history)):
            dt = self.state_history[i]['time'] - self.state_history[i-1]['time']
            forces = self.state_history[i]['thruster_forces']
            # Simple energy model: power = force^2 * resistance
            power = np.sum(forces**2) * 0.1  # 0.1 is thruster resistance
            total_energy += power * dt

        return total_energy
