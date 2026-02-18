"""Sensor models for underwater robot simulation.

This module provides realistic sensor models including:
- IMU (accelerometer, gyroscope, magnetometer)
- Pressure sensor (depth)
- DVL (Doppler Velocity Log)
- Camera with underwater effects
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class SensorModel:
    """Sensor model for underwater robot.

    Provides realistic sensor measurements with noise and bias models.
    """

    def __init__(
        self,
        imu_noise_std: float = 0.01,
        pressure_noise_std: float = 0.1,
        dvl_noise_std: float = 0.05,
        camera_noise_std: float = 0.02,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize sensor model.

        Args:
            imu_noise_std: Standard deviation of IMU noise
            pressure_noise_std: Standard deviation of pressure sensor noise
            dvl_noise_std: Standard deviation of DVL noise
            camera_noise_std: Standard deviation of camera noise
            seed: Random seed for reproducibility
        """
        self.imu_noise_std = imu_noise_std
        self.pressure_noise_std = pressure_noise_std
        self.dvl_noise_std = dvl_noise_std
        self.camera_noise_std = camera_noise_std

        if seed is not None:
            np.random.seed(seed)

        # Sensor biases (constant offsets)
        self.imu_bias = np.random.normal(0, 0.001, 6)  # 3 accel + 3 gyro
        self.pressure_bias = np.random.normal(0, 0.01)
        self.dvl_bias = np.random.normal(0, 0.01, 3)

    def get_measurements(
        self,
        position: npt.NDArray[np.float64],
        orientation: npt.NDArray[np.float64],
        velocity: npt.NDArray[np.float64],
        angular_velocity: npt.NDArray[np.float64],
    ) -> Dict[str, npt.NDArray[np.float64]]:
        """Get simulated sensor measurements.

        Args:
            position: Robot position [x, y, z]
            orientation: Robot orientation quaternion [w, x, y, z]
            velocity: Robot linear velocity [vx, vy, vz]
            angular_velocity: Robot angular velocity [wx, wy, wz]

        Returns:
            Dictionary of sensor measurements
        """
        measurements = {}

        # IMU measurements
        measurements.update(self._get_imu_measurements(
            orientation, velocity, angular_velocity
        ))

        # Pressure sensor (depth)
        measurements['pressure'] = self._get_pressure_measurement(position)

        # DVL measurements
        measurements.update(self._get_dvl_measurements(velocity))

        # Camera measurements (simplified)
        measurements.update(self._get_camera_measurements(position, orientation))

        return measurements

    def _get_imu_measurements(
        self,
        orientation: npt.NDArray[np.float64],
        velocity: npt.NDArray[np.float64],
        angular_velocity: npt.NDArray[np.float64],
    ) -> Dict[str, npt.NDArray[np.float64]]:
        """Get IMU measurements (accelerometer, gyroscope, magnetometer).

        Args:
            orientation: Robot orientation quaternion [w, x, y, z]
            velocity: Robot linear velocity [vx, vy, vz]
            angular_velocity: Robot angular velocity [wx, wy, wz]

        Returns:
            Dictionary with IMU measurements
        """
        # Rotation matrix
        R = Rotation.from_quat(orientation[[1, 2, 3, 0]]).as_matrix()

        # Accelerometer: gravity + linear acceleration in body frame
        gravity_world = np.array([0, 0, -9.81])
        gravity_body = R.T @ gravity_world

        # Add noise and bias
        accel_noise = np.random.normal(0, self.imu_noise_std, 3)
        accelerometer = gravity_body + accel_noise + self.imu_bias[0:3]

        # Gyroscope: angular velocity + noise and bias
        gyro_noise = np.random.normal(0, self.imu_noise_std, 3)
        gyroscope = angular_velocity + gyro_noise + self.imu_bias[3:6]

        # Magnetometer: magnetic field in body frame
        magnetic_field_world = np.array([0.2, 0.0, 0.4])  # Simplified magnetic field
        magnetic_field_body = R.T @ magnetic_field_world
        mag_noise = np.random.normal(0, self.imu_noise_std, 3)
        magnetometer = magnetic_field_body + mag_noise

        return {
            'accelerometer': accelerometer,
            'gyroscope': gyroscope,
            'magnetometer': magnetometer,
        }

    def _get_pressure_measurement(
        self, position: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Get pressure sensor measurement (depth).

        Args:
            position: Robot position [x, y, z]

        Returns:
            Pressure measurement in Pa
        """
        # Depth is negative z (assuming z=0 is surface)
        depth = -position[2]
        
        # Pressure = atmospheric + water pressure
        atmospheric_pressure = 101325.0  # Pa
        water_pressure = 1000.0 * 9.81 * depth  # Pa
        
        pressure = atmospheric_pressure + water_pressure
        
        # Add noise and bias
        noise = np.random.normal(0, self.pressure_noise_std)
        return np.array([pressure + noise + self.pressure_bias])

    def _get_dvl_measurements(
        self, velocity: npt.NDArray[np.float64]
    ) -> Dict[str, npt.NDArray[np.float64]]:
        """Get DVL measurements.

        Args:
            velocity: Robot linear velocity [vx, vy, vz]

        Returns:
            Dictionary with DVL measurements
        """
        # DVL measures velocity relative to seafloor
        # Simplified: assume perfect bottom lock
        dvl_noise = np.random.normal(0, self.dvl_noise_std, 3)
        dvl_velocity = velocity + dvl_noise + self.dvl_bias

        return {
            'dvl_velocity': dvl_velocity,
            'dvl_altitude': np.array([2.0]),  # Simplified altitude measurement
        }

    def _get_camera_measurements(
        self,
        position: npt.NDArray[np.float64],
        orientation: npt.NDArray[np.float64],
    ) -> Dict[str, npt.NDArray[np.float64]]:
        """Get camera measurements (simplified).

        Args:
            position: Robot position [x, y, z]
            orientation: Robot orientation quaternion [w, x, y, z]

        Returns:
            Dictionary with camera measurements
        """
        # Simplified camera model - just return position and orientation
        # In a real implementation, this would include image processing
        camera_noise = np.random.normal(0, self.camera_noise_std, 7)
        
        return {
            'camera_position': position + camera_noise[0:3],
            'camera_orientation': orientation + camera_noise[3:7],
        }

    def update_bias(
        self,
        imu_bias: Optional[npt.NDArray[np.float64]] = None,
        pressure_bias: Optional[float] = None,
        dvl_bias: Optional[npt.NDArray[np.float64]] = None,
    ) -> None:
        """Update sensor biases.

        Args:
            imu_bias: New IMU bias [accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z]
            pressure_bias: New pressure sensor bias
            dvl_bias: New DVL bias [vx, vy, vz]
        """
        if imu_bias is not None:
            self.imu_bias = imu_bias.copy()
        if pressure_bias is not None:
            self.pressure_bias = pressure_bias
        if dvl_bias is not None:
            self.dvl_bias = dvl_bias.copy()
