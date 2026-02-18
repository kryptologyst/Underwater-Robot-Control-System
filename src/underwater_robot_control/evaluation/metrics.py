"""Evaluation metrics and leaderboard for underwater robot control.

This module provides comprehensive evaluation metrics for:
- Tracking performance (position, orientation, velocity)
- Control performance (effort, smoothness, stability)
- Energy consumption
- Safety metrics
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import signal

from ..utils.constants import (
    POSITION_TOLERANCE,
    ORIENTATION_TOLERANCE,
    VELOCITY_TOLERANCE,
    ANGULAR_VELOCITY_TOLERANCE,
)

logger = logging.getLogger(__name__)


class ControlMetrics:
    """Comprehensive control performance metrics for underwater robot."""

    def __init__(
        self,
        position_tolerance: float = POSITION_TOLERANCE,
        orientation_tolerance: float = ORIENTATION_TOLERANCE,
        velocity_tolerance: float = VELOCITY_TOLERANCE,
        angular_velocity_tolerance: float = ANGULAR_VELOCITY_TOLERANCE,
    ) -> None:
        """Initialize control metrics.

        Args:
            position_tolerance: Position tracking tolerance in meters
            orientation_tolerance: Orientation tracking tolerance in radians
            velocity_tolerance: Velocity tracking tolerance in m/s
            angular_velocity_tolerance: Angular velocity tracking tolerance in rad/s
        """
        self.position_tolerance = position_tolerance
        self.orientation_tolerance = orientation_tolerance
        self.velocity_tolerance = velocity_tolerance
        self.angular_velocity_tolerance = angular_velocity_tolerance

        # Metrics storage
        self.metrics_history: List[Dict[str, Any]] = []

    def compute_metrics(
        self,
        reference_trajectory: npt.NDArray[np.float64],
        actual_trajectory: npt.NDArray[np.float64],
        control_effort: npt.NDArray[np.float64],
        timestamps: npt.NDArray[np.float64],
    ) -> Dict[str, float]:
        """Compute comprehensive control metrics.

        Args:
            reference_trajectory: Reference trajectory [N, 13] (position, orientation, velocity, angular_velocity)
            actual_trajectory: Actual trajectory [N, 13]
            control_effort: Control effort [N, 6] (forces and torques)
            timestamps: Time stamps [N]

        Returns:
            Dictionary of computed metrics
        """
        metrics = {}

        # Position tracking metrics
        position_error = actual_trajectory[:, 0:3] - reference_trajectory[:, 0:3]
        metrics.update(self._compute_position_metrics(position_error, timestamps))

        # Orientation tracking metrics
        orientation_error = self._compute_orientation_error(
            reference_trajectory[:, 3:7], actual_trajectory[:, 3:7]
        )
        metrics.update(self._compute_orientation_metrics(orientation_error, timestamps))

        # Velocity tracking metrics
        velocity_error = actual_trajectory[:, 7:10] - reference_trajectory[:, 7:10]
        metrics.update(self._compute_velocity_metrics(velocity_error, timestamps))

        # Angular velocity tracking metrics
        angular_velocity_error = actual_trajectory[:, 10:13] - reference_trajectory[:, 10:13]
        metrics.update(self._compute_angular_velocity_metrics(angular_velocity_error, timestamps))

        # Control effort metrics
        metrics.update(self._compute_control_metrics(control_effort, timestamps))

        # Stability metrics
        metrics.update(self._compute_stability_metrics(actual_trajectory, timestamps))

        # Energy consumption
        metrics.update(self._compute_energy_metrics(control_effort, timestamps))

        # Success rate
        metrics.update(self._compute_success_metrics(
            position_error, orientation_error, velocity_error, angular_velocity_error
        ))

        # Store metrics
        self.metrics_history.append(metrics)

        return metrics

    def _compute_position_metrics(
        self, position_error: npt.NDArray[np.float64], timestamps: npt.NDArray[np.float64]
    ) -> Dict[str, float]:
        """Compute position tracking metrics."""
        metrics = {}

        # RMSE
        position_rmse = np.sqrt(np.mean(np.sum(position_error**2, axis=1)))
        metrics['position_rmse'] = position_rmse

        # MAE
        position_mae = np.mean(np.linalg.norm(position_error, axis=1))
        metrics['position_mae'] = position_mae

        # Maximum error
        position_max_error = np.max(np.linalg.norm(position_error, axis=1))
        metrics['position_max_error'] = position_max_error

        # Settling time (within tolerance)
        settling_time = self._compute_settling_time(
            np.linalg.norm(position_error, axis=1), self.position_tolerance, timestamps
        )
        metrics['position_settling_time'] = settling_time

        # Overshoot
        overshoot = self._compute_overshoot(np.linalg.norm(position_error, axis=1))
        metrics['position_overshoot'] = overshoot

        return metrics

    def _compute_orientation_metrics(
        self, orientation_error: npt.NDArray[np.float64], timestamps: npt.NDArray[np.float64]
    ) -> Dict[str, float]:
        """Compute orientation tracking metrics."""
        metrics = {}

        # RMSE
        orientation_rmse = np.sqrt(np.mean(np.sum(orientation_error**2, axis=1)))
        metrics['orientation_rmse'] = orientation_rmse

        # MAE
        orientation_mae = np.mean(np.linalg.norm(orientation_error, axis=1))
        metrics['orientation_mae'] = orientation_mae

        # Maximum error
        orientation_max_error = np.max(np.linalg.norm(orientation_error, axis=1))
        metrics['orientation_max_error'] = orientation_max_error

        # Settling time
        settling_time = self._compute_settling_time(
            np.linalg.norm(orientation_error, axis=1), self.orientation_tolerance, timestamps
        )
        metrics['orientation_settling_time'] = settling_time

        return metrics

    def _compute_velocity_metrics(
        self, velocity_error: npt.NDArray[np.float64], timestamps: npt.NDArray[np.float64]
    ) -> Dict[str, float]:
        """Compute velocity tracking metrics."""
        metrics = {}

        # RMSE
        velocity_rmse = np.sqrt(np.mean(np.sum(velocity_error**2, axis=1)))
        metrics['velocity_rmse'] = velocity_rmse

        # MAE
        velocity_mae = np.mean(np.linalg.norm(velocity_error, axis=1))
        metrics['velocity_mae'] = velocity_mae

        return metrics

    def _compute_angular_velocity_metrics(
        self, angular_velocity_error: npt.NDArray[np.float64], timestamps: npt.NDArray[np.float64]
    ) -> Dict[str, float]:
        """Compute angular velocity tracking metrics."""
        metrics = {}

        # RMSE
        angular_velocity_rmse = np.sqrt(np.mean(np.sum(angular_velocity_error**2, axis=1)))
        metrics['angular_velocity_rmse'] = angular_velocity_rmse

        # MAE
        angular_velocity_mae = np.mean(np.linalg.norm(angular_velocity_error, axis=1))
        metrics['angular_velocity_mae'] = angular_velocity_mae

        return metrics

    def _compute_control_metrics(
        self, control_effort: npt.NDArray[np.float64], timestamps: npt.NDArray[np.float64]
    ) -> Dict[str, float]:
        """Compute control effort metrics."""
        metrics = {}

        # Total control effort
        total_effort = np.sum(np.linalg.norm(control_effort, axis=1))
        metrics['total_control_effort'] = total_effort

        # Average control effort
        avg_effort = np.mean(np.linalg.norm(control_effort, axis=1))
        metrics['average_control_effort'] = avg_effort

        # Maximum control effort
        max_effort = np.max(np.linalg.norm(control_effort, axis=1))
        metrics['max_control_effort'] = max_effort

        # Control smoothness (jerk)
        if len(control_effort) > 1:
            dt = np.mean(np.diff(timestamps))
            control_jerk = np.diff(control_effort, axis=0) / dt
            jerk_magnitude = np.linalg.norm(control_jerk, axis=1)
            metrics['control_jerk'] = np.mean(jerk_magnitude)
        else:
            metrics['control_jerk'] = 0.0

        return metrics

    def _compute_stability_metrics(
        self, trajectory: npt.NDArray[np.float64], timestamps: npt.NDArray[np.float64]
    ) -> Dict[str, float]:
        """Compute stability metrics."""
        metrics = {}

        # Position stability (variance)
        position_variance = np.var(trajectory[:, 0:3], axis=0)
        metrics['position_stability'] = np.mean(position_variance)

        # Velocity stability
        velocity_variance = np.var(trajectory[:, 7:10], axis=0)
        metrics['velocity_stability'] = np.mean(velocity_variance)

        # Angular velocity stability
        angular_velocity_variance = np.var(trajectory[:, 10:13], axis=0)
        metrics['angular_velocity_stability'] = np.mean(angular_velocity_variance)

        return metrics

    def _compute_energy_metrics(
        self, control_effort: npt.NDArray[np.float64], timestamps: npt.NDArray[np.float64]
    ) -> Dict[str, float]:
        """Compute energy consumption metrics."""
        metrics = {}

        if len(timestamps) > 1:
            dt = np.mean(np.diff(timestamps))
            # Simple energy model: power = force^2 * resistance
            power = np.sum(control_effort**2, axis=1) * 0.1  # 0.1 is thruster resistance
            total_energy = np.sum(power * dt)
            metrics['total_energy'] = total_energy
            metrics['average_power'] = np.mean(power)
        else:
            metrics['total_energy'] = 0.0
            metrics['average_power'] = 0.0

        return metrics

    def _compute_success_metrics(
        self,
        position_error: npt.NDArray[np.float64],
        orientation_error: npt.NDArray[np.float64],
        velocity_error: npt.NDArray[np.float64],
        angular_velocity_error: npt.NDArray[np.float64],
    ) -> Dict[str, float]:
        """Compute success rate metrics."""
        metrics = {}

        # Position success rate
        position_success = np.linalg.norm(position_error, axis=1) < self.position_tolerance
        metrics['position_success_rate'] = np.mean(position_success)

        # Orientation success rate
        orientation_success = np.linalg.norm(orientation_error, axis=1) < self.orientation_tolerance
        metrics['orientation_success_rate'] = np.mean(orientation_success)

        # Overall success rate
        overall_success = position_success & orientation_success
        metrics['overall_success_rate'] = np.mean(overall_success)

        return metrics

    def _compute_orientation_error(
        self, reference_quat: npt.NDArray[np.float64], actual_quat: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Compute orientation error between quaternions."""
        # Convert quaternions to rotation matrices and compute error
        from scipy.spatial.transform import Rotation
        
        ref_rot = Rotation.from_quat(reference_quat[:, [1, 2, 3, 0]])
        actual_rot = Rotation.from_quat(actual_quat[:, [1, 2, 3, 0]])
        
        # Compute relative rotation
        error_rot = actual_rot.inv() * ref_rot
        
        # Convert to axis-angle representation
        error_axis_angle = error_rot.as_rotvec()
        
        return error_axis_angle

    def _compute_settling_time(
        self, error_signal: npt.NDArray[np.float64], tolerance: float, timestamps: npt.NDArray[np.float64]
    ) -> float:
        """Compute settling time for a given tolerance."""
        # Find when error stays within tolerance
        within_tolerance = error_signal < tolerance
        
        if not np.any(within_tolerance):
            return timestamps[-1]  # Never settled
        
        # Find last time error goes outside tolerance
        outside_tolerance = ~within_tolerance
        if np.any(outside_tolerance):
            last_outside_idx = np.where(outside_tolerance)[0][-1]
            settling_time = timestamps[last_outside_idx + 1] if last_outside_idx + 1 < len(timestamps) else timestamps[-1]
        else:
            settling_time = timestamps[0]  # Settled from the beginning
        
        return settling_time

    def _compute_overshoot(self, error_signal: npt.NDArray[np.float64]) -> float:
        """Compute overshoot percentage."""
        if len(error_signal) == 0:
            return 0.0
        
        steady_state_value = np.mean(error_signal[-int(len(error_signal) * 0.1):])  # Last 10%
        max_error = np.max(error_signal)
        
        if steady_state_value == 0:
            return 0.0
        
        overshoot = (max_error - steady_state_value) / abs(steady_state_value) * 100
        return max(0.0, overshoot)

    def get_leaderboard(self) -> pd.DataFrame:
        """Get leaderboard of all computed metrics.

        Returns:
            DataFrame with metrics for all runs
        """
        if not self.metrics_history:
            return pd.DataFrame()

        df = pd.DataFrame(self.metrics_history)
        return df

    def get_summary_statistics(self) -> Dict[str, Dict[str, float]]:
        """Get summary statistics across all runs.

        Returns:
            Dictionary with mean, std, min, max for each metric
        """
        if not self.metrics_history:
            return {}

        df = pd.DataFrame(self.metrics_history)
        summary = {}

        for column in df.columns:
            summary[column] = {
                'mean': df[column].mean(),
                'std': df[column].std(),
                'min': df[column].min(),
                'max': df[column].max(),
            }

        return summary
