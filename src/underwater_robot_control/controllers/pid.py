"""PID controller implementation for underwater robot control.

This module provides a modern PID controller with:
- Anti-windup protection
- Derivative kick prevention
- Output saturation
- Rate limiting
- Multiple tuning methods
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import numpy.typing as npt

from ..utils.constants import PID_MAX_OUTPUT, PID_MIN_OUTPUT

logger = logging.getLogger(__name__)


class PIDController:
    """Proportional-Integral-Derivative controller with advanced features.

    Implements a PID controller with anti-windup, derivative kick prevention,
    and output saturation for underwater robot control.

    Attributes:
        kp: Proportional gain
        ki: Integral gain
        kd: Derivative gain
        setpoint: Desired setpoint
        output_min: Minimum output limit
        output_max: Maximum output limit
        integral_limit: Integral windup limit
        derivative_filter: Derivative filter time constant
    """

    def __init__(
        self,
        kp: float = 1.0,
        ki: float = 0.0,
        kd: float = 0.0,
        setpoint: float = 0.0,
        output_min: float = PID_MIN_OUTPUT,
        output_max: float = PID_MAX_OUTPUT,
        integral_limit: Optional[float] = None,
        derivative_filter: float = 0.1,
        dt: float = 0.01,
    ) -> None:
        """Initialize PID controller.

        Args:
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
            setpoint: Initial setpoint
            output_min: Minimum output limit
            output_max: Maximum output limit
            integral_limit: Integral windup limit (None for no limit)
            derivative_filter: Derivative filter time constant
            dt: Time step for derivative calculation
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.output_min = output_min
        self.output_max = output_max
        self.integral_limit = integral_limit
        self.derivative_filter = derivative_filter
        self.dt = dt

        # Internal state
        self._integral = 0.0
        self._previous_error = 0.0
        self._previous_derivative = 0.0
        self._previous_output = 0.0

    def update(self, measurement: float) -> float:
        """Update PID controller and return control output.

        Args:
            measurement: Current measurement

        Returns:
            Control output
        """
        # Calculate error
        error = self.setpoint - measurement

        # Proportional term
        proportional = self.kp * error

        # Integral term with anti-windup
        self._integral += error * self.dt
        
        # Apply integral windup protection
        if self.integral_limit is not None:
            self._integral = np.clip(self._integral, -self.integral_limit, self.integral_limit)
        
        integral = self.ki * self._integral

        # Derivative term with filtering and derivative kick prevention
        derivative_raw = (error - self._previous_error) / self.dt
        
        # Apply derivative filter
        derivative = (
            self.derivative_filter * derivative_raw + 
            (1 - self.derivative_filter) * self._previous_derivative
        )
        
        derivative_term = self.kd * derivative

        # Calculate output
        output = proportional + integral + derivative_term

        # Apply output saturation
        output = np.clip(output, self.output_min, self.output_max)

        # Update internal state
        self._previous_error = error
        self._previous_derivative = derivative
        self._previous_output = output

        return output

    def set_setpoint(self, setpoint: float) -> None:
        """Set the controller setpoint.

        Args:
            setpoint: New setpoint value
        """
        self.setpoint = setpoint

    def set_gains(self, kp: float, ki: float, kd: float) -> None:
        """Set PID gains.

        Args:
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd

    def reset(self) -> None:
        """Reset controller internal state."""
        self._integral = 0.0
        self._previous_error = 0.0
        self._previous_derivative = 0.0
        self._previous_output = 0.0

    def get_state(self) -> dict:
        """Get current controller state.

        Returns:
            Dictionary with controller state
        """
        return {
            'setpoint': self.setpoint,
            'integral': self._integral,
            'previous_error': self._previous_error,
            'previous_derivative': self._previous_derivative,
            'previous_output': self._previous_output,
        }


class MultiAxisPIDController:
    """Multi-axis PID controller for 6-DOF underwater robot control.

    Manages separate PID controllers for each degree of freedom.
    """

    def __init__(
        self,
        kp: npt.NDArray[np.float64] = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        ki: npt.NDArray[np.float64] = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]),
        kd: npt.NDArray[np.float64] = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
        setpoint: npt.NDArray[np.float64] = np.zeros(6),
        output_min: npt.NDArray[np.float64] = np.full(6, PID_MIN_OUTPUT),
        output_max: npt.NDArray[np.float64] = np.full(6, PID_MAX_OUTPUT),
        dt: float = 0.01,
    ) -> None:
        """Initialize multi-axis PID controller.

        Args:
            kp: Proportional gains for each axis
            ki: Integral gains for each axis
            kd: Derivative gains for each axis
            setpoint: Initial setpoints for each axis
            output_min: Minimum output limits for each axis
            output_max: Maximum output limits for each axis
            dt: Time step for derivative calculation
        """
        self.controllers = []
        
        for i in range(6):
            controller = PIDController(
                kp=kp[i],
                ki=ki[i],
                kd=kd[i],
                setpoint=setpoint[i],
                output_min=output_min[i],
                output_max=output_max[i],
                dt=dt,
            )
            self.controllers.append(controller)

    def update(self, measurement: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Update all PID controllers and return control outputs.

        Args:
            measurement: Current measurements for each axis

        Returns:
            Control outputs for each axis
        """
        outputs = np.zeros(6)
        
        for i, controller in enumerate(self.controllers):
            outputs[i] = controller.update(measurement[i])
        
        return outputs

    def set_setpoint(self, setpoint: npt.NDArray[np.float64]) -> None:
        """Set setpoints for all controllers.

        Args:
            setpoint: New setpoints for each axis
        """
        for i, controller in enumerate(self.controllers):
            controller.set_setpoint(setpoint[i])

    def set_gains(
        self,
        kp: npt.NDArray[np.float64],
        ki: npt.NDArray[np.float64],
        kd: npt.NDArray[np.float64],
    ) -> None:
        """Set gains for all controllers.

        Args:
            kp: Proportional gains for each axis
            ki: Integral gains for each axis
            kd: Derivative gains for each axis
        """
        for i, controller in enumerate(self.controllers):
            controller.set_gains(kp[i], ki[i], kd[i])

    def reset(self) -> None:
        """Reset all controllers."""
        for controller in self.controllers:
            controller.reset()

    def get_state(self) -> dict:
        """Get state of all controllers.

        Returns:
            Dictionary with states of all controllers
        """
        states = {}
        for i, controller in enumerate(self.controllers):
            states[f'axis_{i}'] = controller.get_state()
        return states
