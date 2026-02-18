"""Model Predictive Control (MPC) for underwater robot control.

This module implements MPC controllers using CasADi for optimization.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import casadi as ca
import numpy as np
import numpy.typing as npt

from ..utils.constants import MPC_HORIZON, MPC_DT, MAX_THRUSTER_FORCE, MAX_THRUSTER_TORQUE

logger = logging.getLogger(__name__)


class MPCController:
    """Model Predictive Controller for underwater robot.

    Implements MPC using CasADi for nonlinear optimization with constraints.
    """

    def __init__(
        self,
        horizon: int = MPC_HORIZON,
        dt: float = MPC_DT,
        max_force: float = MAX_THRUSTER_FORCE,
        max_torque: float = MAX_THRUSTER_TORQUE,
        Q: Optional[npt.NDArray[np.float64]] = None,
        R: Optional[npt.NDArray[np.float64]] = None,
        Qf: Optional[npt.NDArray[np.float64]] = None,
    ) -> None:
        """Initialize MPC controller.

        Args:
            horizon: Prediction horizon
            dt: Time step
            max_force: Maximum thruster force
            max_torque: Maximum thruster torque
            Q: State weighting matrix
            R: Control weighting matrix
            Qf: Terminal state weighting matrix
        """
        self.horizon = horizon
        self.dt = dt
        self.max_force = max_force
        self.max_torque = max_torque

        # Default weighting matrices
        if Q is None:
            self.Q = np.diag([10.0, 10.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
        else:
            self.Q = Q.copy()

        if R is None:
            self.R = np.diag([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        else:
            self.R = R.copy()

        if Qf is None:
            self.Qf = self.Q * 10.0
        else:
            self.Qf = Qf.copy()

        # Build optimization problem
        self._build_optimization_problem()

    def _build_optimization_problem(self) -> None:
        """Build the MPC optimization problem using CasADi."""
        # State variables: [x, y, z, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]
        n_states = 13
        n_controls = 6

        # Decision variables
        X = ca.SX.sym('X', n_states, self.horizon + 1)
        U = ca.SX.sym('U', n_controls, self.horizon)

        # Parameters
        x0 = ca.SX.sym('x0', n_states)  # Initial state
        x_ref = ca.SX.sym('x_ref', n_states, self.horizon + 1)  # Reference trajectory

        # Cost function
        cost = 0

        # Running cost
        for k in range(self.horizon):
            # State error
            state_error = X[:, k] - x_ref[:, k]
            cost += ca.quad_form(state_error, self.Q)

            # Control cost
            control_cost = ca.quad_form(U[:, k], self.R)
            cost += control_cost

        # Terminal cost
        terminal_error = X[:, -1] - x_ref[:, -1]
        cost += ca.quad_form(terminal_error, self.Qf)

        # Constraints
        constraints = []
        constraint_lb = []
        constraint_ub = []

        # Initial state constraint
        constraints.append(X[:, 0] - x0)
        constraint_lb.extend([0] * n_states)
        constraint_ub.extend([0] * n_states)

        # Dynamics constraints
        for k in range(self.horizon):
            # Simplified dynamics (in practice, use full nonlinear dynamics)
            x_k = X[:, k]
            u_k = U[:, k]

            # Position dynamics
            x_next = x_k[0] + x_k[7] * self.dt  # x = x + vx * dt
            y_next = x_k[1] + x_k[8] * self.dt  # y = y + vy * dt
            z_next = x_k[2] + x_k[9] * self.dt  # z = z + vz * dt

            # Quaternion dynamics (simplified)
            qw_next = x_k[3]  # Simplified quaternion dynamics
            qx_next = x_k[4]
            qy_next = x_k[5]
            qz_next = x_k[6]

            # Velocity dynamics (simplified)
            vx_next = x_k[7] + u_k[0] * self.dt / 50.0  # Simplified force to acceleration
            vy_next = x_k[8] + u_k[1] * self.dt / 50.0
            vz_next = x_k[9] + u_k[2] * self.dt / 50.0

            # Angular velocity dynamics
            wx_next = x_k[10] + u_k[3] * self.dt / 5.0  # Simplified torque to angular acceleration
            wy_next = x_k[11] + u_k[4] * self.dt / 5.0
            wz_next = x_k[12] + u_k[5] * self.dt / 5.0

            x_next_vec = ca.vertcat(x_next, y_next, z_next, qw_next, qx_next, qy_next, qz_next,
                                   vx_next, vy_next, vz_next, wx_next, wy_next, wz_next)

            constraints.append(X[:, k + 1] - x_next_vec)
            constraint_lb.extend([0] * n_states)
            constraint_ub.extend([0] * n_states)

        # Control constraints
        for k in range(self.horizon):
            # Force constraints
            constraints.append(U[0:3, k])  # Linear forces
            constraint_lb.extend([-self.max_force] * 3)
            constraint_ub.extend([self.max_force] * 3)

            # Torque constraints
            constraints.append(U[3:6, k])  # Angular torques
            constraint_lb.extend([-self.max_torque] * 3)
            constraint_ub.extend([self.max_torque] * 3)

        # State constraints (optional)
        for k in range(self.horizon + 1):
            # Depth constraint (z > 0, underwater)
            constraints.append(X[2, k])
            constraint_lb.append(-100.0)  # Max depth
            constraint_ub.append(0.0)     # Surface

        # Decision variables
        decision_vars = ca.vertcat(X.reshape((-1, 1)), U.reshape((-1, 1)))

        # Parameters
        params = ca.vertcat(x0, x_ref.reshape((-1, 1)))

        # Create NLP
        nlp = {
            'x': decision_vars,
            'p': params,
            'f': cost,
            'g': ca.vertcat(*constraints),
        }

        # Solver options
        opts = {
            'ipopt': {
                'max_iter': 100,
                'print_level': 0,
                'acceptable_tol': 1e-6,
                'acceptable_obj_change_tol': 1e-6,
            },
            'print_time': 0,
        }

        # Create solver
        self.solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

        # Store problem dimensions
        self.n_states = n_states
        self.n_controls = n_controls

    def solve(
        self,
        current_state: npt.NDArray[np.float64],
        reference_trajectory: npt.NDArray[np.float64],
    ) -> Tuple[npt.NDArray[np.float64], bool]:
        """Solve MPC optimization problem.

        Args:
            current_state: Current robot state
            reference_trajectory: Reference trajectory over horizon

        Returns:
            Tuple of (optimal_control_sequence, success_flag)
        """
        # Prepare parameters
        x0 = current_state
        x_ref = reference_trajectory

        # Solve
        sol = self.solver(
            x0=np.zeros(self.n_states * (self.horizon + 1) + self.n_controls * self.horizon),
            p=np.concatenate([x0, x_ref.flatten()]),
            lbg=[0] * (self.n_states * (self.horizon + 1) + self.n_controls * self.horizon),
            ubg=[0] * (self.n_states * (self.horizon + 1) + self.n_controls * self.horizon),
        )

        # Extract solution
        if self.solver.stats()['success']:
            # Reshape solution
            X_opt = np.array(sol['x'][:self.n_states * (self.horizon + 1)]).reshape(
                (self.n_states, self.horizon + 1)
            )
            U_opt = np.array(sol['x'][self.n_states * (self.horizon + 1):]).reshape(
                (self.n_controls, self.horizon)
            )

            # Return first control action
            return U_opt[:, 0], True
        else:
            logger.warning("MPC optimization failed")
            return np.zeros(self.n_controls), False

    def update_weights(
        self,
        Q: Optional[npt.NDArray[np.float64]] = None,
        R: Optional[npt.NDArray[np.float64]] = None,
        Qf: Optional[npt.NDArray[np.float64]] = None,
    ) -> None:
        """Update MPC weighting matrices.

        Args:
            Q: New state weighting matrix
            R: New control weighting matrix
            Qf: New terminal state weighting matrix
        """
        if Q is not None:
            self.Q = Q.copy()
        if R is not None:
            self.R = R.copy()
        if Qf is not None:
            self.Qf = Qf.copy()

        # Rebuild optimization problem with new weights
        self._build_optimization_problem()
