"""Main simulation script for underwater robot control.

This script demonstrates the modernized underwater robot control system with
PID, MPC, and adaptive controllers.
"""

from __future__ import annotations

import argparse
import logging
import time
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

from .robot import UnderwaterRobot
from .controllers.pid import MultiAxisPIDController
from .controllers.mpc import MPCController
from .evaluation.metrics import ControlMetrics
from .utils.constants import DEFAULT_DT, SIMULATION_FREQUENCY

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UnderwaterRobotSimulation:
    """Main simulation class for underwater robot control."""

    def __init__(
        self,
        controller_type: str = "pid",
        simulation_time: float = 10.0,
        dt: float = DEFAULT_DT,
        seed: int = 42,
    ) -> None:
        """Initialize simulation.

        Args:
            controller_type: Type of controller ("pid", "mpc", "adaptive")
            simulation_time: Total simulation time in seconds
            dt: Time step in seconds
            seed: Random seed for reproducibility
        """
        self.controller_type = controller_type
        self.simulation_time = simulation_time
        self.dt = dt
        self.seed = seed

        # Set random seed
        np.random.seed(seed)

        # Initialize robot
        self.robot = UnderwaterRobot(seed=seed)

        # Initialize controller
        self.controller = self._create_controller()

        # Initialize metrics
        self.metrics = ControlMetrics()

        # Simulation data
        self.time_history: List[float] = []
        self.state_history: List[npt.NDArray[np.float64]] = []
        self.reference_history: List[npt.NDArray[np.float64]] = []
        self.control_history: List[npt.NDArray[np.float64]] = []

    def _create_controller(self):
        """Create controller based on type."""
        if self.controller_type == "pid":
            return MultiAxisPIDController(
                kp=np.array([2.0, 2.0, 2.0, 1.0, 1.0, 1.0]),
                ki=np.array([0.5, 0.5, 0.5, 0.1, 0.1, 0.1]),
                kd=np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5]),
                dt=self.dt,
            )
        elif self.controller_type == "mpc":
            return MPCController(dt=self.dt)
        else:
            raise ValueError(f"Unknown controller type: {self.controller_type}")

    def generate_reference_trajectory(self) -> List[npt.NDArray[np.float64]]:
        """Generate reference trajectory for the robot.

        Returns:
            List of reference states over time
        """
        n_steps = int(self.simulation_time / self.dt)
        reference_trajectory = []

        for i in range(n_steps):
            t = i * self.dt

            # Circular trajectory
            radius = 5.0
            omega = 0.5  # rad/s
            x_ref = radius * np.cos(omega * t)
            y_ref = radius * np.sin(omega * t)
            z_ref = -2.0  # Constant depth

            # Orientation (point towards velocity direction)
            vx_ref = -radius * omega * np.sin(omega * t)
            vy_ref = radius * omega * np.cos(omega * t)
            vz_ref = 0.0
            yaw_ref = np.arctan2(vy_ref, vx_ref)

            # Create reference state
            position_ref = np.array([x_ref, y_ref, z_ref])
            orientation_ref = Rotation.from_euler('xyz', [0, 0, yaw_ref]).as_quat()
            velocity_ref = np.array([vx_ref, vy_ref, vz_ref])
            angular_velocity_ref = np.array([0, 0, omega])

            reference_state = np.concatenate([
                position_ref,
                orientation_ref,
                velocity_ref,
                angular_velocity_ref,
            ])

            reference_trajectory.append(reference_state)

        return reference_trajectory

    def run_simulation(self) -> Tuple[float, dict]:
        """Run the complete simulation.

        Returns:
            Tuple of (simulation_time, metrics)
        """
        logger.info(f"Starting simulation with {self.controller_type} controller")
        logger.info(f"Simulation time: {self.simulation_time}s, dt: {self.dt}s")

        # Generate reference trajectory
        reference_trajectory = self.generate_reference_trajectory()

        # Simulation loop
        start_time = time.time()
        n_steps = len(reference_trajectory)

        for step in range(n_steps):
            current_time = step * self.dt

            # Get current state
            current_state = self.robot.get_state()

            # Get reference state
            reference_state = reference_trajectory[step]

            # Compute control action
            if self.controller_type == "pid":
                # PID controller uses position and velocity errors
                position_error = reference_state[0:3] - current_state[0:3]
                velocity_error = reference_state[7:10] - current_state[7:10]
                control_input = np.concatenate([position_error, velocity_error])
                control_action = self.controller.update(control_input)

            elif self.controller_type == "mpc":
                # MPC controller uses full state
                control_action, success = self.controller.solve(
                    current_state, reference_state.reshape(-1, 1)
                )
                if not success:
                    logger.warning("MPC optimization failed, using zero control")

            # Apply control action
            self.robot.step(self.dt, thruster_forces=control_action)

            # Store data
            self.time_history.append(current_time)
            self.state_history.append(current_state.copy())
            self.reference_history.append(reference_state.copy())
            self.control_history.append(control_action.copy())

            # Log progress
            if step % int(n_steps / 10) == 0:
                logger.info(f"Progress: {step/n_steps*100:.1f}%")

        simulation_time = time.time() - start_time
        logger.info(f"Simulation completed in {simulation_time:.2f}s")

        # Compute metrics
        metrics = self.metrics.compute_metrics(
            np.array(self.reference_history),
            np.array(self.state_history),
            np.array(self.control_history),
            np.array(self.time_history),
        )

        return simulation_time, metrics

    def plot_results(self, save_path: Optional[str] = None) -> None:
        """Plot simulation results.

        Args:
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle(f"Underwater Robot Control - {self.controller_type.upper()} Controller")

        time_array = np.array(self.time_history)
        state_array = np.array(self.state_history)
        reference_array = np.array(self.reference_history)
        control_array = np.array(self.control_history)

        # Position tracking
        axes[0, 0].plot(time_array, state_array[:, 0], 'b-', label='Actual X')
        axes[0, 0].plot(time_array, reference_array[:, 0], 'r--', label='Reference X')
        axes[0, 0].plot(time_array, state_array[:, 1], 'g-', label='Actual Y')
        axes[0, 0].plot(time_array, reference_array[:, 1], 'm--', label='Reference Y')
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Position (m)')
        axes[0, 0].set_title('Position Tracking')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Depth tracking
        axes[0, 1].plot(time_array, state_array[:, 2], 'b-', label='Actual Z')
        axes[0, 1].plot(time_array, reference_array[:, 2], 'r--', label='Reference Z')
        axes[0, 1].set_xlabel('Time (s)')
        axes[0, 1].set_ylabel('Depth (m)')
        axes[0, 1].set_title('Depth Tracking')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # Velocity tracking
        axes[1, 0].plot(time_array, state_array[:, 7], 'b-', label='Actual Vx')
        axes[1, 0].plot(time_array, reference_array[:, 7], 'r--', label='Reference Vx')
        axes[1, 0].plot(time_array, state_array[:, 8], 'g-', label='Actual Vy')
        axes[1, 0].plot(time_array, reference_array[:, 8], 'm--', label='Reference Vy')
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 0].set_ylabel('Velocity (m/s)')
        axes[1, 0].set_title('Velocity Tracking')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        # Control effort
        control_magnitude = np.linalg.norm(control_array, axis=1)
        axes[1, 1].plot(time_array, control_magnitude, 'b-')
        axes[1, 1].set_xlabel('Time (s)')
        axes[1, 1].set_ylabel('Control Magnitude')
        axes[1, 1].set_title('Control Effort')
        axes[1, 1].grid(True)

        # 3D trajectory
        ax_3d = fig.add_subplot(3, 2, 5, projection='3d')
        ax_3d.plot(state_array[:, 0], state_array[:, 1], state_array[:, 2], 'b-', label='Actual')
        ax_3d.plot(reference_array[:, 0], reference_array[:, 1], reference_array[:, 2], 'r--', label='Reference')
        ax_3d.set_xlabel('X (m)')
        ax_3d.set_ylabel('Y (m)')
        ax_3d.set_zlabel('Z (m)')
        ax_3d.set_title('3D Trajectory')
        ax_3d.legend()

        # Error metrics
        position_error = np.linalg.norm(state_array[:, 0:3] - reference_array[:, 0:3], axis=1)
        axes[2, 1].plot(time_array, position_error, 'b-')
        axes[2, 1].set_xlabel('Time (s)')
        axes[2, 1].set_ylabel('Position Error (m)')
        axes[2, 1].set_title('Position Tracking Error')
        axes[2, 1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")

        plt.show()

    def print_metrics(self, metrics: dict) -> None:
        """Print performance metrics.

        Args:
            metrics: Dictionary of computed metrics
        """
        print("\n" + "="*50)
        print(f"PERFORMANCE METRICS - {self.controller_type.upper()} CONTROLLER")
        print("="*50)

        print(f"\nPosition Tracking:")
        print(f"  RMSE: {metrics['position_rmse']:.4f} m")
        print(f"  MAE:  {metrics['position_mae']:.4f} m")
        print(f"  Max Error: {metrics['position_max_error']:.4f} m")
        print(f"  Settling Time: {metrics['position_settling_time']:.2f} s")
        print(f"  Success Rate: {metrics['position_success_rate']:.2%}")

        print(f"\nOrientation Tracking:")
        print(f"  RMSE: {metrics['orientation_rmse']:.4f} rad")
        print(f"  MAE:  {metrics['orientation_mae']:.4f} rad")
        print(f"  Max Error: {metrics['orientation_max_error']:.4f} rad")
        print(f"  Settling Time: {metrics['orientation_settling_time']:.2f} s")
        print(f"  Success Rate: {metrics['orientation_success_rate']:.2%}")

        print(f"\nControl Performance:")
        print(f"  Total Effort: {metrics['total_control_effort']:.2f}")
        print(f"  Average Effort: {metrics['average_control_effort']:.4f}")
        print(f"  Max Effort: {metrics['max_control_effort']:.4f}")
        print(f"  Control Jerk: {metrics['control_jerk']:.4f}")

        print(f"\nEnergy Consumption:")
        print(f"  Total Energy: {metrics['total_energy']:.2f} J")
        print(f"  Average Power: {metrics['average_power']:.2f} W")

        print(f"\nOverall Success Rate: {metrics['overall_success_rate']:.2%}")
        print("="*50)


def main():
    """Main function to run the simulation."""
    parser = argparse.ArgumentParser(description="Underwater Robot Control Simulation")
    parser.add_argument("--controller", choices=["pid", "mpc"], default="pid",
                       help="Controller type")
    parser.add_argument("--time", type=float, default=10.0,
                       help="Simulation time in seconds")
    parser.add_argument("--dt", type=float, default=DEFAULT_DT,
                       help="Time step in seconds")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--save-plot", type=str, default=None,
                       help="Path to save plot")
    parser.add_argument("--no-plot", action="store_true",
                       help="Don't show plot")

    args = parser.parse_args()

    # Create and run simulation
    simulation = UnderwaterRobotSimulation(
        controller_type=args.controller,
        simulation_time=args.time,
        dt=args.dt,
        seed=args.seed,
    )

    simulation_time, metrics = simulation.run_simulation()

    # Print results
    simulation.print_metrics(metrics)

    # Plot results
    if not args.no_plot:
        simulation.plot_results(save_path=args.save_plot)

    print(f"\nSimulation completed successfully!")
    print(f"Total simulation time: {simulation_time:.2f}s")


if __name__ == "__main__":
    main()
