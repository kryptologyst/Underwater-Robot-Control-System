"""Test suite for underwater robot control system."""

import pytest
import numpy as np
import numpy.typing as npt

from src.underwater_robot_control import (
    UnderwaterRobot,
    PIDController,
    MultiAxisPIDController,
    MPCController,
    ControlMetrics,
    HydrodynamicModel,
    SensorModel,
)


class TestUnderwaterRobot:
    """Test cases for UnderwaterRobot class."""

    def test_robot_initialization(self):
        """Test robot initialization with default parameters."""
        robot = UnderwaterRobot()
        
        assert robot.mass == 50.0
        assert robot.volume == 0.05
        assert np.allclose(robot.position, [0.0, 0.0, 0.0])
        assert np.allclose(robot.velocity, [0.0, 0.0, 0.0])

    def test_robot_custom_initialization(self):
        """Test robot initialization with custom parameters."""
        robot = UnderwaterRobot(
            initial_position=np.array([1.0, 2.0, 3.0]),
            mass=75.0,
            volume=0.08,
            seed=123
        )
        
        assert robot.mass == 75.0
        assert robot.volume == 0.08
        assert np.allclose(robot.position, [1.0, 2.0, 3.0])

    def test_robot_state_management(self):
        """Test robot state getter and setter."""
        robot = UnderwaterRobot()
        
        # Test get_state
        state = robot.get_state()
        assert len(state) == 13
        assert np.allclose(state[0:3], robot.position)
        assert np.allclose(state[3:7], robot.orientation)
        assert np.allclose(state[7:10], robot.velocity)
        assert np.allclose(state[10:13], robot.angular_velocity)
        
        # Test set_state
        new_state = np.random.randn(13)
        robot.set_state(new_state)
        assert np.allclose(robot.get_state(), new_state)

    def test_robot_step(self):
        """Test robot dynamics integration."""
        robot = UnderwaterRobot()
        initial_position = robot.position.copy()
        
        # Apply small force for short time
        force = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        robot.step(dt=0.01, thruster_forces=force)
        
        # Position should change
        assert not np.allclose(robot.position, initial_position)

    def test_robot_reset(self):
        """Test robot reset functionality."""
        robot = UnderwaterRobot()
        
        # Modify state
        robot.position = np.array([1.0, 2.0, 3.0])
        robot.velocity = np.array([0.1, 0.2, 0.3])
        
        # Reset to default
        robot.reset()
        
        assert np.allclose(robot.position, [0.0, 0.0, 0.0])
        assert np.allclose(robot.velocity, [0.0, 0.0, 0.0])


class TestPIDController:
    """Test cases for PIDController class."""

    def test_pid_initialization(self):
        """Test PID controller initialization."""
        controller = PIDController(kp=1.0, ki=0.1, kd=0.5)
        
        assert controller.kp == 1.0
        assert controller.ki == 0.1
        assert controller.kd == 0.5

    def test_pid_update(self):
        """Test PID controller update."""
        controller = PIDController(kp=1.0, ki=0.0, kd=0.0)
        controller.set_setpoint(5.0)
        
        # Test proportional control
        output = controller.update(3.0)  # Error = 2.0
        assert abs(output - 2.0) < 1e-6

    def test_pid_integral_windup(self):
        """Test PID controller integral windup protection."""
        controller = PIDController(
            kp=1.0, 
            ki=1.0, 
            kd=0.0,
            integral_limit=1.0
        )
        controller.set_setpoint(0.0)
        
        # Apply large error for multiple steps
        for _ in range(10):
            controller.update(10.0)
        
        # Integral should be limited
        assert abs(controller._integral) <= 1.0

    def test_pid_output_saturation(self):
        """Test PID controller output saturation."""
        controller = PIDController(
            kp=100.0,  # Large gain
            ki=0.0,
            kd=0.0,
            output_max=1.0,
            output_min=-1.0
        )
        controller.set_setpoint(0.0)
        
        output = controller.update(1.0)  # Large error
        assert output <= 1.0
        assert output >= -1.0

    def test_pid_reset(self):
        """Test PID controller reset."""
        controller = PIDController(kp=1.0, ki=1.0, kd=1.0)
        
        # Run controller
        controller.update(1.0)
        controller.update(2.0)
        
        # Reset
        controller.reset()
        
        assert controller._integral == 0.0
        assert controller._previous_error == 0.0
        assert controller._previous_derivative == 0.0


class TestMultiAxisPIDController:
    """Test cases for MultiAxisPIDController class."""

    def test_multi_axis_initialization(self):
        """Test multi-axis PID controller initialization."""
        controller = MultiAxisPIDController()
        
        assert len(controller.controllers) == 6
        assert all(isinstance(c, PIDController) for c in controller.controllers)

    def test_multi_axis_update(self):
        """Test multi-axis PID controller update."""
        controller = MultiAxisPIDController()
        measurement = np.array([1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
        
        output = controller.update(measurement)
        
        assert len(output) == 6
        assert isinstance(output, np.ndarray)

    def test_multi_axis_setpoint(self):
        """Test multi-axis PID controller setpoint setting."""
        controller = MultiAxisPIDController()
        setpoint = np.array([5.0, 5.0, 5.0, 0.0, 0.0, 0.0])
        
        controller.set_setpoint(setpoint)
        
        for i, ctrl in enumerate(controller.controllers):
            assert ctrl.setpoint == setpoint[i]


class TestControlMetrics:
    """Test cases for ControlMetrics class."""

    def test_metrics_initialization(self):
        """Test metrics initialization."""
        metrics = ControlMetrics()
        
        assert metrics.position_tolerance == 0.1
        assert metrics.orientation_tolerance == 0.1
        assert len(metrics.metrics_history) == 0

    def test_metrics_computation(self):
        """Test metrics computation."""
        metrics = ControlMetrics()
        
        # Create dummy data
        n_points = 100
        reference = np.random.randn(n_points, 13)
        actual = reference + 0.1 * np.random.randn(n_points, 13)
        control = np.random.randn(n_points, 6)
        timestamps = np.linspace(0, 10, n_points)
        
        # Compute metrics
        result = metrics.compute_metrics(reference, actual, control, timestamps)
        
        # Check that metrics were computed
        assert 'position_rmse' in result
        assert 'orientation_rmse' in result
        assert 'total_control_effort' in result
        assert 'total_energy' in result

    def test_metrics_leaderboard(self):
        """Test metrics leaderboard generation."""
        metrics = ControlMetrics()
        
        # Add some dummy metrics
        metrics.metrics_history = [
            {'position_rmse': 0.1, 'total_energy': 50.0},
            {'position_rmse': 0.2, 'total_energy': 60.0},
        ]
        
        leaderboard = metrics.get_leaderboard()
        
        assert len(leaderboard) == 2
        assert 'position_rmse' in leaderboard.columns
        assert 'total_energy' in leaderboard.columns


class TestHydrodynamicModel:
    """Test cases for HydrodynamicModel class."""

    def test_hydrodynamic_initialization(self):
        """Test hydrodynamic model initialization."""
        model = HydrodynamicModel()
        
        assert model.mass == 50.0
        assert model.volume == 0.05
        assert model.added_mass.shape == (6, 6)
        assert model.drag_linear.shape == (6, 6)
        assert model.drag_quadratic.shape == (6, 6)

    def test_hydrodynamic_forces(self):
        """Test hydrodynamic force computation."""
        model = HydrodynamicModel()
        
        velocity = np.array([1.0, 0.0, 0.0])
        angular_velocity = np.array([0.0, 0.0, 0.0])
        rotation_matrix = np.eye(3)
        
        forces, moments = model.compute_forces(velocity, angular_velocity, rotation_matrix)
        
        assert len(forces) == 3
        assert len(moments) == 3
        assert isinstance(forces, np.ndarray)
        assert isinstance(moments, np.ndarray)


class TestSensorModel:
    """Test cases for SensorModel class."""

    def test_sensor_initialization(self):
        """Test sensor model initialization."""
        sensor = SensorModel()
        
        assert sensor.imu_noise_std == 0.01
        assert sensor.pressure_noise_std == 0.1
        assert len(sensor.imu_bias) == 6

    def test_sensor_measurements(self):
        """Test sensor measurement generation."""
        sensor = SensorModel(seed=42)
        
        position = np.array([1.0, 2.0, 3.0])
        orientation = np.array([1.0, 0.0, 0.0, 0.0])
        velocity = np.array([0.1, 0.2, 0.3])
        angular_velocity = np.array([0.01, 0.02, 0.03])
        
        measurements = sensor.get_measurements(position, orientation, velocity, angular_velocity)
        
        assert 'accelerometer' in measurements
        assert 'gyroscope' in measurements
        assert 'magnetometer' in measurements
        assert 'pressure' in measurements
        assert 'dvl_velocity' in measurements


class TestIntegration:
    """Integration tests."""

    def test_robot_controller_integration(self):
        """Test integration between robot and controller."""
        robot = UnderwaterRobot(seed=42)
        controller = MultiAxisPIDController()
        
        # Set target position
        target_position = np.array([5.0, 5.0, -2.0])
        controller.set_setpoint(target_position)
        
        # Run simulation
        for _ in range(100):
            current_state = robot.get_state()
            position_error = target_position - current_state[0:3]
            velocity_error = np.zeros(3) - current_state[7:10]
            error = np.concatenate([position_error, velocity_error])
            
            control_action = controller.update(error)
            robot.step(0.01, thruster_forces=control_action)
        
        # Check that robot moved towards target
        final_position = robot.position
        assert np.linalg.norm(final_position - target_position) < np.linalg.norm(target_position)

    def test_simulation_integration(self):
        """Test complete simulation integration."""
        from src.underwater_robot_control import UnderwaterRobotSimulation
        
        simulation = UnderwaterRobotSimulation(
            controller_type="pid",
            simulation_time=1.0,
            dt=0.01,
            seed=42
        )
        
        # Run simulation
        simulation_time, metrics = simulation.run_simulation()
        
        # Check that simulation completed
        assert simulation_time > 0
        assert len(simulation.time_history) > 0
        assert len(simulation.state_history) > 0
        assert len(metrics) > 0


if __name__ == "__main__":
    pytest.main([__file__])
