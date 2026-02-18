"""Constants and physical parameters for underwater robot control."""

import numpy as np

# Physical constants
GRAVITY = 9.81  # m/s²
WATER_DENSITY = 1025.0  # kg/m³ (seawater)
AIR_DENSITY = 1.225  # kg/m³
ATMOSPHERIC_PRESSURE = 101325.0  # Pa

# Coordinate frame conventions (REP-103)
# X: Forward (surge)
# Y: Starboard (sway) 
# Z: Down (heave)
# Roll: Rotation about X-axis
# Pitch: Rotation about Y-axis
# Yaw: Rotation about Z-axis

# Default robot parameters
DEFAULT_MASS = 50.0  # kg
DEFAULT_VOLUME = 0.05  # m³
DEFAULT_LENGTH = 1.0  # m
DEFAULT_WIDTH = 0.3  # m
DEFAULT_HEIGHT = 0.2  # m

# Control limits
MAX_THRUSTER_FORCE = 100.0  # N
MAX_THRUSTER_TORQUE = 50.0  # N⋅m
MAX_VELOCITY = 2.0  # m/s
MAX_ANGULAR_VELOCITY = 1.0  # rad/s

# Safety limits
MAX_DEPTH = 100.0  # m
MIN_DEPTH = 0.1  # m
MAX_ROLL_ANGLE = np.pi / 4  # rad (45 degrees)
MAX_PITCH_ANGLE = np.pi / 4  # rad (45 degrees)

# Simulation parameters
DEFAULT_DT = 0.01  # s (100 Hz)
SIMULATION_FREQUENCY = 100  # Hz
CONTROL_FREQUENCY = 50  # Hz

# Sensor parameters
IMU_FREQUENCY = 100  # Hz
PRESSURE_FREQUENCY = 10  # Hz
DVL_FREQUENCY = 5  # Hz
CAMERA_FREQUENCY = 30  # Hz

# Control parameters
PID_MAX_OUTPUT = 1.0
PID_MIN_OUTPUT = -1.0
MPC_HORIZON = 10
MPC_DT = 0.1

# Evaluation metrics
POSITION_TOLERANCE = 0.1  # m
ORIENTATION_TOLERANCE = 0.1  # rad
VELOCITY_TOLERANCE = 0.05  # m/s
ANGULAR_VELOCITY_TOLERANCE = 0.05  # rad/s
