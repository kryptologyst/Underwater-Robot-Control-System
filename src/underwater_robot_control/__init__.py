"""Underwater Robot Control Package.

A modern underwater robot control system with PID, MPC, and adaptive controllers.
"""

__version__ = "1.0.0"
__author__ = "AI Projects"
__email__ = "ai@example.com"

from .robot import UnderwaterRobot
from .controllers.pid import PIDController, MultiAxisPIDController
from .evaluation.metrics import ControlMetrics

# Optional MPC import
try:
    from .controllers.mpc import MPCController
    _MPC_AVAILABLE = True
except ImportError:
    _MPC_AVAILABLE = False
    MPCController = None

# Optional simulation import
try:
    from .simulation import UnderwaterRobotSimulation
    _SIMULATION_AVAILABLE = True
except ImportError:
    _SIMULATION_AVAILABLE = False
    UnderwaterRobotSimulation = None

__all__ = [
    "UnderwaterRobot",
    "PIDController",
    "MultiAxisPIDController", 
    "ControlMetrics",
]

if _MPC_AVAILABLE:
    __all__.append("MPCController")

if _SIMULATION_AVAILABLE:
    __all__.append("UnderwaterRobotSimulation")
