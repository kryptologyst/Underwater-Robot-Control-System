#!/usr/bin/env python3
"""Modernized underwater robot control demonstration.

This script demonstrates the modernized underwater robot control system
with improved PID controllers, hydrodynamics, and evaluation metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
from src.underwater_robot_control import UnderwaterRobotSimulation


def main():
    """Run the modernized underwater robot control demonstration."""
    print("Underwater Robot Control - Modernized Version")
    print("=" * 50)
    
    # Create simulation with PID controller
    simulation = UnderwaterRobotSimulation(
        controller_type="pid",
        simulation_time=10.0,
        dt=0.01,
        seed=42
    )
    
    # Run simulation
    print("Running simulation...")
    simulation_time, metrics = simulation.run_simulation()
    
    # Print results
    simulation.print_metrics(metrics)
    
    # Plot results
    simulation.plot_results(save_path="assets/underwater_robot_control_results.png")
    
    print(f"\nSimulation completed in {simulation_time:.2f} seconds")
    print("Results saved to assets/underwater_robot_control_results.png")


if __name__ == "__main__":
    main()
