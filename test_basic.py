#!/usr/bin/env python3
"""Simple test script to verify the modernized underwater robot control system (without CasADi)."""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_basic_imports():
    """Test basic imports without CasADi."""
    try:
        from underwater_robot_control import (
            UnderwaterRobot,
            PIDController,
            MultiAxisPIDController,
            ControlMetrics
        )
        print("✅ Basic imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_basic_functionality():
    """Test basic functionality."""
    try:
        from underwater_robot_control import UnderwaterRobot, MultiAxisPIDController
        
        # Create robot
        robot = UnderwaterRobot(seed=42)
        print("✅ Robot creation successful")
        
        # Create controller
        controller = MultiAxisPIDController()
        print("✅ Controller creation successful")
        
        # Test basic simulation step
        robot.step(0.01)
        print("✅ Robot step successful")
        
        return True
    except Exception as e:
        print(f"❌ Functionality test error: {e}")
        return False

def test_metrics():
    """Test metrics functionality."""
    try:
        from underwater_robot_control import ControlMetrics
        import numpy as np
        
        # Create metrics
        metrics = ControlMetrics()
        print("✅ Metrics creation successful")
        
        # Test metrics computation
        n_points = 50
        reference = np.random.randn(n_points, 13)
        actual = reference + 0.1 * np.random.randn(n_points, 13)
        control = np.random.randn(n_points, 6)
        timestamps = np.linspace(0, 5, n_points)
        
        result = metrics.compute_metrics(reference, actual, control, timestamps)
        print("✅ Metrics computation successful")
        
        return True
    except Exception as e:
        print(f"❌ Metrics test error: {e}")
        return False

def test_simple_simulation():
    """Test simple simulation without MPC."""
    try:
        from underwater_robot_control import UnderwaterRobot, MultiAxisPIDController
        import numpy as np
        
        # Create robot and controller
        robot = UnderwaterRobot(seed=42)
        controller = MultiAxisPIDController()
        
        # Simple simulation loop
        target_position = np.array([5.0, 5.0, -2.0])
        controller.set_setpoint(target_position)
        
        for i in range(100):
            current_state = robot.get_state()
            position_error = target_position - current_state[0:3]
            velocity_error = np.zeros(3) - current_state[7:10]
            error = np.concatenate([position_error, velocity_error])
            
            control_action = controller.update(error)
            robot.step(0.01, thruster_forces=control_action)
        
        print("✅ Simple simulation successful")
        return True
    except Exception as e:
        print(f"❌ Simulation test error: {e}")
        return False

def main():
    """Run all tests."""
    print("Testing Modernized Underwater Robot Control System (Basic)")
    print("=" * 60)
    
    tests = [
        ("Basic Import Test", test_basic_imports),
        ("Basic Functionality", test_basic_functionality),
        ("Metrics Test", test_metrics),
        ("Simple Simulation", test_simple_simulation),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        if test_func():
            passed += 1
        else:
            print(f"❌ {test_name} failed")
    
    print(f"\n{'='*60}")
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All basic tests passed! The core system is working.")
        print("Note: For full functionality including MPC, install CasADi:")
        print("pip install casadi")
        return 0
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
