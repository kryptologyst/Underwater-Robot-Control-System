#!/usr/bin/env python3
"""Simple test script to verify the modernized underwater robot control system."""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that all modules can be imported."""
    try:
        from underwater_robot_control import (
            UnderwaterRobot,
            PIDController,
            MultiAxisPIDController,
            MPCController,
            ControlMetrics,
            UnderwaterRobotSimulation
        )
        print("✅ All imports successful")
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

def test_simulation():
    """Test basic simulation."""
    try:
        from underwater_robot_control import UnderwaterRobotSimulation
        
        # Create and run short simulation
        simulation = UnderwaterRobotSimulation(
            controller_type="pid",
            simulation_time=1.0,
            dt=0.01,
            seed=42
        )
        
        simulation_time, metrics = simulation.run_simulation()
        
        print(f"✅ Simulation completed in {simulation_time:.2f}s")
        print(f"✅ Position RMSE: {metrics['position_rmse']:.4f}m")
        print(f"✅ Total Energy: {metrics['total_energy']:.2f}J")
        
        return True
    except Exception as e:
        print(f"❌ Simulation test error: {e}")
        return False

def main():
    """Run all tests."""
    print("Testing Modernized Underwater Robot Control System")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Basic Functionality", test_basic_functionality),
        ("Simulation Test", test_simulation),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        if test_func():
            passed += 1
        else:
            print(f"❌ {test_name} failed")
    
    print(f"\n{'='*50}")
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        return 0
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
