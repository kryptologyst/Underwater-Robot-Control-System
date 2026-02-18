"""Interactive Streamlit demo for underwater robot control.

This application provides an interactive interface to explore different
control algorithms and visualize results in real-time.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd

from src.underwater_robot_control import UnderwaterRobotSimulation


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Underwater Robot Control Demo",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Underwater Robot Control System")
    st.markdown("Interactive demonstration of modern underwater robot control algorithms")
    
    # Sidebar controls
    st.sidebar.header("Simulation Parameters")
    
    controller_type = st.sidebar.selectbox(
        "Controller Type",
        ["pid", "mpc"],
        help="Choose the control algorithm"
    )
    
    simulation_time = st.sidebar.slider(
        "Simulation Time (s)",
        min_value=5.0,
        max_value=30.0,
        value=10.0,
        step=1.0
    )
    
    dt = st.sidebar.selectbox(
        "Time Step (s)",
        [0.01, 0.005, 0.02],
        index=0,
        help="Smaller time steps provide higher accuracy but slower simulation"
    )
    
    seed = st.sidebar.number_input(
        "Random Seed",
        min_value=0,
        max_value=1000,
        value=42,
        help="For reproducible results"
    )
    
    # PID Controller Parameters
    if controller_type == "pid":
        st.sidebar.header("PID Controller Parameters")
        
        col1, col2, col3 = st.sidebar.columns(3)
        
        with col1:
            kp_x = st.number_input("Kp X", min_value=0.1, max_value=10.0, value=2.0, step=0.1)
            kp_y = st.number_input("Kp Y", min_value=0.1, max_value=10.0, value=2.0, step=0.1)
            kp_z = st.number_input("Kp Z", min_value=0.1, max_value=10.0, value=2.0, step=0.1)
        
        with col2:
            ki_x = st.number_input("Ki X", min_value=0.0, max_value=5.0, value=0.5, step=0.1)
            ki_y = st.number_input("Ki Y", min_value=0.0, max_value=5.0, value=0.5, step=0.1)
            ki_z = st.number_input("Ki Z", min_value=0.0, max_value=5.0, value=0.5, step=0.1)
        
        with col3:
            kd_x = st.number_input("Kd X", min_value=0.0, max_value=5.0, value=1.0, step=0.1)
            kd_y = st.number_input("Kd Y", min_value=0.0, max_value=5.0, value=1.0, step=0.1)
            kd_z = st.number_input("Kd Z", min_value=0.0, max_value=5.0, value=1.0, step=0.1)
    
    # Run simulation button
    if st.sidebar.button("🚀 Run Simulation", type="primary"):
        with st.spinner("Running simulation..."):
            # Create simulation
            simulation = UnderwaterRobotSimulation(
                controller_type=controller_type,
                simulation_time=simulation_time,
                dt=dt,
                seed=seed
            )
            
            # Run simulation
            simulation_time_actual, metrics = simulation.run_simulation()
            
            # Store results in session state
            st.session_state.simulation_results = {
                'simulation': simulation,
                'metrics': metrics,
                'simulation_time': simulation_time_actual
            }
    
    # Display results if available
    if 'simulation_results' in st.session_state:
        results = st.session_state.simulation_results
        simulation = results['simulation']
        metrics = results['metrics']
        simulation_time_actual = results['simulation_time']
        
        # Metrics summary
        st.header("📊 Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Position RMSE",
                f"{metrics['position_rmse']:.4f} m",
                delta=f"{metrics['position_rmse']:.4f}"
            )
        
        with col2:
            st.metric(
                "Orientation RMSE", 
                f"{metrics['orientation_rmse']:.4f} rad",
                delta=f"{metrics['orientation_rmse']:.4f}"
            )
        
        with col3:
            st.metric(
                "Total Energy",
                f"{metrics['total_energy']:.2f} J",
                delta=f"{metrics['total_energy']:.2f}"
            )
        
        with col4:
            st.metric(
                "Success Rate",
                f"{metrics['overall_success_rate']:.1%}",
                delta=f"{metrics['overall_success_rate']:.1%}"
            )
        
        # Detailed metrics
        st.subheader("📈 Detailed Performance")
        
        metrics_df = pd.DataFrame([metrics])
        
        # Select metrics to display
        metric_columns = [
            'position_rmse', 'position_mae', 'position_max_error',
            'orientation_rmse', 'orientation_mae', 'orientation_max_error',
            'velocity_rmse', 'velocity_mae',
            'total_control_effort', 'average_control_effort', 'max_control_effort',
            'total_energy', 'average_power',
            'position_success_rate', 'orientation_success_rate', 'overall_success_rate'
        ]
        
        available_columns = [col for col in metric_columns if col in metrics_df.columns]
        st.dataframe(metrics_df[available_columns], use_container_width=True)
        
        # Visualization tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Trajectory", "🎯 Tracking", "⚡ Control", "🌊 3D View"])
        
        with tab1:
            st.subheader("Robot Trajectory")
            
            # Convert simulation data to arrays
            time_array = np.array(simulation.time_history)
            state_array = np.array(simulation.state_history)
            reference_array = np.array(simulation.reference_history)
            
            # Create trajectory plot
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Position X vs Time', 'Position Y vs Time', 
                              'Position Z vs Time', 'XY Trajectory'),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            # X position
            fig.add_trace(
                go.Scatter(x=time_array, y=state_array[:, 0], name='Actual X', line=dict(color='blue')),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=time_array, y=reference_array[:, 0], name='Reference X', line=dict(color='red', dash='dash')),
                row=1, col=1
            )
            
            # Y position
            fig.add_trace(
                go.Scatter(x=time_array, y=state_array[:, 1], name='Actual Y', line=dict(color='green')),
                row=1, col=2
            )
            fig.add_trace(
                go.Scatter(x=time_array, y=reference_array[:, 1], name='Reference Y', line=dict(color='red', dash='dash')),
                row=1, col=2
            )
            
            # Z position
            fig.add_trace(
                go.Scatter(x=time_array, y=state_array[:, 2], name='Actual Z', line=dict(color='purple')),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(x=time_array, y=reference_array[:, 2], name='Reference Z', line=dict(color='red', dash='dash')),
                row=2, col=1
            )
            
            # XY trajectory
            fig.add_trace(
                go.Scatter(x=state_array[:, 0], y=state_array[:, 1], name='Actual Trajectory', line=dict(color='blue')),
                row=2, col=2
            )
            fig.add_trace(
                go.Scatter(x=reference_array[:, 0], y=reference_array[:, 1], name='Reference Trajectory', line=dict(color='red', dash='dash')),
                row=2, col=2
            )
            
            fig.update_layout(height=600, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.subheader("Tracking Performance")
            
            # Compute tracking errors
            position_error = np.linalg.norm(state_array[:, 0:3] - reference_array[:, 0:3], axis=1)
            velocity_error = np.linalg.norm(state_array[:, 7:10] - reference_array[:, 7:10], axis=1)
            
            # Create error plots
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=('Position Tracking Error', 'Velocity Tracking Error')
            )
            
            fig.add_trace(
                go.Scatter(x=time_array, y=position_error, name='Position Error', line=dict(color='blue')),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=time_array, y=velocity_error, name='Velocity Error', line=dict(color='green')),
                row=1, col=2
            )
            
            fig.update_xaxes(title_text="Time (s)")
            fig.update_yaxes(title_text="Error (m)", row=1, col=1)
            fig.update_yaxes(title_text="Error (m/s)", row=1, col=2)
            fig.update_layout(height=400)
            
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.subheader("Control Effort")
            
            control_array = np.array(simulation.control_history)
            control_magnitude = np.linalg.norm(control_array, axis=1)
            
            # Control effort plot
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=time_array,
                y=control_magnitude,
                mode='lines',
                name='Control Magnitude',
                line=dict(color='red', width=2)
            ))
            
            fig.update_layout(
                title="Control Effort Over Time",
                xaxis_title="Time (s)",
                yaxis_title="Control Magnitude",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Control components
            st.subheader("Control Components")
            
            fig = make_subplots(
                rows=2, cols=3,
                subplot_titles=('Force X', 'Force Y', 'Force Z', 'Torque X', 'Torque Y', 'Torque Z')
            )
            
            for i in range(6):
                row = i // 3 + 1
                col = i % 3 + 1
                
                fig.add_trace(
                    go.Scatter(x=time_array, y=control_array[:, i], name=f'Control {i}'),
                    row=row, col=col
                )
            
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        with tab4:
            st.subheader("3D Trajectory Visualization")
            
            # Create 3D trajectory plot
            fig = go.Figure()
            
            # Actual trajectory
            fig.add_trace(go.Scatter3d(
                x=state_array[:, 0],
                y=state_array[:, 1], 
                z=state_array[:, 2],
                mode='lines+markers',
                name='Actual Trajectory',
                line=dict(color='blue', width=4),
                marker=dict(size=2)
            ))
            
            # Reference trajectory
            fig.add_trace(go.Scatter3d(
                x=reference_array[:, 0],
                y=reference_array[:, 1],
                z=reference_array[:, 2], 
                mode='lines+markers',
                name='Reference Trajectory',
                line=dict(color='red', width=4, dash='dash'),
                marker=dict(size=2)
            ))
            
            fig.update_layout(
                title="3D Underwater Robot Trajectory",
                scene=dict(
                    xaxis_title="X (m)",
                    yaxis_title="Y (m)", 
                    zaxis_title="Z (m)",
                    aspectmode='cube'
                ),
                height=600
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Simulation info
        st.subheader("ℹ️ Simulation Information")
        
        info_col1, info_col2 = st.columns(2)
        
        with info_col1:
            st.info(f"""
            **Controller:** {controller_type.upper()}
            **Simulation Time:** {simulation_time_actual:.2f} seconds
            **Time Step:** {dt} seconds
            **Total Steps:** {len(simulation.time_history)}
            """)
        
        with info_col2:
            st.info(f"""
            **Random Seed:** {seed}
            **Final Position:** [{simulation.state_history[-1][0]:.2f}, {simulation.state_history[-1][1]:.2f}, {simulation.state_history[-1][2]:.2f}]
            **Final Velocity:** [{simulation.state_history[-1][7]:.2f}, {simulation.state_history[-1][8]:.2f}, {simulation.state_history[-1][9]:.2f}]
            """)
    
    else:
        # Welcome message
        st.markdown("""
        ## Welcome to the Underwater Robot Control Demo! 🚀
        
        This interactive application allows you to:
        
        - **Explore different control algorithms** (PID, MPC)
        - **Tune controller parameters** in real-time
        - **Visualize robot trajectories** in 2D and 3D
        - **Analyze performance metrics** and control effort
        - **Compare tracking performance** across different scenarios
        
        ### Getting Started:
        
        1. **Select a controller type** from the sidebar
        2. **Adjust simulation parameters** (time, time step, seed)
        3. **Tune controller gains** (for PID controller)
        4. **Click "Run Simulation"** to start
        5. **Explore the results** in the visualization tabs
        
        ### Features:
        
        - **Real-time parameter tuning** with immediate feedback
        - **Comprehensive metrics** including RMSE, energy consumption, and success rates
        - **Interactive 3D visualization** of robot trajectories
        - **Control effort analysis** with component-wise breakdown
        - **Reproducible results** with seed control
        
        Ready to explore underwater robot control? Use the sidebar to get started! 🎮
        """)


if __name__ == "__main__":
    main()
