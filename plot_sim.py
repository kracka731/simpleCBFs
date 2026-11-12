import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from functools import partial
import pickle

class Simulation:
    """Simulation for visualization via Matplotlib"""

    def __init__(self, state_est:bool=False):     
        self.state_est = state_est # set true if there is some state estimation   
        self.robots = list()
        # self.obstacles = list()
        self.traces = list() # Paths the robot agents ended up actually taking
        self.traces_est = list()

        # Set up plot
        self.fig, self.ax = plt.subplots(figsize=(12,10)) 
        self.ax.set_xlim(-2, 15)
        self.ax.set_ylim(-2, 12)
        self.ax.set_aspect('equal')

    def plot_obstacle(self, loc: tuple, radius:float):
        """Plot circular static obstacle at some location with some radius"""
        obs = patches.Circle(loc, radius, edgecolor='k', facecolor='k', label='Static Obstacle')
        self.ax.add_patch(obs)

    def plot_robot(self, loc:tuple, radius:float, color:str):
        "Plot circular robot at some loc with some radius and color"
        robot = patches.Circle(loc, radius, edgecolor=color, facecolor=color, label='Robot') 
        self.ax.add_patch(robot)
        # Create trace object for path visualization
        trace, = self.ax.plot([], [], f'{color}--', lw=1)
        trace_est, = self.ax.plot([], [], 'g--', lw=1)
        return robot, trace, trace_est

    def init_animation(self):
        """Initialize the robot positions and robot path traces"""
        for trace in self.traces: 
            trace.set_data([], [])
        for trace in self.traces_est: 
            trace.set_data([], [])
        for robot in self.robots:
            robot.set_center((0, 0))
        return self.traces + self.robots + self.traces_est

    def render_robot_traj(self, data:dict, frame, robot, trace, trace_est):
        """Render a single robot's position and path for a given frame"""
        robot_path = data['x'] 
        est_path = data['mean']
        if frame <= len(robot_path) - 1:
            robot.set_center((robot_path[frame, 0], robot_path[frame, 1]))
            trace.set_data(robot_path[:frame,0], robot_path[:frame,1])
            trace_est.set_data(est_path[:frame,0], est_path[:frame,1])
        else:
            robot.set_center((robot_path[-1,0], robot_path[-1,1]))
            trace.set_data(robot_path[:,0], robot_path[:,1])
            trace_est.set_data(est_path[:,0], est_path[:,1])


    def update(self, frame, X_hist:list):
        """Update all robots' positions for each frame"""
        for i in range(len(self.robots)):
            self.render_robot_traj(X_hist[i], frame, self.robots[i], self.traces[i], self.traces_est[i])
        return self.robots 

    def plot_simulation(self, X_hist:list[dict], rob_model, config:dict):
        """Create a Matplotlib simulation of the robots and obstacles based on state history, 
            robot model info, and environment config.
            TODO: Create simulation plot for multiple robots on the same figure"""
        # extract environment info 
        ox = config['ox']      
        oy = config['oy']     
        robot_r = config['robot_r']
        obs_r = config['obs_r'] 
        robot_loc = rob_model.x0

        self.plot_obstacle((ox, oy), obs_r)

        # Plot robot(s) and the paths they took
        colors = ['r', 'g', 'b', 'y']
        for i in range(len(X_hist)):
            robot, trace, trace_est = self.plot_robot(rob_model.x0, robot_r, colors[i])
            self.robots.append(robot)
            self.traces.append(trace)
            self.traces_est.append(trace_est)

        # Create the animation
        ani = animation.FuncAnimation(self.fig, partial(self.update, X_hist=X_hist), frames=150, init_func=self.init_animation, blit=True, repeat=True)
        self.ax.legend(loc='upper left')
        # Save the animation to a GIF file
        if self.state_est: 
            fname = f'./figs/bcbf_static_{rob_model.kinematics_type}_kinematics.gif'
        else:
            fname = f'./figs/cbf_static_{rob_model.kinematics_type}_kinematics.gif'
        ani.save(fname, writer='pillow', fps=10)

        # Display the animation
        plt.show()