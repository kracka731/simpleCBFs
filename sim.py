import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from functools import partial

from cbf_utils import Lp, Barrier

class Simulation:
    """Simulation for visualization via Matplotlib"""

    def __init__(self, sim_length:int, barrier_type, state_est:bool=False):     
        self.sim_length = sim_length + 50
        self.barrier_type = barrier_type
        self.state_est = state_est # set true if there is some state estimation   
        self.robots = list()
        # self.obstacles = list()
        self.traces = list() # Paths the robot agents ended up actually taking
        self.traces_est = list()
        self.covars = list()

        # Set up plot
        self.fig, self.ax = plt.subplots(figsize=(18,18)) #12,10 
        self.ax.set_xlim(-1, 4)
        self.ax.set_ylim(-1, 4)
        self.ax.set(xlabel='X (m)', ylabel=f'Y (m)', axisbelow=True)
        self.ax.set_aspect('equal')
        self.ax.grid(visible=True)

    def plot_goal(self, loc, radius=0.1):
        goal = patches.Circle(loc, radius, edgecolor='y', fill=False, label='Goal')
        self.ax.add_patch(goal)

    def plot_radius(self, loc, radius=0.1):
        rad = patches.Circle(loc, radius, edgecolor='k', fill=False, label=f'{radius} m from obstacle center')
        self.ax.add_patch(rad)

    def plot_obstacle(self, loc: tuple, radius:float):
        """Plot circular static obstacle at some location with some radius"""
        obs = patches.Circle(loc, radius, edgecolor='k', facecolor='k', label='Static Obstacle')
        self.ax.add_patch(obs)

    def plot_wall(self, intercept:float, slope:float):
        if slope == np.inf: # wall in form of x = intercept
            y = np.arange(0., 9., 0.01)
            x = - intercept * np.ones_like(y)
        else: 
            x = np.arange(0., 9., 0.01)
            y = slope * x + intercept
        self.ax.plot(x, y)

    def plot_robot(self, loc:tuple, radius:float, color:str):
        "Plot circular robot at some loc with some radius and color"
        robot = patches.Circle(loc, radius, edgecolor=color, facecolor=color, label='Robot') 
        self.ax.add_patch(robot)
        # Create trace object for path visualization
        trace, = self.ax.plot([], [], f'{color}--', lw=1)
        trace_est, = self.ax.plot([], [], 'g--', lw=1)
        return robot, trace, trace_est

    def plot_covar(self, mean:np.ndarray, covar_vec:np.ndarray):
        loc = (mean[0], mean[1])
        covar_vec = np.sqrt(covar_vec)
        distrib = patches.Ellipse(loc, covar_vec[0], covar_vec[1], edgecolor='g', facecolor='g', label='State Estimation')
        self.ax.add_patch(distrib)
        return distrib

    def init_animation(self):
        """Initialize the robot positions and robot path traces"""
        for trace in self.traces: 
            trace.set_data([], [])
        for trace in self.traces_est: 
            trace.set_data([], [])
        for robot in self.robots:
            robot.set_center((0, 0))
        for covar in self.covars:
            covar.set_center((0, 0))
        return self.traces + self.robots + self.traces_est + self.covars

    def render_robot_traj(self, data:dict, frame, robot, trace):
        """Render a single robot's position and path for a given frame"""
        robot_path = data[Lp.x_act] 
        
        if frame <= len(robot_path) - 1:
            robot.set_center((robot_path[frame, 0], robot_path[frame, 1]))
            trace.set_data(robot_path[:frame,0], robot_path[:frame,1])
        else:
            robot.set_center((robot_path[-1,0], robot_path[-1,1]))
            trace.set_data(robot_path[:,0], robot_path[:,1])
            

    def render_state_estimation(self, data:dict, frame, trace_est, distrib):
        """Render a single robot's estimated state and estimated path for a given frame"""
        est_path = data[Lp.mean]
        covar_hist = data[Lp.covar]

        if frame <= len(est_path) - 1:
            mean_xy = (est_path[frame,0], est_path[frame,1])
            x_covar = covar_hist[frame, 0]
            y_covar = covar_hist[frame, 1]

            trace_est.set_data(est_path[:frame,0], est_path[:frame,1])
        else:
            mean_xy = (est_path[-1,0], est_path[-1,1])
            x_covar = covar_hist[-1, 0]
            y_covar = covar_hist[-1, 1]

            trace_est.set_data(est_path[:,0], est_path[:,1])

        distrib.set(center=mean_xy, height=2*y_covar, width=2*x_covar)

    def update(self, frame, X_hist:list):
        """Update all robots' positions for each frame"""
        for i in range(len(self.robots)):
            self.render_robot_traj(X_hist[i], frame, self.robots[i], self.traces[i])
            self.render_state_estimation(X_hist[i], frame, self.traces_est[i], self.covars[i])
        return self.traces + self.robots + self.traces_est + self.covars

    def set_up_static_elements(self, config:dict):
        # extract environment info 
        ox = config['ox']      
        oy = config['oy']     
        robot_r = config['robot_r']
        obs_r = config['obs_r'] 
        x_ref = config['x_ref']

        self.plot_goal((x_ref[0], x_ref[1]))
        match self.barrier_type:
            case Barrier.circle:
                # self.plot_radius((ox, oy), radius=(obs_r+0.1))
                self.plot_obstacle((ox, oy), obs_r)
            case Barrier.wall:
                self.plot_wall(intercept=-config['wall_loc'], slope=config['wall_slp'])

    def plot_simulation(self, X_hist:list[dict], rob_model, config:dict):
        """Create a Matplotlib simulation of the robots and obstacles based on state history, 
            robot model info, and environment config.
            TODO: Create simulation plot for multiple robots on the same figure"""
        self.set_up_static_elements(config)

        # Plot robot(s) and the paths they took
        colors = ['r', 'g', 'b', 'y']
        for i in range(len(X_hist)):
            covar = self.plot_covar(np.zeros(rob_model.n_x), np.zeros(rob_model.n_x))
            robot, trace, trace_est = self.plot_robot(rob_model.x0, config['robot_r'], colors[i])
            self.robots.append(robot)
            self.traces.append(trace)
            self.traces_est.append(trace_est)
            self.covars.append(covar)

        # Create the animation
        ani = animation.FuncAnimation(self.fig, partial(self.update, X_hist=X_hist), frames=self.sim_length, init_func=self.init_animation, blit=True, repeat=True)
        self.ax.legend(loc='upper left')
        # Save the animation to a GIF file
        if self.state_est: 
            fname = f'./figs/bcbf_static_{rob_model.kinematics_type}_kinematics.gif'
        else:
            fname = f'./figs/cbf_static_{rob_model.kinematics_type}_kinematics.gif'
        ani.save(fname, writer='pillow', fps=10)

        # Display the animation
        plt.show()

class SimulationAccumulated(Simulation):
    def __init__(self, barrier_type, state_est, env_config, num_plots:int=3):
        super().__init__(sim_length=0, barrier_type=barrier_type, state_est=state_est)
        self.ax = None
        self.figs, self.axs = plt.subplots(1, num_plots, sharex=True, sharey=True) #12,10 

        for i in range(num_plots):
            self.ax = self.axs[i]
            self.configure_subplot()
            self.set_up_static_elements(env_config)
        self.ax = None
        # self.axs[0].set(xlim=(-1, 4), ylim=(-1, 4))
        # self.axs[0].set(xlabel='X (m)', ylabel=f'Y (m)', axisbelow=True)
        # self.axs[0].set_aspect('equal')
        # self.ax.grid(visible=True)

    def configure_subplot(self):
        self.ax.set(xlim=(-1, 4), ylim=(-1, 4))
        self.ax.set(xlabel='X (m)', ylabel=f'Y (m)', axisbelow=True)
        self.ax.set_aspect('equal')
        self.ax.grid(visible=True)

    def plot_many_trajectories(self, X_hist, cbf_type:str, x_type:str, plot_num:int, color:str, noise_lvl:str):
        """Create a static plot showing the many trajectories taken by robots over multiple trials"""
        self.ax = self.axs[plot_num]
        # Plot the paths the robot took
        data = np.array([], dtype=np.float64).reshape((0,3))
        for iteration, x_data in X_hist.items():
            data = np.vstack([data, x_data])
        self.ax.scatter(data[:,0], data[:,1], c=color, lw=0.1, label=x_type, marker='.') #, label=x_type
        self.ax.legend()

        self.ax.set_title(f"{cbf_type} with {noise_lvl} Noise")
        

