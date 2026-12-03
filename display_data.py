import numpy as np
import pickle
import matplotlib.pyplot as plt

from collect_data import all_data_fps
from sim import SimulationAccumulated
from pipeline import CBF_TYPE, BARRIER_TYPE, STATE_EST, env_config

def plot_d_min(all_data_d_min):
    """Plot the minimum distance to obstacle that occurred in each test"""
    fig, ax = plt.subplots()
    fig.suptitle(f"Minimum Distances to the Obstacle")
    ax.set(xlabel='Experiment', ylabel=f'Minimum Distance (m)', axisbelow=True)
    ax.boxplot(all_data_d_min)
    ax.set_xticklabels([CBF_TYPE])
    return fig, ax


def main():
    # Extract data from saved files
    x_act_fp, mean_fp, d_collisions_fp = all_data_fps
    with open(f"{x_act_fp}.pkl", 'rb') as file:
        all_data_x_act = pickle.load(file)
    with open(f"{mean_fp}.pkl", 'rb') as file:
        all_data_mean = pickle.load(file)
    all_data_d_collisions = np.load(f"{d_collisions_fp}.npz")

    sim = SimulationAccumulated(barrier_type=BARRIER_TYPE, state_est=bool(STATE_EST), num_plots=2)
    sim.plot_many_trajectories(all_data_x_act, env_config, cbf_type=CBF_TYPE, x_type="Actual Location", plot_num=0)
    sim.plot_many_trajectories(all_data_mean,  env_config, cbf_type=CBF_TYPE, x_type="Mean Estimate",   plot_num=1)

    all_data_d_min = all_data_d_collisions["d_min"]
    ax_d_min, ax_pd_min = plot_d_min(all_data_d_min)
    plt.show()

if __name__ == '__main__':
    main() 