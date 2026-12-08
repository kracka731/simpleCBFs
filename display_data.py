import numpy as np
import pickle
import matplotlib.pyplot as plt

from collect_data import all_data_fps, experiment_info
from sim import SimulationAccumulated
from pipeline import CBF_TYPE, BARRIER_TYPE, STATE_EST, env_config

def plot_d_min(all_data_d_min, noise_list, cbf_list):
    """Plot the minimum distance to obstacle that occurred in each test"""
    fig, ax = plt.subplots()
    fig.suptitle(f"Minimum Distances to the Obstacle")
    ax.set(xlabel='Experiment', ylabel=f'Minimum Distance (m)', axisbelow=True)
    tick_labels = []
    for cbf_type in cbf_list:
        for noise_lvl in noise_list:
            tick_labels.append(f"{cbf_type}, {noise_lvl} Noise")
    ax.boxplot(all_data_d_min)
    ax.set_xticklabels(tick_labels)
    return fig, ax


def main():
    # Extract data from saved files
    x_act_fp, mean_fp, meas_fp, d_collisions_fp = all_data_fps
    all_data_x_act = []
    all_data_mean = []
    all_data_d = []
    all_collisions = np.array([0])
    sim = SimulationAccumulated(barrier_type=BARRIER_TYPE, state_est=bool(STATE_EST), env_config=env_config, num_plots=4)
    i = 0
    cbf_list = ["ECBF", "BCBF"]
    noise_list = ["Low", "High"]
    for cbf_type in cbf_list:
        for des_noise in noise_list:
            with open(f"{x_act_fp}_{cbf_type}_{experiment_info}_{des_noise}Noise.pkl", 'rb') as file:
                all_data_x_act = pickle.load(file)
            with open(f"{mean_fp}_{cbf_type}_{experiment_info}_{des_noise}Noise.pkl", 'rb') as file:
                all_data_mean = pickle.load(file)
            with open(f"{meas_fp}_{cbf_type}_{experiment_info}_{des_noise}Noise.pkl", 'rb') as file:
                all_data_meas = pickle.load(file)
            all_data_d_collisions = np.load(f"{d_collisions_fp}_{cbf_type}_{experiment_info}_{des_noise}Noise.npz")

            sim.plot_many_trajectories(all_data_meas, cbf_type=cbf_type, x_type="Measurements",   plot_num=i, noise_lvl=des_noise, color='pink')
            sim.plot_many_trajectories(all_data_x_act, cbf_type=cbf_type, x_type="Actual Location",     plot_num=i, noise_lvl=des_noise, color='b')
            sim.plot_many_trajectories(all_data_mean,  cbf_type=cbf_type, x_type="Mean Estimate",       plot_num=i, noise_lvl=des_noise, color='r')
            i += 1

            all_data_d.append(all_data_d_collisions["d_min"])
            all_collisions = np.concatenate([all_collisions, all_data_d_collisions["num_collisions"]])
            # print(all_data_d_min)
    print(f"num collisions: {np.sum(all_collisions)}")
    ax_d_min, ax_pd_min = plot_d_min(all_data_d, noise_list=noise_list, cbf_list=cbf_list)
    plt.show()

if __name__ == '__main__':
    main() 