import pickle
import numpy as np
import jax.numpy as jnp
from pipeline import main_loop
from cbf_utils import Lp

# just for tracking data 
from pipeline import CBF_TYPE, STATE_EST, BARRIER_TYPE
from bcbf import R_MAT, NOISE_LEVEL # import observation noise matrix 

# Establish names of save files
experiment_info = f"{STATE_EST}_{BARRIER_TYPE.name}Barrier"
x_act_fp        = f"./data/x_act"
mean_fp         = f"./data/mean"
meas_fp         = f"./data/meas"
d_collisions_fp = f"./data/d_min_collsions"
all_data_fps = (x_act_fp, mean_fp, meas_fp, d_collisions_fp)
x_act_fp        += f"_{CBF_TYPE}_{experiment_info}_{NOISE_LEVEL}Noise"
mean_fp         += f"_{CBF_TYPE}_{experiment_info}_{NOISE_LEVEL}Noise"
meas_fp         += f"_{CBF_TYPE}_{experiment_info}_{NOISE_LEVEL}Noise"
d_collisions_fp += f"_{CBF_TYPE}_{experiment_info}_{NOISE_LEVEL}Noise"

def main():
    ITERATIONS = 20
    r_mat_str = jnp.diagonal(R_MAT)

    # Initialize logs
    all_data_x_act = dict()
    all_data_mean = dict()
    all_data_meas = dict()
    all_data_d_min = []
    all_data_num_collisions = []

    for i in range(ITERATIONS):
        print(f"Beginning iteration {i}")
        log, d_min, num_collisions = main_loop(plotting=False, simulating=False)

        # Save data between iterations
        all_data_x_act[i] = log[Lp.x_act]
        all_data_mean[i]  = log[Lp.mean] 
        all_data_meas[i]  = log[Lp.x_m] 
        all_data_d_min.append(d_min)
        all_data_num_collisions.append(num_collisions)

    # Save data to files
    with open(f'{x_act_fp}.pkl', 'wb') as file:
        pickle.dump(all_data_x_act, file, protocol=pickle.HIGHEST_PROTOCOL)
    with open(f'{mean_fp}.pkl', 'wb') as file:
        pickle.dump(all_data_mean, file, protocol=pickle.HIGHEST_PROTOCOL)
    with open(f'{meas_fp}.pkl', 'wb') as file:
        pickle.dump(all_data_meas, file, protocol=pickle.HIGHEST_PROTOCOL)
    np.savez(d_collisions_fp, noise=r_mat_str, d_min=np.array(all_data_d_min), num_collisions=np.array(all_data_num_collisions))

if __name__ == '__main__':
    main() 