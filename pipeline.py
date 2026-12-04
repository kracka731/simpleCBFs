from jaxopt import BoxOSQP
import jax.numpy as jnp
from jax import jit
import jax
from cbf_utils import *
from sim import Simulation
from bcbf import BeliefCBF, HOCBF, EKF, GEKF, Q_MAT, R_MAT
from canonical_kinematics import Unicycle, Bicycle
import traceback
import matplotlib.pyplot as plt

START_NOISE = np.array([0.2, 0.2, 0.2])**2
# TEST SETTINGS
CBF_TYPE     = "BCBF" # options: 'BCBF', 'HOCBF'
STATE_EST    = "EKF"  # options: 'EKF', 'GEKF', False
BARRIER_TYPE = Barrier.circle # options: Barrier.wall, Barrier.circle, False
DT:float     = 0.1    # step time, 10 Hz
TIME_LIMIT   = 150    # max simulation time
X0           = np.array([0.,0.,np.pi/4])
X0_act       = np.random.normal(X0, START_NOISE, size=3) #np.array([0.,0., np.pi/4])
X_REF        = jnp.array([3.,3.,0.])
# jax.config.update("jax_debug_nans", True) 

env_config: dict = {
    'ox'      : 1.5   , # obstacle location 
    'oy'      : 1.5   , # obstacle location
    'robot_r' : 0.01  , # robot radius 
    'obs_r'   : 0.75   , # static obstacle radius
    'wall_loc': 1.5   , # intercept b of wall of form y>=mx - b OR x<=b if slope noted as inf
    'wall_slp': np.inf, # wall slope m OR np.inf for vertical wall x<=b
    'x_ref'   : X_REF, 
}

# Sensor Params
mu_u = 0.1
sigma_u = jnp.sqrt(0.01) # Standard deviation
mu_v = 0.001
sigma_v = jnp.sqrt(0.0005) # Standard deviation

def obj(X, U, rob_model):
    """Objective function to minimize"""
    diff = U - rob_model.u_nom(X)
    match CBF_TYPE:
        case "BCBF": 
            return jnp.transpose(diff) @ diff
        case "HOCBF":
            return 0.5 * jnp.linalg.norm(diff)**2

def solve_qp(b, rob_model, cbf, obs_x):
    """
    Solve a quadratic program for a BCBF as follows: 
        min_{U} objective_func(X, U)
        s.t. if BCBF: -h_ddot(b) - zeta_1 * h_dot(b) - zeta_2 * h(b) <= 0
             if HOCBF: -h_1_dot(X,U) - alpha_2 * h_1(X,U) <= 0  where  h_1 = h_0_dot + alpha_1 * h_0
             u_min <= U <= u_max
    """
    u_min = jnp.array([-2, -np.pi/2])
    u_max = jnp.array([ 2,  np.pi/2])
    n_x = rob_model.n_x

    def fun(U, params_obj):
        """Convert objective function written normally to solver-compatible format"""
        state = params_obj
        if STATE_EST is not False: 
            func = jit(extract_mean_covar, static_argnames=('n_x'))
            mean, covar = func(state, n_x)
            return obj(mean, U, rob_model)
        else: 
            return obj(state, U, rob_model)
    def matvec_A(params_A, U):
        """
        Convert constraints (CBF) to solver-compatible form. Represents the equality 
        constraint Ax = z.
        """
        b, obs_x = params_A
        if BARRIER_TYPE == Barrier.circle:
            cbf.set_alpha(alpha_c(b[:rob_model.n_x]))
        constraints = cbf.cbf_complete(b, U, obs_x)       
        return constraints, U

    l_bounds = 0, u_min 
    u_bounds = jnp.inf, u_max

    hyper_params = dict(params_obj=b, params_eq=(b, obs_x), params_ineq=(l_bounds, u_bounds))
    init_U = jnp.zeros(rob_model.n_u)
    solver = BoxOSQP(fun=fun, matvec_A=matvec_A)
    init_params = solver.init_params(init_U, **hyper_params)
    sol, state = solver.run(init_params=init_params, **hyper_params).params.primal

    sol = jnp.clip(sol, u_min, u_max)

    return jnp.array(sol)

def alpha_c(X):
    """Define half-space for a circular object"""
    x_dist = X[0] - env_config['ox']
    y_dist = X[1] - env_config['oy']
    dist = jnp.array([x_dist, y_dist, 0]) # manhattan dist
    return dist / jnp.linalg.norm(dist)

def alpha_wall():
    """Define halfspace for a wall"""
    slope = env_config['wall_slp']
    if slope == np.inf: 
        return jnp.array([-1., 0, 0])
    else:
        return jnp.array([-slope, 1, 0])


def main_loop(plotting=True, simulating=True):
    # TODO: test moving the following line w/in the while loop
    solve_qp_cpu = jit(solve_qp, static_argnames=['rob_model', 'cbf'], backend='cpu')
    t = 0
    d_min = np.inf # minimum distance to obstacle
    num_collisions = 0
    rob_model = Unicycle(x0=X0, robot_r=env_config['robot_r'])
    # rob_model = Bicycle(x0=X0, robot_r=env_config['robot_r'], l=0.1)
    rob_model.set_goal(X_REF)
    x_c = X0_act # current actual state
    n_x = rob_model.n_x 

    if STATE_EST is not False: 
        ekf = EKF(rob_model, X0, dt=DT)

    if BARRIER_TYPE == Barrier.circle:
        beta = env_config['obs_r']
        alpha = alpha_c(x_c)
    elif BARRIER_TYPE == Barrier.wall:
        beta = -env_config['wall_loc']
        alpha = alpha_wall()
    else:
        beta = 0
        alpha = jnp.zeros(n_x)

    if CBF_TYPE == "BCBF":
        cbf = BeliefCBF(alpha, beta, n_x, rob_model, ekf.Q)
    elif CBF_TYPE == "HOCBF":
        cbf = HOCBF(alpha, beta, n_x, rob_model)

    # Initialize log
    log = { Lp.x_act:[x_c], 
            Lp.x_m:[ekf.mean], 
            Lp.mean :[ekf.mean], 
            Lp.covar:[np.diagonal(ekf.covar)], 
            Lp.u_opt:[np.array([0.,0.])], 
            Lp.u_nom:[np.array([0.,0.])], 
            Lp.loc_error:[np.zeros(n_x+1)],
        }

    # Begin simulation loop
    goal_error = np.linalg.norm(X_REF[:-1] - ekf.mean[:-1])
    while goal_error > 0.1:   
        # print("-"*20) 
        t += 1 # increment of time step
        
        u_nom = np.round(rob_model.u_nom(ekf.mean), decimals=4)
        b = BeliefCBF.get_belief_vec(ekf.mean, ekf.covar)
        if BARRIER_TYPE == Barrier.circle:
            obs_x = jnp.array([env_config['ox'], env_config['oy'], 0.])
            u_opt = solve_qp_cpu(b, rob_model, cbf, obs_x)
            obs_dist = np.linalg.norm((x_c[:-1] - obs_x[:-1])) - env_config['obs_r']
        elif BARRIER_TYPE == Barrier.wall:
            obs_x = jnp.zeros(n_x)
            u_opt = solve_qp_cpu(b, rob_model, cbf, obs_x)
            obs_dist = np.linalg.norm((x_c[:-1] - obs_x[:-1])) - env_config['obs_r']
        elif not BARRIER_TYPE: # use u_nom as u_opt when testing controller w/o CBF
            obs_x = None
            u_opt = u_nom
            obs_dist = np.inf
        u_opt = jnp.round(u_opt, decimals=4)

        d_min = min(d_min, obs_dist)
        if obs_dist <= 0:
            num_collisions += 1
            break

        
        # begin moving based on optimal control input, add some simulated noise
        state_change = rob_model.Xdot(x_c, u_opt)
        state_change = np.round(state_change, decimals=4)
        motion_noise = np.random.normal(np.zeros(n_x), np.diagonal(Q_MAT), size=n_x)
        x_c = x_c + state_change*DT + motion_noise
        x_c = np.round(x_c, decimals=4)
        # sensor measurement: 
        x_m = x_c + np.random.normal(np.zeros(n_x), np.diagonal(R_MAT), size=n_x)
        # print(f"u_opt {u_opt}, attempted change: {state_change*DT}. u_nom was {u_nom}, diff in u's: {u_opt - u_nom}")
        
        # State estimator update
        if STATE_EST is not False and not np.isnan(u_opt).any():
            ekf.predict_belief(u_opt)
            ekf.update_belief(x_m)

            # Calculate localization error and error to goal coordinate
            localization_er = x_c - ekf.mean
            goal_error = np.linalg.norm(X_REF[:-1] - ekf.mean[:-1])
        elif STATE_EST is not False:
            print(f"current belief: {ekf.mean}, {ekf.covar}")
            goal_error = np.linalg.norm(X_REF[:-1] - x_c[:-1])

        ## Log
        log[Lp.x_act].append(x_c)
        log[Lp.x_m].append(x_m)
        log[Lp.mean].append(ekf.mean)
        log[Lp.covar].append(np.diagonal(ekf.covar))
        log[Lp.u_opt].append(u_opt)
        log[Lp.u_nom].append(u_nom)
        log[Lp.loc_error].append(np.concatenate([localization_er, np.atleast_1d(np.linalg.norm(localization_er))]))

        if t > TIME_LIMIT:
            print(f"timed out... ")
            break

    log[Lp.x_act]     = np.array(log[Lp.x_act][:-1])
    log[Lp.x_m]       = np.array(log[Lp.x_m][:-1])
    log[Lp.u_nom]     = np.array(log[Lp.u_nom][:-1]) 
    log[Lp.u_opt]     = np.array(log[Lp.u_opt][:-1]) 
    log[Lp.mean]      = np.array(log[Lp.mean][:-1])
    log[Lp.covar]     = np.array(log[Lp.covar][:-1])

    print(f"Finished with {np.linalg.norm(X_REF[:-1] - x_c[:-1])} act error (est. {goal_error}) and a minimum dist to obs of {d_min}")

    if plotting:
        _, g1 = plot_nom_opt_u(log[Lp.u_nom], log[Lp.u_opt], rob_model.n_u)
        _, g2 = plot_loc(log[Lp.mean], n_x, X_REF, obs_x)
        # _, g3 = plot_goal_error(log['x'], n_x, X_REF) 
        # _, g4 = plot_covar_over_time(log['covar'], n_x)
        # if STATE_EST is not False:
        #     _, g5 = plot_localization_error(log["loc_error"], n_x)
        plt.show()

    if simulating: 
        print(f"Now creating simulation")
        sim = Simulation(sim_length=t, barrier_type=BARRIER_TYPE, state_est=bool(STATE_EST))
        sim.plot_simulation([log], rob_model, env_config)

    return log, d_min, num_collisions

def main():
    main_loop()

if __name__ == '__main__':
    main() 