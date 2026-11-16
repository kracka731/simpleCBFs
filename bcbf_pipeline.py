from jaxopt import BoxOSQP
import jax.numpy as jnp
from jax import jit
import jax
import matplotlib.pyplot as plt
from cbf_utils import *
from sim import Simulation
from bcbf import BeliefCBF, EKF, GEKF, Q_MAT, R_MAT
from canonical_kinematics import Unicycle

# Sensor Params
mu_u = 0.1
sigma_u = jnp.sqrt(0.01) # Standard deviation
mu_v = 0.001
sigma_v = jnp.sqrt(0.0005) # Standard deviation

dt:float = 0.1 # step time, 10 Hz
X_REF = jnp.array([8.,8.,0.])

env_config: dict = {
    'ox'      : 8   , # obstacle location 
    'oy'      : 0   , # obstacle location
    'robot_r' : 0.01 , # robot radius 
    'obs_r'   : 1     # static obstacle radius
}

def obj(X, U, rob_model):
    """Objective function to minimize"""
    diff = U - rob_model.u_nom(X)
    return jnp.transpose(diff) @ diff

def solve_qp(b, rob_model, cbf):
    """
    Solve a quadratic program as follows: 
        min_{U} (U - u_nom)^T @ (U - u_nom)
        s.t. -h_ddot(b) - zeta_1 * h_dot(b) - zeta_2 * h(b) <= 0
             u_min <= U <= u_max
    """
    u_min = jnp.array([-2, -np.pi/2])
    u_max = jnp.array([ 2,  np.pi/2])
    n_x = rob_model.n_x

    def fun(U, params_obj):
        """Convert objective function written normally to solver-compatible format"""
        b = params_obj
        func = jit(extract_mean_covar, static_argnames=('n_x'))
        mean, covar = func(b, n_x)
        return obj(mean, U, rob_model)
    def matvec_A(params_A, U):
        """
        Convert constraints (CBF) to solver-compatible form. Represents the equality 
        constraint Ax = z.
        """
        b = params_A
        constraints = cbf.cbf_complete(b, U)
        return constraints, U

    l_bounds = 0, u_min 
    u_bounds = jnp.inf, u_max

    hyper_params = dict(params_obj=b, params_eq=b, params_ineq=(l_bounds, u_bounds))
    init_U = jnp.zeros(rob_model.n_u)
    solver = BoxOSQP(fun=fun, matvec_A=matvec_A)
    init_params = solver.init_params(init_U, **hyper_params)
    sol, state = solver.run(init_params=init_params, **hyper_params).params.primal

    sol = jnp.clip(sol, u_min, u_max)

    return jnp.array(sol)

def alpha(X):
    """Define half-space for a circular object"""
    x_dist = X[0] - env_config['ox']
    y_dist = X[1] - env_config['oy']
    dist = jnp.array([x_dist, y_dist, 0])
    return dist / jnp.linalg.norm(dist)

def alpha_wall():
    """Define halfspace for a wall"""
    return jnp.array([-1., 1., 0])


def main():
    solve_qp_cpu = jit(solve_qp, static_argnames=['rob_model', 'cbf'], backend='cpu')
    i = 0
    time_limit = 120
    v_min = np.inf
    i_min = 0
    rob_model = Unicycle(robot_r=env_config['robot_r'])
    rob_model.set_goal(X_REF)
    x_c = rob_model.x0 # current actual state
    n_x = rob_model.n_x 

    ekf = EKF(rob_model, x_c, dt=dt)
    gekf = GEKF(rob_model, x_c, mean_u=mu_u, covar_u=sigma_u, mean_v=mu_v, covar_v=sigma_v, dt=dt)

    beta = env_config['obs_r']
    # cbf = BeliefCBF(alpha(ekf.mean), beta, n_x, rob_model, ekf.Q)
    cbf = BeliefCBF(alpha_wall(), -1.5, n_x, rob_model, ekf.Q)

    log = dict(x=[x_c], mean=[ekf.mean], covar=[np.diagonal(ekf.covar)], u=[np.array([0.,0.])], loc_error=[np.zeros(n_x+1)])
    log['mean_g'] = [gekf.mean] 
    log['covar_g'] = [gekf.covar]
    goal_error = np.linalg.norm(X_REF[:-1] - ekf.mean[:-1])
    while goal_error > 0.1:   
        # print("-"*20) 
        i += 1 # increment of time step
        
        # cbf.set_alpha(alpha(ekf.mean))
        b = BeliefCBF.get_belief_vec(ekf.mean, ekf.covar)

        u_opt = solve_qp_cpu(b, rob_model, cbf)
        # u_opt = rob_model.u_nom(ekf.mean) # use when testing controller w/o CBF
        # print(f"u_opt: {u_opt}")

        if 5 < i < 90:
            if v_min < u_opt[0]:
                i_min = i
            v_min = min(v_min, u_opt[0])

        
        # begin moving based on optimal control input, add some simulated noise
        state_change = rob_model.Xdot(x_c, u_opt)
        motion_noise = np.random.normal(np.zeros(n_x), np.diagonal(Q_MAT), size=n_x)
        x_c = x_c + state_change*dt + motion_noise
        print(f"u_opt {u_opt}, attempted change: {state_change*dt}")
        
        # State estimator update
        ekf.predict_belief(u_opt)
        ekf.update_belief(x_c)

        gekf.predict_belief(u_opt)
        gekf.update_belief(x_c)

        # Calculate localization error and error to goal coordinate
        localization_er = x_c - ekf.mean
        goal_error = np.linalg.norm(X_REF[:-1] - ekf.mean[:-1])

        ## Log
        log['x'].append(x_c)
        log['mean'].append(ekf.mean)
        log['covar'].append(np.diagonal(ekf.covar))
        log['u'].append(u_opt)
        log['loc_error'].append(np.concatenate([localization_er, np.atleast_1d(np.linalg.norm(localization_er))]))
        log['mean_g'].append(gekf.mean) 
        log['covar_g'].append(gekf.covar)

        if i>time_limit:
            print(f"timed out... final error wrt goal: {goal_error}")
            break

    log['x']         = np.array(log['x'][:-1])
    log['u']         = np.array(log['u'][:-1]) 
    log['mean']      = np.array(log['mean'][:-1])
    log['covar']     = np.array(log['covar'][:-1])
    log['mean_g']    = np.array(log['mean_g'][:-1])
    log['covar-g']   = np.array(log['covar_g'][:-1])
    log['loc_error'] = np.array(log['loc_error'][:-1]) 

    print(f"Finished with {np.linalg.norm(X_REF[:-1] - x_c[:-1])} act error (est. {goal_error}) and a minimum vel of {v_min} at timestep {i_min}")

    plot_goal_error(log['x'], n_x, X_REF) 
    plot_localization_error(log["loc_error"], n_x)

    print(f"Now creating simulation")
    x0 = rob_model.x0
    sim = Simulation(sim_length=time_limit+50, state_est=True)
    sim.plot_simulation([log], rob_model, env_config)


if __name__ == '__main__':
    main() 