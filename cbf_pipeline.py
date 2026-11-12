import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import time
import pickle
from cbf_utils import *
from plot_sim import Simulation
# from unicycle import env_config, state_config, h_2, u_nom, g
from canonical_kinematics import CanonicalKinematics, Unicycle, Bicycle

# cbf = lambda X, U: h_2(X, U)
dt:float = 0.2 # step time
X_REF = np.array([10,10,0])
env_config: dict = {
    'ox'      : 5   , # obstacle location 
    'oy'      : 5   , # obstacle location
    'robot_r' : 0.1 , # robot radius 
    'obs_r'   : 1     # static obstacle radius
}

def obj(X, U, rob_model):
    """Objective function to minimize"""
    return 0.5 * ca.sumsqr(U-rob_model.u_nom(X))


def optimize_nlp(X, rob_model):
    """Set up and solve an optimization problem via nplsol"""
    n_x, n_u, u_min, u_max = rob_model.get_state_dims()

    # Symbolic variable for control input
    U:ca.MX = ca.MX.sym('U', n_u) 

    # Objective and constraints
    f = obj(X, U, rob_model)
    lbg = [u_min] * n_u  # Lower bound 
    ubg = [u_max] * n_u  # Upper bound 

    # QP structure
    nlp:dict = {'f': f, 'x': U, 'g': ca.vertcat(-rob_model.cbf(X,U,env_config['ox'],env_config['oy'],env_config['obs_r']), -u_min)} 
    # 'x' defines the vars being minimized over. 'f' is the function being minimized. 'g' corresponds to other constraints as functions
    opts:dict = {'ipopt.print_level':0,'print_time': 0}
    solver = ca.nlpsol('S', 'ipopt', nlp, opts)

    # Solve the NLP
    sol = solver(lbg=lbg, ubg=ubg) # can optionally give initial guess x0=[]
    u_opt = sol['x'][:].full().flatten()
    return u_opt


def optimize_optistack(X, rob_model):
    """Set up and solve an optimization problem via Opti Stack"""
    n_x, n_u, u_min, u_max = rob_model.get_state_dims()
    opti = ca.Opti()

    x = opti.parameter(n_x)
    opti.set_value(x, X)

    U = opti.variable(n_u)

    opti.minimize(obj(X, U, rob_model))
    opti.subject_to(rob_model.cbf(X,U,env_config['ox'],env_config['oy'],env_config['obs_r']) >= 0)
    # opti.subject_to(opti.bounded(u_min, U[0],u_max))
    # opti.subject_to(opti.bounded(u_min, U[1],u_max))

    opts:dict = {'ipopt.print_level':0,'print_time': 0}
    opti.solver('ipopt', opts)

    sol = opti.solve()
    return sol.value(U)


def main():
    i = 0
    v_min = np.inf
    i_min = 0
    rob_model = Unicycle(robot_r=env_config['robot_r'])
    x1_hist = []; x2_hist = []; th_hist = []
    u1_hist = []; u2_hist = []
    rob_model.set_goal(X_REF)
    x_c = rob_model.x0 # current state
    while np.linalg.norm(X_REF - x_c) > 0.1:   
        # print("-"*20) 
        i += 1 # increment of time step
        
        u_opt = optimize_optistack(x_c, rob_model)
        # u_opt = u_nom(x_c) # use when testing controller w/o CBF
        # print(f"u_opt: {u_opt}")
        if 5 < i < 45:
            if v_min < u_opt[0]:
                i_min = i
            v_min = min(v_min, u_opt[0])
        
        state_change = rob_model.Xdot(x_c, u_opt)
        # print(f"state change is {state_change*dt}/{dt}s = {state_change}/s")
        x_c = x_c + state_change*dt
        x1_hist.append(x_c[0])
        x2_hist.append(x_c[1])
        th_hist.append(x_c[2])
        u1_hist.append(u_opt[0])
        u2_hist.append(u_opt[1])
        if i>100:
            print(f"timed out...")
            break

    # print(f"total time steps to reach goal state: {i}")
    trajectory = {
        'x': x1_hist,
        'y': x2_hist,
        'th': th_hist,
        'u1': u1_hist,
        'u2': u2_hist
    }
    # with open(f'./data/cbf_static_{rob_model.kinematics_type}_kinematics.pkl', 'wb') as file:
    #     pickle.dump(trajectory, file)
    print(f"Finished with {np.linalg.norm(X_REF - x_c)} error and a minimum vel of {v_min} at timestep {i_min}")

    X_hist = [x1_hist, x2_hist, th_hist]
    U_hist = [u1_hist, u2_hist]

    plot_goal_error(X_hist, U_hist, rob_model.n_x, X_REF) 

    print(f"Now creating simulation")
    x0 = rob_model.x0
    sim = Simulation()
    sim.plot_simulation([trajectory], rob_model, env_config)


if __name__ == '__main__':
    main() 