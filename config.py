import numpy as np
import jax.numpy as jnp
from cbf_utils import Barrier

## TEST SETTINGS
CBF_TYPE     = "ECBF" # options: 'BCBF', 'ECBF'
STATE_EST    = "EKF"  # options: 'EKF', 'GEKF', False
NOISE_LEVEL  = "Low" # options: 'High', 'Low' # refers to observation noise
BARRIER_TYPE = Barrier.circle # options: Barrier.wall, Barrier.circle, False

## CBF settings
DELTA = 0.001  # probability of being outside the safe set
H = jnp.eye(3) # derivative of observation model
CBF_GAIN = 0.2
C1 = 0.45
C2 = 1.
BUFFER = 0.2 # Buffer for ECBF

## State Estimation Settings 
Q_MAT = jnp.diag(jnp.array([0.1, 0.1, 0.005])**2) # motion noise
# observation noise
if NOISE_LEVEL == "High":
    R_MAT = jnp.diag(jnp.array([0.4, 0.4, 0.2])**2)
elif NOISE_LEVEL == "Low":
    R_MAT = jnp.diag(jnp.array([0.2, 0.2, 0.1])**2)

## Environment Settings 
X0           = np.array([0.,0.,np.pi/4]) # Starting location 
X_REF        = jnp.array([3.,3.,0.])     # Goal location

START_NOISE = np.array([0.2, 0.2, 0.2])**2 # randomize the starting location
X0_act       = np.random.normal(X0, START_NOISE, size=3)

env_config: dict = {
    'ox'      : 1.5   , # obstacle location 
    'oy'      : 1.5   , # obstacle location
    'robot_r' : 0.01  , # robot radius 
    'obs_r'   : 0.75  , # static obstacle radius
    'wall_loc': 1.5   , # intercept b of wall of form y>=mx - b OR x<=b if slope noted as inf
    'wall_slp': np.inf, # wall slope m OR np.inf for vertical wall x<=b
    'x_ref'   : X_REF, 
}
DT:float     = 0.1    # step time, 10 Hz
TIME_LIMIT   = 150    # max simulation time