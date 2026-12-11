# Background Information and Mathematics 
## Abstract 
Safety-critical control is essential for the deployment of robots in unknown, uncertain environments. Much literature employs Control Barrier Functions (CBFs), which effectively guarantee safety in known environments. However, many existing works using CBFs or global planners with collision avoidance rely on complete state information. This work examines Belief Control Barrier Functions (BCBFs), which guarantee safety when the system uses state estimation. We demonstrate how state uncertainty and noise affect system safety in a simple 2D unicycle kinematics simulation. 

## System Model & Observation Model 
In this repository, the system model is based on the kinematics described in [[1]](#1).

Without noise (where $x$ is the state, $u$ is the control input, $z_k$ is the observation at time $k$, and $\ell$ is the observation model): 
$$\begin{split}
    \bm{\dot{x}} &= \bm{f}(\bm{x}, \bm{u})  \\ 
    \bm {z}_{k} &= \bm {\ell }\left(\bm {x}_{k}\right)
\end{split}$$

With noise (where $w$ is motion noise sampled from the Gaussian distribution described by the covariance matrix $Q$, and $v_k$ is observation noise sampled from the Gaussian distribution described by the covariance matrix $R$): 
$$\begin{split}
    \bm{\dot{x}} &= \bm{f}(\bm{x}, \bm{u}) + \bm{w}, \ \  \bm {w} \sim \mathcal {N}\left(\bm {0}, \bm {Q}\right) \\ 
    \bm {z}_{k} &= \bm {\ell }\left(\bm {x}_{k}\right) + \bm {v}_{k}, \ \ \bm {v}_{k} \sim \mathcal {N}\left(\bm {0}, \bm {R}_{k}\right)
\end{split}$$

## Control Barrier Function (CBF)
A control barrier function is a type of safety filter that defines a set of safe states ($\mathcal{C}$) based on a continuously differentiable function $h$. [[2]](#2)
$$\begin{split}
    \mathcal {C} &= \left\lbrace \bm {x} \in \mathcal {X} \mid h\left(\bm {x}\right) \geq 0\right\rbrace\\ 
    \partial \mathcal {C} &= \left\lbrace \bm {x} \in \mathcal {X} \mid h\left(\bm {x}\right) = 0\right\rbrace
\end{split}$$

At each state $x$, a quadratic program (QP) can be solved to determine a safe control input $u$ that minimally deviates from some other control task provided by a nominal controller $u_{nom}$, where $\alpha(\dot{})$ is a class-K function [[2]](#2).
$$\text{arg }\min_{u \in \mathcal{U}} {\frac{1}{2} \| \bm{u} -\bm{u}_{nom} \|^2}$$
$$\text{s.t. } \nabla{h}(\bm{x})^T \bm{f}(\bm{x},\bm{u}) + \alpha(h(\bm{x})) \geq 0$$

$u$ must appear in the QP's constraint, so the above constraint only works for systems with a relative of 1. In systems with a higher relative degree, one could use Higher-Order CBFs (HOCBFs) [[3]](#3) or Exponential CBFs (ECBFs). If there is a gain vector $\zeta$, the ECBF can be expressed as follows [[4]](#4):
$$\ddot{h}\left(\bm {x}\right) + \bm {\zeta }^{T} 
\begin{bmatrix}
h\left(\bm {x}\right) & \dot{h}\left(\bm {x}\right) 
\end{bmatrix}^{T}\geq 0$$


## Belief Control Barrier Function (BCBF) [[4]](#4)
A Belief Control Function adjusts CBFs by using belief states $b$, composed of a mean state estimate $\mu$ and covariance matrix $\Sigma$ that quantifies the uncertainty of the estimate.
$$\bm{b}=[\bm{\mu}, \ \text{vec}(\bm{\Sigma})]^T$$

The original CBF safety specification $h(x)$ is instead in the form of a half space (where $\bm{\alpha}$ is a vector with the same dimensions as $x$ and $\beta$ is a constant):
$$\bm{\alpha}^T \bm{x} \geq \beta$$

Then, the chance of violating a chance constraint with a probability of $\delta$ is evaluated using the Value-at-Risk (VaR). 
$$\Pr \left[\bm {\alpha }^{T} \bm {x} \geq \beta \right] \geq 1 - \delta \Leftrightarrow \text{VaR}_{\delta }(\bm {\alpha }^{T} \bm {x} - \beta) \geq 0$$

The risk-aware half-space is then defined as $h_b$:
$$\begin{split}
    h_{b}\left(\bm {b}\right) :=&\text{VaR}_{\delta }\left(\bm {\alpha }^{T} \bm {x} - \beta \right)\\ =&\bm {\alpha }^{T} \bm {\mu } - \beta - \text{erf}^{-1} \left(1 - 2 \delta \right)\sqrt{2 \bm {\alpha }^{T}\bm {\Sigma } \bm {\alpha }}
\end{split}$$

We use belief dynamics represented by an EKF. When sensor observations occur at discrete timesteps, the belief changes instantaneously to account for those measurements.

We formulate the QP as follows, extending it via ECBF as necessary:
$$\bm {u}^* = \text{arg} \min_{\bm {u} \in \mathcal {U}} \quad \left(\bm {u} - \bm {u}_{\text{nom}}\right)^{T} \left(\bm {u} - \bm {u}_{\text{nom}}\right)$$
$$\text {s.t. } \quad \dot{h}_{\bm{b}}(\bm{b}) + h_{\bm{b}}(\bm{b}) \geq 0$$


## Extended Kalman Filter (EKF) [[4]](#4)
Kalman filters (KFs) are a method of probabilistic state estimation for dynamic systems that account for uncertainty due to motion and sensor noise. Extended Kalman Filters (EKFs) expand on KFs by accounting for nonlinear systems. 

EKFs follow a predict-update cycle to estimate the state. 
Prediction step: Calculate a state estimate based on the estimate at the previous timestep and the system model as follows, where $A$ is the Jacobian of the system model $f(\mu, u)$.

$$\begin{split}
    \dot{\bm {\mu }} &= f(\bm{\mu}, \bm{u}) \\ 
    \dot{\bm {\Sigma }} &= \bm {A} \bm {\Sigma } + \bm {\Sigma } \bm {A}^{T} + \bm {Q}
\end{split}$$

$$\bm{\dot{b}}=\begin{bmatrix}
    \bm{\dot{\mu}} \\ \text{vec}\left(\bm{\dot{\Sigma}}\right)
\end{bmatrix} $$

Next, the predicted mean $\mu^-$ and predicted covariance $\Sigma^-$ are evaluated via forward integration of the belief dynamics:
$$\bm{\mu}^-= \bm{\mu} + \bm{\dot{\mu}} \ dt$$
$$\bm{\Sigma}^- = \bm{\Sigma} +\bm{\dot{\Sigma}} \ dt$$

Update step (where $K$ is the Kalman Gain): 
$$\bm {K} = \bm {\Sigma }^- \bm {H}^{T} \left(\bm {H} \bm {\Sigma }^- \bm {H}^{T} + \bm {R}\right)^{-1}$$

$$\bm{\mu }= \bm {\mu }^- + \bm {K} \left(\bm {z}_{k} - \bm {\ell }\left(\bm {\mu }^-\right)\right) $$
$$\bm{\Sigma } = \left(\bm {I} - \bm {K} \bm {H}\right) \bm {\Sigma }^-$$

## Nominal Controller 
Any nominal controller could be used. Here, however, we use a proportional position controller as follows. 

First calculate distance and angle error to get to the goal Cartesian coordinate.
$$\begin{split}
    \bm{e}_{d} &= ||\bm{x}_{goal} - \bm{\mu}|| \\
    \phi &= \text{atan2 } (e_{dy}, \ e_{dx}) \\
    e_{\theta} &= \phi - \theta_{current}
\end{split}$$

Then, proportional control (with some modifications) based on error
$$\begin{split} 
    \omega &= k_1e_{\theta} \\
    \text{if } e_{\theta} < \frac{\pi}{2} : v &= k_1 e_d\cos{e_{\theta}} \\
    \text{else } : v &= 0 
\end{split}$$

## Redefining $\alpha$ for a Circular Obstacle 
The half-space for a circular obstacle (or a desired distance from some specified location) depends on the system's current state, and is formulated as follows according to [[4]](#4).
$$\bm{\alpha} = \frac{\bm{\mu} - \bm{x}_{obs}}{||\bm{\mu}-\bm{x}_{obs}||_2}$$
$$h(\bm{b})=\text{VaR}_\delta (\bm{\alpha}^T(\bm{\mu}-\bm{x}_{obs})-r)  \geq 0$$


## Acknowledgements 
Thank you to Rohan Walia for providing many helpful resources, answering questions, and discussing the project along the way. Thank you for providing some of your previous work ([[5]](#5)) as a resource. 
Thank you to Professor Leahy for advising this project and offering lots of helpful advice. I appreciate everything you've done to make the project possible​.

## References

<a id="1">[1]</a>
S. G. Tzafestas, *Introduction to Mobile Robot Control*. Oxford: Elsevier, 2014.

<a id="2">[2]</a>
Kai-Chieh Hsu, Haimin Hu, and Jaime F Fisac. “The safety filter: A unified view of safety-critical control in autonomous systems”. In: *Annual Review of Control, Robotics, and Autonomous Systems* 7 (2023).

<a id="3">[3]</a>
Wei Xiao and Calin Belta. “High-Order Control Barrier Functions”. In: *IEEE Transactions on Automatic Control* 67.7 (2022), pp. 3655–3662. doi: 10.1109/TAC.2021.3105491.

<a id="4">[4]</a>
Matti Vahs, Christian Pek, and Jana Tumova. “Belief Control Barrier Functions for Risk-Aware Control”. In: *IEEE Robotics and Automation Letters* 8.12 (2023), pp. 8565–8572. doi: 10.1109/LRA.2023.3330662.

<a id="5">[5]</a>
Rohan Walia et al. “Belief Space Control of Safety-Critical Systems Under State-Dependent Measurement Noise”. In: *2026 American Control Conference (ACC)*. 2026, pp. 3787–3794.

