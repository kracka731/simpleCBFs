# simpleCBFs

This repository includes some implementations of Control Barrier Functions (CBFs) in a simulated 2D environment via Matplotlib. It was developed as to compare Belief CBFs (BCBFs) to CBFs that do not use state estimation. This was part of a robotics engineering capstone project advised by Professor Kevin Leahy at Worcester Polytechnic Institute (WPI). For more information on the mathematics, see `background_info.md`.

## Project Setup 
1. Create a virtual environment via your preferred method. 
1. Install requirements. 
1. Adjust testing & environment settings within the `config.py` file 
1. Run ```$ python pipeline.py```, ```$ python collect_data.py```, or ```$ python display_data.py```

## Overview of each file 
- `bcbf.py` = Contains the classes for various formulations of different types of CBFs and state estimators.
- `canonical_kinematics.py` = System models based on simple mobile robot kinematics. Includes a nominal controller 
- `cbf_utils.py` = Utility classes and functions, including various plots.
- `pipeline.py` = Runs the simulation loop and corresponding optimizers as the system moves from the start to the goal state 
- `sim.py` = Visual simulation engine via Matplotlib.
- `collect_data.py` = Repeats the entire simulation some desired amount of times and stores trajectory information to files within a "data" folder. 
- `display_data.py` = Extracts information from saved files to display multiple trajectories on the same graph, allowing comparison of varying noise levels and types of CBFs. Also displays the system's minimum distance to the obstacle across various runs.
- `config.py` = Adjust configuration that will be used in all other files except `display_data.py`.

