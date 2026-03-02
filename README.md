# MAML-Accelerated Closed-Loop System Identification for CF2X Drone

This repository studies fast closed-loop system identification for quadrotors by combining:

- **Strategy-3 / ICI-based closed-loop identification**
- **MAML/Reptile meta-learning for rapid adaptation**
- **Contractive REN** as the surrogate dynamics model

Final report: `MAML-accelerated-drone-system-identification.pdf`

## Provenance and Method Heritage

- The drone and controller system used here are migrated and re-implemented from `gym-pybullet-drones`:
   - Drone: **CF2X configuration**
   - Controller: **DSLPID controller**
   - Source: https://github.com/utiasDSL/gym-pybullet-drones
- The system-identification methodology is inherited from *Neural Identification of Feedback-Stabilized Nonlinear Systems*.
   - Reference implementation: https://github.com/DecodEPFL/Nonlinear_system_identification

## Quick Start

Recommended: Python 3.10/3.11.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install --upgrade pip
pip install torch numpy scipy pandas matplotlib seaborn higher jupyter
```

## Run Experiments

Mass grid search:

```bash
python run_grid_search_mass.py
```

Mass + arm-length grid search:

```bash
python run_grid_search_mass_armlength.py
```

MAML training:

```bash
python "MAML Pipeline/run_maml_experiment.py" --epochs 20 --num_tasks 8 --num_traj 20
```

Reptile training:

```bash
python "MAML Pipeline/run_reptile_experiment.py" --epochs 20 --num_tasks 8 --num_traj 20
```

## Main Files

- `models_1_wrench.py`: CF2X dynamics + DSLPID interface + closed-loop system
- `contractive_REN.py`: Contractive REN model
- `run_grid_search_mass.py`: baseline vs MAML over mass variation
- `run_grid_search_mass_armlength.py`: 2D grid over mass and arm length
- `MAML Pipeline/meta_learning_pipeline.py`: task sampling + MAML training logic
- `MAML Pipeline/wrench_excitation.py`: wrench-excitation data pipeline

## Notes

- Notebooks `run_robot_drone_wrench*.ipynb` provide interactive analysis and visualization.
- For reproducibility, follow the hyperparameters in the report and script configs.