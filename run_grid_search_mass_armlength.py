"""
Grid Search Script for Mass Parameter Variation
================================================
This script runs a complete grid search over the drone mass parameter,
providing the SAME comprehensive analysis as the notebook but fully automated.

For each mass value, it:
1. Creates drone plant with that mass
2. Generates training/validation/test data
3. Trains both Baseline (random init) and MAML (pre-trained) models
4. Evaluates performance on test datasets
5. Records MSE and R² with 95% confidence intervals
6. Calculates MAML improvement over baseline

Visualizations (configurable):
- Training data visualization (excitation, wrench, trajectories)
- Training/validation loss curves (Baseline vs MAML)
- Test trajectory comparison (position & velocity)
- Prediction error analysis
- MSE and R² statistical distributions
- Final grid search summary (4-panel plot with table)

Configuration:
    SHOW_DETAILED_PLOTS = True/False  # Show plots during iteration
    SAVE_INDIVIDUAL_PLOTS = True/False  # Save plots for each mass value

Output Structure:
    results/grid_search_mass/
    ├── mass_0.018kg/
    │   ├── training_data.png
    │   ├── loss_curves.png
    │   ├── trajectory_comparison.png
    │   ├── error_analysis.png
    │   └── mse_r2_distributions.png
    ├── mass_0.028kg/
    │   └── ...
    ├── mass_0.038kg/
    │   └── ...
    ├── mass_0.048kg/
    │   └── ...
    ├── grid_search_results_mass.csv
    └── grid_search_results_mass_analysis.png

Usage:
    python run_grid_search_mass.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Import project modules
from utils import set_params, set_params_robot
from models_1_wrench import (
    DronePlant, DroneControllerK, ClosedLoopSystem
)
from contractive_REN import ContractiveREN
import random

# Create cf2x parameter dictionary (from assets/cf2x.urdf)
# This matches the default CF2X parameters used by DronePlant
cf2x = {
    'm': 0.038,  # mass in kg (from URDF: <mass value="0.038"/>)
    'ixx': 1.4e-5,
    'iyy': 1.4e-5,
    'izz': 2.17e-5,
}

# ============================================================================
# Excitation Generation Function (from notebook)
# ============================================================================

def generate_wrench_excitation(
    num_signals,
    horizon,
    mode="gaussian",
    torque_std=(60.0, 60.0, 40.0),
    thrust_std=0.05,
    torque_limit=(400.0, 400.0, 250.0),
    thrust_limit=0.2,
    beta=0.05,
    steps_per_bit=10,
    active_channels=(True, True, True, True),
    seed=None,
):
    """Generate 4-channel body-wrench excitation [tau_x, tau_y, tau_z, thrust]."""
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

    if len(active_channels) != 4:
        raise ValueError(f"active_channels must have length 4, got {len(active_channels)}")
    if not any(active_channels):
        raise ValueError("At least one channel must be active")

    torque_std = torch.tensor(torque_std, dtype=torch.float32)
    torque_limit = torch.tensor(torque_limit, dtype=torch.float32)
    thrust_std = torch.tensor([thrust_std], dtype=torch.float32)
    thrust_limit = torch.tensor([thrust_limit], dtype=torch.float32)

    stds = torch.cat([torque_std, thrust_std])
    limits = torch.cat([torque_limit, thrust_limit])

    def _mask_inactive(x):
        for idx, active in enumerate(active_channels):
            if not active:
                x[:, :, idx] = 0.0
        return x

    if mode == "gaussian":
        noise = torch.randn(num_signals, horizon, 4) * stds.view(1, 1, -1)
        x = torch.clamp(noise, -limits.view(1, 1, -1), limits.view(1, 1, -1))
        return _mask_inactive(x)

    if mode == "bandlimited":
        noise = torch.randn(num_signals, horizon, 4) * stds.view(1, 1, -1)
        x = torch.zeros_like(noise)
        x[:, 0, :] = torch.clamp(noise[:, 0, :], -limits, limits)
        for t in range(1, horizon):
            x[:, t, :] = (1.0 - beta) * x[:, t - 1, :] + beta * noise[:, t, :]
            x[:, t, :] = torch.clamp(x[:, t, :], -limits, limits)
        return _mask_inactive(x)

    if mode == "prbs":
        total_bits = int(np.ceil(horizon / steps_per_bit))
        bits = torch.sign(torch.randn(num_signals, total_bits, 4))
        amp = limits.view(1, 1, -1)
        seq = bits.repeat_interleave(steps_per_bit, dim=1)[:, :horizon, :] * amp
        return _mask_inactive(seq)

    if mode == "multiband":
        torque_std_np = torque_std.numpy()
        torque_lim_np = torque_limit.numpy()
        thrust_std_np = thrust_std.numpy()[0]
        thrust_lim_np = thrust_limit.numpy()[0]
        x1 = generate_wrench_excitation(
            num_signals,
            horizon,
            mode="bandlimited",
            torque_std=tuple(0.7 * torque_std_np),
            thrust_std=float(0.7 * thrust_std_np),
            torque_limit=tuple(0.7 * torque_lim_np),
            thrust_limit=float(0.7 * thrust_lim_np),
            beta=0.05,
            active_channels=active_channels,
            seed=None,
        )
        x2 = generate_wrench_excitation(
            num_signals,
            horizon,
            mode="bandlimited",
            torque_std=tuple(0.3 * torque_std_np),
            thrust_std=float(0.3 * thrust_std_np),
            torque_limit=tuple(0.3 * torque_lim_np),
            thrust_limit=float(0.3 * thrust_lim_np),
            beta=0.5,
            active_channels=active_channels,
            seed=None,
        )
        x = x1 + x2
        return _mask_inactive(torch.clamp(x, -limits.view(1, 1, -1), limits.view(1, 1, -1)))

    raise ValueError(f"Unknown mode: {mode}")

# ============================================================================
# Configuration
# ============================================================================

# Grid search parameters
MASS_VALUES = np.arange(0.020, 0.021, 0.001)  # [0.027, 0.028, 0.029, ...] kg
ARM_LENGTH_VALUES = np.arange(0.0370, 0.0380, 0.001)  # [0.035, 0.037, 0.039, 0.041, 0.043] m
NUM_EVALUATION_SEEDS = 50  # Number of test datasets per parameter combination

# Visualization control
SHOW_DETAILED_PLOTS = True  # Show intermediate plots for each iteration
SAVE_INDIVIDUAL_PLOTS = False # Save plots for each iteration

# Model parameters
MAML_MODEL_PATH = r"C:\D\EPFL\EPFL-Courses\Nonlinear_system_identification\MAML Pipeline\Documents\maml_mid_order_2_mass20-26_arm370-420_denorm_loss_weight_110101_epoch150_lr1e-4_innerlr1e-4_inistd_0.02_rightconfig_controller_steady_grad_clip5—lrsched_epoch80.pt"
SAVE_FOLDER = "results/grid_search_mass_armlength"

# Simulation parameters
HORIZON = 150
TRAIN_SIZE = 32
VAL_SIZE = 20
TEST_SIZE = 20
BATCH_SIZE = 16
TS = 0.02
LEARNING_RATE = 1e-4
EPOCHS = 10
N_XI = 13
DIM_NL = 13  # Dimension of nonlinear block (matches notebook)
INITIALIZATION_STD = 0.02

# Excitation parameters (MUST match notebook exactly!)
EXC_MODE = 'gaussian'  # Notebook uses 'gaussian', not 'random_walk'
EXC_TORQUE_STD = (3e-4, 3e-4, 3e-4)  # N·m per channel (very small physical disturbances)
EXC_THRUST_STD = 5e-2  # N (thrust disturbance)
EXC_TORQUE_LIMIT = (3.0e-3, 3.0e-3, 2.6e-3)  # N·m clip per channel
EXC_THRUST_LIMIT = 2e-1  # N clip
EXC_BETA = 0.05  # smoothing factor (unused for gaussian mode)
EXC_STEPS_PER_BIT = 10  # for prbs mode
ACTIVE_CHANNELS = (True, True, True, True)  # [τx, τy, τz, thrust]

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Using device: {DEVICE}")
print(f"Grid search will test {len(MASS_VALUES)} mass values: {MASS_VALUES}")
print(f"Grid search will test {len(ARM_LENGTH_VALUES)} arm_length values: {ARM_LENGTH_VALUES}")
print(f"Total parameter combinations: {len(MASS_VALUES) * len(ARM_LENGTH_VALUES)}")

# ============================================================================
# Helper Functions
# ============================================================================

def calculate_ci(data, confidence=0.95):
    """Calculate mean and 95% confidence interval"""
    data = np.array(data)
    mean_val = np.mean(data)
    sem = stats.sem(data)
    ci = sem * stats.t.ppf((1 + confidence) / 2, len(data) - 1)
    return mean_val, ci


def compute_normalization_stats(train_excitation, train_output):
    """Compute normalization statistics from training data (matching notebook exactly)"""
    with torch.no_grad():
        # Excitation normalization (set to identity per notebook)
        exc_mean = train_excitation.mean(dim=(0, 1)) + 1e-9
        exc_std = train_excitation.std(dim=(0, 1)) + 1e-9
        exc_mean = torch.zeros_like(exc_mean)
        exc_std = torch.ones_like(exc_std)
        
        # Output segment-wise normalization
        # Position [0:3]
        pos_mean = train_output[:, :, 0:3].mean(dim=(0, 1)) + 1e-9
        pos_std = train_output[:, :, 0:3].std(dim=(0, 1)) + 1e-9
        pos_mean = torch.zeros(3)
        pos_std = torch.ones(3)
        
        # Velocity [3:6]
        vel_mean = train_output[:, :, 3:6].mean(dim=(0, 1)) + 1e-9
        vel_std = train_output[:, :, 3:6].std(dim=(0, 1)) + 1e-9
        vel_mean = torch.zeros(3)
        vel_std = torch.ones(3)
        
        # Quaternion [6:10] - NO normalization (identity)
        quat_mean = torch.zeros(4)
        quat_std = torch.ones(4)
        
        # Omega [10:13]
        omega_mean = train_output[:, :, 10:13].mean(dim=(0, 1)) + 1e-9
        omega_std = train_output[:, :, 10:13].std(dim=(0, 1)) + 1e-9
        omega_mean = torch.zeros(3)
        omega_std = torch.ones(3)
        
        y_mean = torch.cat([pos_mean, vel_mean, quat_mean, omega_mean])
        y_std = torch.cat([pos_std, vel_std, quat_std, omega_std])
    
    return {
        'exc_mean': exc_mean,
        'exc_std': exc_std,
        'y_mean': y_mean,
        'y_std': y_std
    }


def normalize_tensor(batch, mean, std):
    """Normalize tensor using mean and std"""
    target_shape = (1,) * (batch.dim() - 1) + (mean.shape[-1],)
    mean_view = mean.view(target_shape).to(batch.device)
    std_view = std.view(target_shape).to(batch.device)
    return (batch - mean_view) / std_view


def denormalize_tensor(batch, mean, std):
    """Denormalize tensor using mean and std"""
    target_shape = (1,) * (batch.dim() - 1) + (mean.shape[-1],)
    mean_view = mean.view(target_shape).to(batch.device)
    std_view = std.view(target_shape).to(batch.device)
    return batch * std_view + mean_view


def position_velocity_loss(y_pred, y_true):
    """Custom loss function: weighted MSE on position, velocity, quaternion, omega"""
    pv_pred = y_pred[:, :, 0:6]
    pv_true = y_true[:, :, 0:6]
    quat_pred = y_pred[:, :, 6:10]
    quat_true = y_true[:, :, 6:10]
    omega_pred = y_pred[:, :, 10:13]
    omega_true = y_true[:, :, 10:13]
    
    mse_pv = torch.mean((pv_pred - pv_true) ** 2)
    mse_quat = torch.mean((quat_pred - quat_true) ** 2)
    mse_omega = torch.mean((omega_pred - omega_true) ** 2)
    
    return mse_pv + 0.1 * mse_quat + 0.1 * mse_omega


def compute_mse_r2(y_true, y_pred, indices=None):
    """Compute MSE and R² for specified output indices"""
    if indices is not None:
        y_true = y_true[:, :, indices]
        y_pred = y_pred[:, :, indices]
    
    mse = np.mean((y_true - y_pred) ** 2)
    
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    return mse, r2


def plot_training_data(wrench_excitation, plant_wrench, output_data, save_path=None):
    """Plot training data: excitation, applied wrench, and trajectories"""
    wrench_np = wrench_excitation.detach().numpy()
    plant_wrench_np = plant_wrench.detach().numpy()
    output_np = output_data.detach().numpy()
    
    # Derive yaw from quaternion
    qw = output_np[:, :, 6]
    qx = output_np[:, :, 7]
    qy = output_np[:, :, 8]
    qz = output_np[:, :, 9]
    yaw_np = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    
    # Excitation signals
    exc_names = ["Excitation τx (N·m)", "Excitation τy (N·m)", 
                 "Excitation τz (N·m)", "Excitation thrust (N)"]
    for i in range(4):
        axes[0, i].plot(wrench_np[:5, :, i].T, alpha=0.7)
        axes[0, i].set_title(exc_names[i])
        axes[0, i].set_ylabel("Wrench")
        axes[0, i].grid(True, alpha=0.3)
    
    # Applied wrench
    applied_names = ["Applied τx (N·m)", "Applied τy (N·m)", 
                     "Applied τz (N·m)", "Applied thrust (N)"]
    for i in range(4):
        axes[1, i].plot(plant_wrench_np[:5, :, i].T, alpha=0.7)
        axes[1, i].set_title(applied_names[i])
        axes[1, i].set_ylabel("Wrench")
        axes[1, i].grid(True, alpha=0.3)
    
    # Position trajectories
    position_names = ["X Position (m)", "Y Position (m)", "Z Position (m)", "Yaw (rad)"]
    for i in range(3):
        axes[2, i].plot(output_np[:5, :, i].T, alpha=0.7)
        axes[2, i].set_title(position_names[i])
        axes[2, i].set_xlabel("Time Steps")
        axes[2, i].set_ylabel("Position (m)")
        axes[2, i].grid(True, alpha=0.3)
    
    axes[2, 3].plot(yaw_np[:5, :].T, alpha=0.7)
    axes[2, 3].set_title(position_names[3])
    axes[2, 3].set_xlabel("Time Steps")
    axes[2, 3].set_ylabel("Angle (rad)")
    axes[2, 3].grid(True, alpha=0.3)
    
    fig.suptitle("Training Data Visualization", fontsize=16, fontweight="bold")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  ✓ Saved: {save_path}")
    plt.show()


def plot_loss_curves(train_losses_baseline, val_losses_baseline,
                     train_losses_maml, val_losses_maml, save_path=None):
    """Plot training and validation loss comparison"""
    epochs = range(len(train_losses_baseline))
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Training loss
    axes[0].plot(epochs, train_losses_baseline, label='Baseline (Random Init)', 
                 color='blue', linewidth=2)
    axes[0].plot(epochs, train_losses_maml, label='MAML (Pre-trained)', 
                 color='red', linewidth=2)
    axes[0].set_xlabel('Epochs', fontsize=12)
    axes[0].set_ylabel('Training Loss (MSE)', fontsize=12)
    axes[0].set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Validation loss
    axes[1].plot(epochs, val_losses_baseline, label='Baseline (Random Init)', 
                 color='blue', linewidth=2)
    axes[1].plot(epochs, val_losses_maml, label='MAML (Pre-trained)', 
                 color='red', linewidth=2)
    axes[1].set_xlabel('Epochs', fontsize=12)
    axes[1].set_ylabel('Validation Loss (MSE)', fontsize=12)
    axes[1].set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  ✓ Saved: {save_path}")
    plt.show()


def plot_trajectory_comparison(y_true, y_baseline, y_maml, save_path=None):
    """Plot position and velocity trajectory comparison"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    position_names = ['X Position (m)', 'Y Position (m)', 'Z Position (m)']
    velocity_names = ['Vx (m/s)', 'Vy (m/s)', 'Vz (m/s)']
    
    num_traj = min(5, y_true.shape[0])
    
    # Position trajectories
    for idx in range(3):
        for i in range(num_traj):
            axes[0, idx].plot(y_true[i, :, idx], alpha=0.6, color='black', 
                             linewidth=1.5, label='Real' if i == 0 else '')
            axes[0, idx].plot(y_baseline[i, :, idx], alpha=0.5, color='blue', 
                             linestyle='--', label='Baseline' if i == 0 else '')
            axes[0, idx].plot(y_maml[i, :, idx], alpha=0.5, color='red', 
                             linestyle=':', label='MAML' if i == 0 else '')
        
        axes[0, idx].set_ylabel(position_names[idx], fontsize=12)
        axes[0, idx].grid(True, alpha=0.3)
        axes[0, idx].legend(loc='best', fontsize=9)
    
    # Velocity trajectories
    for idx in range(3):
        for i in range(num_traj):
            axes[1, idx].plot(y_true[i, :, 3+idx], alpha=0.6, color='black', 
                             linewidth=1.5, label='Real' if i == 0 else '')
            axes[1, idx].plot(y_baseline[i, :, 3+idx], alpha=0.5, color='blue', 
                             linestyle='--', label='Baseline' if i == 0 else '')
            axes[1, idx].plot(y_maml[i, :, 3+idx], alpha=0.5, color='red', 
                             linestyle=':', label='MAML' if i == 0 else '')
        
        axes[1, idx].set_ylabel(velocity_names[idx], fontsize=12)
        axes[1, idx].set_xlabel('Time Steps', fontsize=12)
        axes[1, idx].grid(True, alpha=0.3)
        axes[1, idx].legend(loc='best', fontsize=9)
    
    fig.suptitle('Trajectory Comparison: Real vs Baseline vs MAML', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  ✓ Saved: {save_path}")
    plt.show()


def plot_error_analysis(y_true, y_baseline, y_maml, save_path=None):
    """Plot prediction error analysis"""
    error_baseline = y_true - y_baseline
    error_maml = y_true - y_maml
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    position_names = ['X Error (m)', 'Y Error (m)', 'Z Error (m)']
    velocity_names = ['Vx Error (m/s)', 'Vy Error (m/s)', 'Vz Error (m/s)']
    
    horizon = y_true.shape[1]
    time_steps = np.arange(horizon)
    
    # Position errors
    for idx in range(3):
        mean_err_baseline = np.mean(error_baseline[:, :, idx], axis=0)
        std_err_baseline = np.std(error_baseline[:, :, idx], axis=0)
        mean_err_maml = np.mean(error_maml[:, :, idx], axis=0)
        std_err_maml = np.std(error_maml[:, :, idx], axis=0)
        
        axes[0, idx].plot(time_steps, mean_err_baseline, label='Baseline', 
                         color='blue', linewidth=2)
        axes[0, idx].fill_between(time_steps, 
                                  mean_err_baseline - std_err_baseline,
                                  mean_err_baseline + std_err_baseline,
                                  color='blue', alpha=0.2)
        
        axes[0, idx].plot(time_steps, mean_err_maml, label='MAML', 
                         color='red', linewidth=2)
        axes[0, idx].fill_between(time_steps, 
                                  mean_err_maml - std_err_maml,
                                  mean_err_maml + std_err_maml,
                                  color='red', alpha=0.2)
        
        axes[0, idx].axhline(y=0, color='black', linestyle='--', alpha=0.3)
        axes[0, idx].set_ylabel(position_names[idx], fontsize=12)
        axes[0, idx].legend(loc='best', fontsize=10)
        axes[0, idx].grid(True, alpha=0.3)
    
    # Velocity errors
    for idx in range(3):
        mean_err_baseline = np.mean(error_baseline[:, :, 3+idx], axis=0)
        std_err_baseline = np.std(error_baseline[:, :, 3+idx], axis=0)
        mean_err_maml = np.mean(error_maml[:, :, 3+idx], axis=0)
        std_err_maml = np.std(error_maml[:, :, 3+idx], axis=0)
        
        axes[1, idx].plot(time_steps, mean_err_baseline, label='Baseline', 
                         color='blue', linewidth=2)
        axes[1, idx].fill_between(time_steps, 
                                  mean_err_baseline - std_err_baseline,
                                  mean_err_baseline + std_err_baseline,
                                  color='blue', alpha=0.2)
        
        axes[1, idx].plot(time_steps, mean_err_maml, label='MAML', 
                         color='red', linewidth=2)
        axes[1, idx].fill_between(time_steps, 
                                  mean_err_maml - std_err_maml,
                                  mean_err_maml + std_err_maml,
                                  color='red', alpha=0.2)
        
        axes[1, idx].axhline(y=0, color='black', linestyle='--', alpha=0.3)
        axes[1, idx].set_ylabel(velocity_names[idx], fontsize=12)
        axes[1, idx].set_xlabel('Time Steps', fontsize=12)
        axes[1, idx].legend(loc='best', fontsize=10)
        axes[1, idx].grid(True, alpha=0.3)
    
    fig.suptitle('Prediction Error Analysis: Baseline vs MAML', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  ✓ Saved: {save_path}")
    plt.show()


def plot_mse_r2_distributions(mse_baseline, mse_maml, r2_baseline, r2_maml, save_path=None):
    """Plot MSE and R² distributions as histograms"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # MSE distribution
    axes[0, 0].hist(mse_baseline, bins=20, color='blue', alpha=0.6, 
                    edgecolor='black', label='Baseline')
    axes[0, 0].axvline(np.mean(mse_baseline), color='blue', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(mse_baseline):.6f}')
    axes[0, 0].hist(mse_maml, bins=20, color='red', alpha=0.6, 
                    edgecolor='black', label='MAML')
    axes[0, 0].axvline(np.mean(mse_maml), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(mse_maml):.6f}')
    axes[0, 0].set_xlabel('MSE', fontsize=12)
    axes[0, 0].set_ylabel('Frequency', fontsize=12)
    axes[0, 0].set_title('MSE Distribution', fontsize=13, fontweight='bold')
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].grid(True, alpha=0.3)
    
    # R² distribution
    axes[0, 1].hist(r2_baseline, bins=20, color='blue', alpha=0.6, 
                    edgecolor='black', label='Baseline')
    axes[0, 1].axvline(np.mean(r2_baseline), color='blue', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(r2_baseline):.6f}')
    axes[0, 1].hist(r2_maml, bins=20, color='red', alpha=0.6, 
                    edgecolor='black', label='MAML')
    axes[0, 1].axvline(np.mean(r2_maml), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(r2_maml):.6f}')
    axes[0, 1].set_xlabel('R²', fontsize=12)
    axes[0, 1].set_ylabel('Frequency', fontsize=12)
    axes[0, 1].set_title('R² Distribution', fontsize=13, fontweight='bold')
    axes[0, 1].legend(fontsize=9)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Box plots for comparison
    axes[1, 0].boxplot([mse_baseline, mse_maml], labels=['Baseline', 'MAML'])
    axes[1, 0].set_ylabel('MSE', fontsize=12)
    axes[1, 0].set_title('MSE Box Plot Comparison', fontsize=13, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].boxplot([r2_baseline, r2_maml], labels=['Baseline', 'MAML'])
    axes[1, 1].set_ylabel('R²', fontsize=12)
    axes[1, 1].set_title('R² Box Plot Comparison', fontsize=13, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    fig.suptitle('Statistical Distribution Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  ✓ Saved: {save_path}")
    plt.show()


def train_model(model, train_data, val_data, x0, norm_stats, epochs, learning_rate, batch_size, device):
    """Train a model with normalization and custom loss (matching notebook exactly)"""
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    train_u, train_y = train_data
    val_u, val_y = val_data
    
    # Normalize x0 for model input
    x0_normalized = normalize_tensor(x0.unsqueeze(0).unsqueeze(0), 
                                     norm_stats['y_mean'], 
                                     norm_stats['y_std']).squeeze(0).squeeze(0).to(device)
    
    train_losses = []
    val_losses = []
    
    # Create random permutation for shuffling (matching DataLoader behavior)
    num_samples = len(train_u)
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        # Shuffle training data each epoch
        perm = torch.randperm(num_samples)
        train_u_shuffled = train_u[perm]
        train_y_shuffled = train_y[perm]
        
        # Training
        for i in range(0, num_samples, batch_size):
            batch_u = train_u_shuffled[i:i+batch_size].to(device)
            batch_y = train_y_shuffled[i:i+batch_size].to(device)
            
            # Normalize inputs
            batch_u_norm = normalize_tensor(batch_u, norm_stats['exc_mean'], norm_stats['exc_std'])
            batch_y_norm = normalize_tensor(batch_y, norm_stats['y_mean'], norm_stats['y_std'])
            
            optimizer.zero_grad()
            
            # Model takes (x0_normalized, excitation_normalized)
            y_pred_norm = model(x0_normalized, batch_u_norm)
            
            # Loss in normalized space
            loss = position_velocity_loss(y_pred_norm, batch_y_norm)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        train_losses.append(epoch_loss / num_batches)
        
        # Validation
        model.eval()
        val_loss_epoch = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for i in range(0, len(val_u), batch_size):
                batch_u = val_u[i:i+batch_size].to(device)
                batch_y = val_y[i:i+batch_size].to(device)
                
                batch_u_norm = normalize_tensor(batch_u, norm_stats['exc_mean'], norm_stats['exc_std'])
                batch_y_norm = normalize_tensor(batch_y, norm_stats['y_mean'], norm_stats['y_std'])
                
                y_pred_norm = model(x0_normalized, batch_u_norm)
                loss_batch = position_velocity_loss(y_pred_norm, batch_y_norm)
                
                val_loss_epoch += loss_batch.item()
                val_batches += 1
        
        val_losses.append(val_loss_epoch / val_batches)
        
        if (epoch + 1) % 50 == 0:
            print(f"    Epoch {epoch+1}/{epochs}: Train Loss = {train_losses[-1]:.6f}, Val Loss = {val_losses[-1]:.6f}")
    
    return train_losses, val_losses


# ============================================================================
# Main Grid Search Loop
# ============================================================================

def run_grid_search():
    """Run complete 2D grid search over mass and arm_length values"""
    
    # Create save folder
    os.makedirs(SAVE_FOLDER, exist_ok=True)
    
    # Result storage (2D arrays)
    results = {
        'mass': [],
        'arm_length': [],
        'baseline_mse_mean': [],
        'baseline_mse_ci': [],
        'baseline_r2_mean': [],
        'baseline_r2_ci': [],
        'maml_mse_mean': [],
        'maml_mse_ci': [],
        'maml_r2_mean': [],
        'maml_r2_ci': [],
        'mse_improvement_percent': []
    }
    
    # Save original mass
    cf2x_original_mass = cf2x['m']
    
    # Load MAML model
    print(f"\nLoading MAML model from: {MAML_MODEL_PATH}")
    maml_state_dict = torch.load(MAML_MODEL_PATH, map_location=DEVICE)
    
    # 2D Grid search loop
    total_iterations = len(MASS_VALUES) * len(ARM_LENGTH_VALUES)
    iteration_count = 0
    
    for mass_idx, current_mass in enumerate(MASS_VALUES):
        for arm_idx, current_arm_length in enumerate(ARM_LENGTH_VALUES):
            iteration_count += 1
            print(f"\n{'='*80}")
            print(f"GRID SEARCH ITERATION {iteration_count}/{total_iterations}")
            print(f"Testing mass = {current_mass:.4f} kg, arm_length = {current_arm_length:.4f} m")
            print(f"{'='*80}\n")
            
            results['mass'].append(current_mass)
            results['arm_length'].append(current_arm_length)
            
            # Create parameter-specific folder for plots
            param_folder = os.path.join(SAVE_FOLDER, f"mass_{current_mass:.4f}kg_arm_{current_arm_length:.4f}m")
            if SAVE_INDIVIDUAL_PLOTS:
                os.makedirs(param_folder, exist_ok=True)
            
            # Modify cf2x mass
            cf2x['m'] = current_mass
            print(f"Set cf2x mass to: {cf2x['m']:.4f} kg")
            print(f"Set arm_length to: {current_arm_length:.4f} m")
            
            # ====================================================================
            # 1. Create Plant and Controller
            # ====================================================================
            plant = DronePlant(
                dt=TS,
                use_urdf=False,  # Disable URDF to use custom parameters
                mass=current_mass,  # Pass the grid search mass value
                arm_length=current_arm_length,  # Pass the grid search arm_length value
                output_mode="full",
                enable_drag=True,
                enable_ground_effect=True
            )
            
            # Controller uses FIXED standard parameters (realistic black-box scenario)
            # This simulates: you have a standard controller, but the actual drone has unknown mass
            controller = DroneControllerK(
                output_mode="full",
                p_d=(1, 1, 1),
                control_timestep=TS
                # use_urdf=True by default, uses standard CF2X parameters (mass=0.038)
            )
            
            closed_loop = ClosedLoopSystem(plant, controller)
            
            # ====================================================================
            # 2. Generate Training Data
            # ====================================================================
            print("Generating training data...")
            wrench_excitation_train = generate_wrench_excitation(
                num_signals=TRAIN_SIZE,
                horizon=HORIZON,
                mode=EXC_MODE,
                torque_std=EXC_TORQUE_STD,
                thrust_std=EXC_THRUST_STD,
                torque_limit=EXC_TORQUE_LIMIT,
                thrust_limit=EXC_THRUST_LIMIT,
                beta=EXC_BETA,
                steps_per_bit=EXC_STEPS_PER_BIT,
                active_channels=ACTIVE_CHANNELS,
                seed=42
            )
            
            x0 = torch.zeros(plant.state_dim)
            x0[6] = 1.0  # quaternion w = 1
            
            plant_wrench_train, output_data_train = closed_loop(
                x0, wrench_excitation_train
            )
            
            # Generate validation data
            print("Generating validation data...")
            wrench_excitation_val = generate_wrench_excitation(
                num_signals=VAL_SIZE,
                horizon=HORIZON,
                mode=EXC_MODE,
                torque_std=EXC_TORQUE_STD,
                thrust_std=EXC_THRUST_STD,
                torque_limit=EXC_TORQUE_LIMIT,
                thrust_limit=EXC_THRUST_LIMIT,
                beta=EXC_BETA,
                steps_per_bit=EXC_STEPS_PER_BIT,
                active_channels=ACTIVE_CHANNELS,
                seed=43
            )
            
            plant_wrench_val, output_data_val = closed_loop(
                x0, wrench_excitation_val
            )
            
            # Visualize training data
            if SHOW_DETAILED_PLOTS:
                print("\n--- Visualizing Training Data ---")
                save_path = os.path.join(param_folder, "training_data.png") if SAVE_INDIVIDUAL_PLOTS else None
                plot_training_data(wrench_excitation_train, plant_wrench_train, 
                                 output_data_train, save_path)
            
            # ====================================================================
            # 2b. Compute Normalization Statistics
            # ====================================================================
            print("Computing normalization statistics...")
            norm_stats = compute_normalization_stats(plant_wrench_train, output_data_train)
            print(f"  Excitation mean: {norm_stats['exc_mean']}")
            print(f"  Excitation std: {norm_stats['exc_std']}")
            print(f"  Output mean (first 6): {norm_stats['y_mean'][:6]}")
            print(f"  Output std (first 6): {norm_stats['y_std'][:6]}")
            
            # ====================================================================
            # 3. Train Baseline Model
            # ====================================================================
            print("\n--- Training Baseline Model (Random Initialization) ---")
            model_baseline = ContractiveREN(
                input_dim=plant.input_dim,
                output_dim=plant.output_dim,
                state_dim=N_XI,
                dim_nl=DIM_NL,
                initialization_std=INITIALIZATION_STD
            ).to(DEVICE)
            
            train_losses_baseline, val_losses_baseline = train_model(
                model_baseline,
                (plant_wrench_train, output_data_train),
                (plant_wrench_val, output_data_val),
                x0,
                norm_stats,
                EPOCHS,
                LEARNING_RATE,
                BATCH_SIZE,
                DEVICE
            )
            
            # ====================================================================
            # 4. Train MAML Model
            # ====================================================================
            print("\n--- Training MAML Model (Pre-trained Initialization) ---")
            model_maml = ContractiveREN(
                input_dim=plant.input_dim,
                output_dim=plant.output_dim,
                state_dim=N_XI,
                dim_nl=DIM_NL,
                initialization_std=INITIALIZATION_STD
            ).to(DEVICE)
            
            model_maml.load_state_dict(maml_state_dict)
            
            train_losses_maml, val_losses_maml = train_model(
                model_maml,
                (plant_wrench_train, output_data_train),
                (plant_wrench_val, output_data_val),
                x0,
                norm_stats,
                EPOCHS,
                LEARNING_RATE,
                BATCH_SIZE,
                DEVICE
            )
            
            # Visualize loss curves
            if SHOW_DETAILED_PLOTS:
                print("\n--- Visualizing Training Curves ---")
                save_path = os.path.join(param_folder, "loss_curves.png") if SAVE_INDIVIDUAL_PLOTS else None
                plot_loss_curves(train_losses_baseline, val_losses_baseline,
                               train_losses_maml, val_losses_maml, save_path)
            
            # ====================================================================
            # 5. Evaluate on Multiple Test Seeds
            # ====================================================================
            print(f"\n--- Evaluating on {NUM_EVALUATION_SEEDS} test datasets ---")
            
            mse_values_baseline = []
            r2_values_baseline = []
            mse_values_maml = []
            r2_values_maml = []
            
            # Store all test predictions for visualization
            all_y_true = []
            all_y_baseline = []
            all_y_maml = []
            
            model_baseline.eval()
            model_maml.eval()
            
            # Normalized x0 for evaluation
            x0_normalized = normalize_tensor(x0.unsqueeze(0).unsqueeze(0), 
                                             norm_stats['y_mean'], 
                                             norm_stats['y_std']).squeeze(0).squeeze(0).to(DEVICE)
            
            for seed_i in range(NUM_EVALUATION_SEEDS):
                # Generate test data
                wrench_excitation_test = generate_wrench_excitation(
                    num_signals=TEST_SIZE,
                    horizon=HORIZON,
                    mode=EXC_MODE,
                    torque_std=EXC_TORQUE_STD,
                    thrust_std=EXC_THRUST_STD,
                    torque_limit=EXC_TORQUE_LIMIT,
                    thrust_limit=EXC_THRUST_LIMIT,
                    beta=EXC_BETA,
                    steps_per_bit=EXC_STEPS_PER_BIT,
                    active_channels=ACTIVE_CHANNELS,
                    seed=seed_i
                )
                
                plant_wrench_test, output_data_test = closed_loop(
                    x0, wrench_excitation_test
                )
                
                # Predictions with normalization
                with torch.no_grad():
                    # Normalize inputs
                    plant_wrench_test_norm = normalize_tensor(plant_wrench_test.to(DEVICE), 
                                                              norm_stats['exc_mean'], 
                                                              norm_stats['exc_std'])
                    
                    # Model predictions in normalized space
                    y_hat_baseline_norm = model_baseline(x0_normalized, plant_wrench_test_norm)
                    y_hat_maml_norm = model_maml(x0_normalized, plant_wrench_test_norm)
                    
                    # Denormalize predictions back to physical space
                    y_hat_baseline = denormalize_tensor(y_hat_baseline_norm, 
                                                       norm_stats['y_mean'], 
                                                       norm_stats['y_std']).cpu()
                    y_hat_maml = denormalize_tensor(y_hat_maml_norm, 
                                                   norm_stats['y_mean'], 
                                                   norm_stats['y_std']).cpu()
                
                # Convert to numpy
                y_true_np = output_data_test.numpy()
                y_hat_baseline_np = y_hat_baseline.numpy()
                y_hat_maml_np = y_hat_maml.numpy()
                
                # Store for visualization (first 20 datasets)
                if seed_i < 20:
                    all_y_true.append(y_true_np)
                    all_y_baseline.append(y_hat_baseline_np)
                    all_y_maml.append(y_hat_maml_np)
                
                # Compute metrics (position + velocity: indices 0-5)
                mse_baseline, r2_baseline = compute_mse_r2(
                    y_true_np, y_hat_baseline_np, indices=list(range(6))
                )
                mse_maml, r2_maml = compute_mse_r2(
                    y_true_np, y_hat_maml_np, indices=list(range(6))
                )
                
                mse_values_baseline.append(mse_baseline)
                r2_values_baseline.append(r2_baseline)
                mse_values_maml.append(mse_maml)
                r2_values_maml.append(r2_maml)
                
                if (seed_i + 1) % 10 == 0:
                    print(f"  Processed {seed_i + 1}/{NUM_EVALUATION_SEEDS} test datasets")
            
            # Convert lists to arrays for visualization
            all_y_true = np.concatenate(all_y_true, axis=0)
            all_y_baseline = np.concatenate(all_y_baseline, axis=0)
            all_y_maml = np.concatenate(all_y_maml, axis=0)
            
            # Visualize test trajectories
            if SHOW_DETAILED_PLOTS:
                print("\n--- Visualizing Test Trajectories ---")
                save_path = os.path.join(param_folder, "trajectory_comparison.png") if SAVE_INDIVIDUAL_PLOTS else None
                plot_trajectory_comparison(all_y_true, all_y_baseline, all_y_maml, save_path)
            
            # Visualize prediction errors
            if SHOW_DETAILED_PLOTS:
                print("\n--- Visualizing Prediction Errors ---")
                save_path = os.path.join(param_folder, "error_analysis.png") if SAVE_INDIVIDUAL_PLOTS else None
                plot_error_analysis(all_y_true, all_y_baseline, all_y_maml, save_path)
            
            # Visualize MSE and R² distributions
            if SHOW_DETAILED_PLOTS:
                print("\n--- Visualizing MSE and R² Distributions ---")
                save_path = os.path.join(param_folder, "mse_r2_distributions.png") if SAVE_INDIVIDUAL_PLOTS else None
                plot_mse_r2_distributions(mse_values_baseline, mse_values_maml,
                                         r2_values_baseline, r2_values_maml, save_path)
            
            # ====================================================================
            # 6. Store Results
            # ====================================================================
            baseline_mse_mean, baseline_mse_ci = calculate_ci(mse_values_baseline)
            baseline_r2_mean, baseline_r2_ci = calculate_ci(r2_values_baseline)
            maml_mse_mean, maml_mse_ci = calculate_ci(mse_values_maml)
            maml_r2_mean, maml_r2_ci = calculate_ci(r2_values_maml)
            
            mse_improvement = ((baseline_mse_mean - maml_mse_mean) / baseline_mse_mean) * 100
            
            results['baseline_mse_mean'].append(baseline_mse_mean)
            results['baseline_mse_ci'].append(baseline_mse_ci)
            results['baseline_r2_mean'].append(baseline_r2_mean)
            results['baseline_r2_ci'].append(baseline_r2_ci)
            results['maml_mse_mean'].append(maml_mse_mean)
            results['maml_mse_ci'].append(maml_mse_ci)
            results['maml_r2_mean'].append(maml_r2_mean)
            results['maml_r2_ci'].append(maml_r2_ci)
            results['mse_improvement_percent'].append(mse_improvement)
            
            print(f"\n✓ Baseline MSE: {baseline_mse_mean:.6f} ± {baseline_mse_ci:.6f}")
            print(f"✓ MAML MSE: {maml_mse_mean:.6f} ± {maml_mse_ci:.6f}")
            print(f"✓ MSE Improvement: {mse_improvement:.2f}%")
            print(f"✓ Baseline R²: {baseline_r2_mean:.6f} ± {baseline_r2_ci:.6f}")
            print(f"✓ MAML R²: {maml_r2_mean:.6f} ± {maml_r2_ci:.6f}")
            
            print(f"\nCompleted iteration {iteration_count}/{total_iterations}")
    
    # Restore original mass
    cf2x['m'] = cf2x_original_mass
    
    return results


# ============================================================================
# Visualization
# ============================================================================

def visualize_results(results, save_folder):
    """Generate comprehensive 2D heatmap visualization of grid search results"""
    
    results_df = pd.DataFrame(results)
    
    # Save to CSV
    csv_path = os.path.join(save_folder, 'grid_search_results_mass_armlength.csv')
    results_df.to_csv(csv_path, index=False)
    print(f"\n✓ Results saved to: {csv_path}")
    
    # Reshape data for heatmaps
    mass_unique = np.unique(results_df['mass'].values)
    arm_unique = np.unique(results_df['arm_length'].values)
    
    # Create 2D matrices for heatmaps
    baseline_mse_2d = results_df.pivot(index='arm_length', columns='mass', values='baseline_mse_mean').values
    maml_mse_2d = results_df.pivot(index='arm_length', columns='mass', values='maml_mse_mean').values
    baseline_r2_2d = results_df.pivot(index='arm_length', columns='mass', values='baseline_r2_mean').values
    maml_r2_2d = results_df.pivot(index='arm_length', columns='mass', values='maml_r2_mean').values
    improvement_2d = results_df.pivot(index='arm_length', columns='mass', values='mse_improvement_percent').values
    
    # Create 2x3 figure for heatmaps
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # Plot 1: Baseline MSE Heatmap
    ax = axes[0, 0]
    im1 = ax.imshow(baseline_mse_2d, aspect='auto', cmap='viridis', origin='lower')
    ax.set_xticks(np.arange(len(mass_unique)))
    ax.set_yticks(np.arange(len(arm_unique)))
    ax.set_xticklabels([f'{m:.4f}' for m in mass_unique], rotation=45)
    ax.set_yticklabels([f'{a:.4f}' for a in arm_unique])
    ax.set_xlabel('Mass (kg)', fontsize=12)
    ax.set_ylabel('Arm Length (m)', fontsize=12)
    ax.set_title('Baseline MSE', fontsize=14, fontweight='bold')
    plt.colorbar(im1, ax=ax, label='MSE')
    
    # Plot 2: MAML MSE Heatmap
    ax = axes[0, 1]
    im2 = ax.imshow(maml_mse_2d, aspect='auto', cmap='viridis', origin='lower')
    ax.set_xticks(np.arange(len(mass_unique)))
    ax.set_yticks(np.arange(len(arm_unique)))
    ax.set_xticklabels([f'{m:.4f}' for m in mass_unique], rotation=45)
    ax.set_yticklabels([f'{a:.4f}' for a in arm_unique])
    ax.set_xlabel('Mass (kg)', fontsize=12)
    ax.set_ylabel('Arm Length (m)', fontsize=12)
    ax.set_title('MAML MSE', fontsize=14, fontweight='bold')
    plt.colorbar(im2, ax=ax, label='MSE')
    
    # Plot 3: MSE Improvement Heatmap
    ax = axes[0, 2]
    im3 = ax.imshow(improvement_2d, aspect='auto', cmap='RdYlGn', origin='lower')
    ax.set_xticks(np.arange(len(mass_unique)))
    ax.set_yticks(np.arange(len(arm_unique)))
    ax.set_xticklabels([f'{m:.4f}' for m in mass_unique], rotation=45)
    ax.set_yticklabels([f'{a:.4f}' for a in arm_unique])
    ax.set_xlabel('Mass (kg)', fontsize=12)
    ax.set_ylabel('Arm Length (m)', fontsize=12)
    ax.set_title('MSE Improvement (%)', fontsize=14, fontweight='bold')
    plt.colorbar(im3, ax=ax, label='Improvement (%)')
    
    # Plot 4: Baseline R² Heatmap
    ax = axes[1, 0]
    im4 = ax.imshow(baseline_r2_2d, aspect='auto', cmap='plasma', origin='lower')
    ax.set_xticks(np.arange(len(mass_unique)))
    ax.set_yticks(np.arange(len(arm_unique)))
    ax.set_xticklabels([f'{m:.4f}' for m in mass_unique], rotation=45)
    ax.set_yticklabels([f'{a:.4f}' for a in arm_unique])
    ax.set_xlabel('Mass (kg)', fontsize=12)
    ax.set_ylabel('Arm Length (m)', fontsize=12)
    ax.set_title('Baseline R²', fontsize=14, fontweight='bold')
    plt.colorbar(im4, ax=ax, label='R²')
    
    # Plot 5: MAML R² Heatmap
    ax = axes[1, 1]
    im5 = ax.imshow(maml_r2_2d, aspect='auto', cmap='plasma', origin='lower')
    ax.set_xticks(np.arange(len(mass_unique)))
    ax.set_yticks(np.arange(len(arm_unique)))
    ax.set_xticklabels([f'{m:.4f}' for m in mass_unique], rotation=45)
    ax.set_yticklabels([f'{a:.4f}' for a in arm_unique])
    ax.set_xlabel('Mass (kg)', fontsize=12)
    ax.set_ylabel('Arm Length (m)', fontsize=12)
    ax.set_title('MAML R²', fontsize=14, fontweight='bold')
    plt.colorbar(im5, ax=ax, label='R²')
    
    # Plot 6: Summary Statistics
    ax = axes[1, 2]
    ax.axis('off')
    
    # Calculate summary statistics
    summary_text = [
        "2D Grid Search Summary\n" + "="*40,
        f"Mass range: [{mass_unique.min():.4f}, {mass_unique.max():.4f}] kg",
        f"Arm length range: [{arm_unique.min():.4f}, {arm_unique.max():.4f}] m",
        f"Total combinations: {len(results_df)}",
        "",
        "Baseline MSE Statistics:",
        f"  Mean: {results_df['baseline_mse_mean'].mean():.6f}",
        f"  Min:  {results_df['baseline_mse_mean'].min():.6f}",
        f"  Max:  {results_df['baseline_mse_mean'].max():.6f}",
        "",
        "MAML MSE Statistics:",
        f"  Mean: {results_df['maml_mse_mean'].mean():.6f}",
        f"  Min:  {results_df['maml_mse_mean'].min():.6f}",
        f"  Max:  {results_df['maml_mse_mean'].max():.6f}",
        "",
        "Improvement Statistics:",
        f"  Mean: {results_df['mse_improvement_percent'].mean():.2f}%",
        f"  Min:  {results_df['mse_improvement_percent'].min():.2f}%",
        f"  Max:  {results_df['mse_improvement_percent'].max():.2f}%",
        "",
        "Best MAML Performance:",
    ]
    
    best_idx = results_df['maml_mse_mean'].idxmin()
    summary_text.append(f"  Mass: {results_df.loc[best_idx, 'mass']:.4f} kg")
    summary_text.append(f"  Arm:  {results_df.loc[best_idx, 'arm_length']:.4f} m")
    summary_text.append(f"  MSE:  {results_df.loc[best_idx, 'maml_mse_mean']:.6f}")
    
    ax.text(0.1, 0.95, '\n'.join(summary_text), transform=ax.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    fig.suptitle('2D Grid Search Results: Mass × Arm Length Parameter Variation', 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Save figure
    plot_path = os.path.join(save_folder, 'grid_search_results_2d_heatmaps.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Heatmap plot saved to: {plot_path}")
    plt.show()
    
    # Print summary
    print(f"\n{'='*80}")
    print("2D GRID SEARCH SUMMARY")
    print(f"{'='*80}")
    print(results_df.to_string(index=False, max_rows=20))
    print(f"{'='*80}")


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("2D GRID SEARCH: Mass × Arm Length Parameter Variation")
    print("="*80)
    print(f"Mass range: {MASS_VALUES[0]:.4f} to {MASS_VALUES[-1]:.4f} kg")
    print(f"Number of mass values: {len(MASS_VALUES)}")
    print(f"Arm length range: {ARM_LENGTH_VALUES[0]:.4f} to {ARM_LENGTH_VALUES[-1]:.4f} m")
    print(f"Number of arm_length values: {len(ARM_LENGTH_VALUES)}")
    print(f"Total parameter combinations: {len(MASS_VALUES) * len(ARM_LENGTH_VALUES)}")
    print(f"Evaluations per combination: {NUM_EVALUATION_SEEDS} test datasets")
    print(f"Total experiments: {len(MASS_VALUES) * len(ARM_LENGTH_VALUES) * NUM_EVALUATION_SEEDS}")
    print(f"\nVisualization Settings:")
    print(f"  Show detailed plots: {SHOW_DETAILED_PLOTS}")
    print(f"  Save individual plots: {SAVE_INDIVIDUAL_PLOTS}")
    print(f"\nOutput folder: {SAVE_FOLDER}")
    print("="*80)
    
    start_time = time.time()
    
    # Run 2D grid search
    results = run_grid_search()
    
    # Visualize results
    visualize_results(results, SAVE_FOLDER)
    
    elapsed_time = time.time() - start_time
    print(f"\n✓ 2D grid search completed in {elapsed_time/60:.2f} minutes")
    print(f"✓ Results saved to: {SAVE_FOLDER}")
