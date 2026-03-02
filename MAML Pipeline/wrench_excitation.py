import random
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from models_1_wrench import ClosedLoopSystem, DroneControllerK, DronePlant


def _compute_stats_shape(tensor: torch.Tensor, feature_dim: int) -> Tuple[int, ...]:
    return (1,) * (tensor.dim() - 1) + (feature_dim,)


def compute_normalization_stats(
    excitation: torch.Tensor, output: torch.Tensor
) -> Dict[str, torch.Tensor]:
    eps = 1e-9
    exc_mean = excitation.mean(dim=(0, 1))
    exc_std = excitation.std(dim=(0, 1)) + eps
    # exc_std[exc_std < eps] = 1.0

    pos_mean = output[:, :, 0:3].mean(dim=(0, 1))
    pos_std = output[:, :, 0:3].std(dim=(0, 1)) + eps
    # pos_std[pos_std < eps] = 1.0

    vel_mean = output[:, :, 3:6].mean(dim=(0, 1))
    vel_std = output[:, :, 3:6].std(dim=(0, 1)) + eps
    # vel_std[vel_std < eps] = 1.0

    # Do not normalize quaternion and angular velocity
    # quat_mean = torch.zeros(4, dtype=output.dtype)
    # quat_std = torch.ones(4, dtype=output.dtype)
    # omega_mean = torch.zeros(3, dtype=output.dtype)
    # omega_std = torch.ones(3, dtype=output.dtype)

    quat_mean = output[:, :, 6:10].mean(dim = (0,1))
    quat_std = output[:, :, 6:10].std(dim = (0, 1)) + eps
    omega_mean = output[:, :, 10:13].mean(dim = (0, 1))
    omega_std = output[:, :, 10:13].std(dim = (0, 1)) + eps

    y_mean = torch.cat([pos_mean, vel_mean, quat_mean, omega_mean])
    y_std = torch.cat([pos_std, vel_std, quat_std, omega_std])

    return {
        "exc_mean": exc_mean,
        "exc_std": exc_std,
        "y_mean": y_mean,
        "y_std": y_std,
    }


def _normalize_tensor(batch: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    target_shape = _compute_stats_shape(batch, mean.shape[-1])
    mean_view = mean.view(target_shape).to(batch.device)
    std_view = std.view(target_shape).to(batch.device)
    return (batch - mean_view) / std_view


def normalize_excitation_tensor(batch: torch.Tensor, stats: Dict[str, torch.Tensor]) -> torch.Tensor:
    return _normalize_tensor(batch, stats["exc_mean"], stats["exc_std"])


def normalize_output_tensor(batch: torch.Tensor, stats: Dict[str, torch.Tensor]) -> torch.Tensor:
    return _normalize_tensor(batch, stats["y_mean"], stats["y_std"])


def set_global_seeds(seed: Optional[int]) -> None:
    """Utility to make excitation generation deterministic when desired."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_wrench_excitation(
    num_signals: int,
    horizon: int,
    mode: str = "gaussian",
    torque_std: Sequence[float] = (3e-4, 3e-4, 3e-4),
    thrust_std: float = 0.05,
    torque_limit: Sequence[float] = (3e-3, 3e-3, 2.6e-3),
    thrust_limit: float = 0.2,
    beta: float = 0.05,
    steps_per_bit: int = 10,
    active_channels: Tuple[bool, bool, bool, bool] = (True, True, True, True),
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate body-wrench excitations [tau_x, tau_y, tau_z, thrust].

    Args mirror the notebook helper so Strategy-3 scripts can import this module.
    """
    set_global_seeds(seed)

    if len(active_channels) != 4:
        raise ValueError(f"active_channels must have length 4, got {len(active_channels)}")
    if not any(active_channels):
        raise ValueError("At least one channel must be active")

    torque_std_t = torch.tensor(torque_std, dtype=torch.float32)
    torque_limit_t = torch.tensor(torque_limit, dtype=torch.float32)
    thrust_std_t = torch.tensor([thrust_std], dtype=torch.float32)
    thrust_limit_t = torch.tensor([thrust_limit], dtype=torch.float32)

    stds = torch.cat([torque_std_t, thrust_std_t])
    limits = torch.cat([torque_limit_t, thrust_limit_t])

    def _mask_inactive(x: torch.Tensor) -> torch.Tensor:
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
        torque_std_np = torque_std_t.numpy()
        torque_lim_np = torque_limit_t.numpy()
        thrust_std_np = thrust_std_t.numpy()[0]
        thrust_lim_np = thrust_limit_t.numpy()[0]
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


class DroneWrenchExcitationDataset(Dataset):
    """
    Wraps ClosedLoopSystem to generate Strategy-3 training pairs.
    Returns (excitation, output) tensors per trajectory.
    """

    def __init__(
        self,
        excitation_data: torch.Tensor,
        closed_loop_system: ClosedLoopSystem,
        x0: torch.Tensor,
        output_noise_std: float = 0.0,
        disturbance: Optional[torch.Tensor] = None,
        use_normalization: bool = True,   # ← 新增参数
        global_stats: Optional[Dict[str, torch.Tensor]] = None,  # ← 为后面全局norm预留
    ):
        self.excitation_data = excitation_data.float()
        self.closed_loop_system = closed_loop_system
        self.output_noise_std = output_noise_std
        self.disturbance = None if disturbance is None else disturbance.float()
        if self.disturbance is not None and self.disturbance.shape != self.excitation_data.shape:
            raise ValueError("disturbance must match excitation_data shape")

        self.x0_template = x0.view(1, 1, -1).float()
        batch_x0 = self.x0_template.expand(self.excitation_data.shape[0], 1, -1).clone()
        plant_inputs, outputs = self.closed_loop_system(
            batch_x0,
            self.excitation_data,
            u_ext_index=None,
            output_noise_std=output_noise_std,
            treat_u_ext_as_reference=False,
            disturbance=self.disturbance,
        )

        self.plant_input_data = plant_inputs.detach()
        self.output_data = outputs.detach()

        if use_normalization:
            # 如果传入了 global_stats 就用全局统计，否则按当前 task 重新算
            if global_stats is None:
                self.normalization_stats = compute_normalization_stats(self.excitation_data, self.output_data)
            else:
                self.normalization_stats = global_stats

            self.normalized_excitation_data = normalize_excitation_tensor(
                self.excitation_data, self.normalization_stats
            )
            self.normalized_output_data = normalize_output_tensor(self.output_data, self.normalization_stats)
            self.normalized_x0 = normalize_output_tensor(self.x0_template.clone(), self.normalization_stats)
        else:
            # 完全关闭 normalization：直接使用原始数据
            self.normalization_stats = None
            self.normalized_excitation_data = self.excitation_data
            self.normalized_output_data = self.output_data
            self.normalized_x0 = self.x0_template.clone()

    #     self.normalization_stats = compute_normalization_stats(self.excitation_data, self.output_data)
    #     self.normalized_excitation_data = normalize_excitation_tensor(
    #         self.excitation_data, self.normalization_stats
    #     )
    #     self.normalized_output_data = normalize_output_tensor(self.output_data, self.normalization_stats)
    #     self.normalized_x0 = normalize_output_tensor(self.x0_template.clone(), self.normalization_stats)

    def __len__(self) -> int:
        return self.excitation_data.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        excitation = self.normalized_excitation_data[idx, :, :]
        output = self.normalized_output_data[idx, :, :]
        return excitation, output


@dataclass
class TaskPlantConfig:
    """Lightweight container for plant/controller instances."""

    plant: DronePlant
    controller: DroneControllerK
    closed_loop: ClosedLoopSystem
