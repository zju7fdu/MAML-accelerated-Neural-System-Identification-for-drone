from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import higher
import torch
from torch.utils.data import DataLoader, random_split

from contractive_REN import ContractiveREN
from models_1_wrench import ClosedLoopSystem, DroneControllerK, DronePlant
from wrench_excitation import (
    DroneWrenchExcitationDataset,
    TaskPlantConfig,
    generate_wrench_excitation,
)


@dataclass
class TaskParameterRanges:
    """Parameter ranges used by DroneTaskSampler."""

    mass: Tuple[float, float] = (0.015, 0.026)
    arm: Tuple[float, float] = (0.0397, 0.0397)
    # thrust_ratio: Tuple[float, float] = (1.6, 2.2)
    # drag_xy: Tuple[float, float] = (5e-7, 1.5e-6)
    # drag_z: Tuple[float, float] = (6e-7, 1.6e-6)
    # ground_coeff: Tuple[float, float] = (0.5, 1.5)
    # pid_scale: Tuple[float, float] = (1, 1)
    thrust_ratio: Tuple[float, float] = (2.25 ,  2.25 )
    drag_xy: Tuple[float, float] = (9.1785e-7, 9.1785e-7)
    drag_z: Tuple[float, float] = (10.311e-7, 10.311e-7)
    ground_coeff: Tuple[float, float] = (11.36859, 11.36859)
    pid_scale: Tuple[float, float] = (1.0, 1.0)


class DroneTaskSampler:
    """
    Samples cf2x parameter variations and builds plant/controller objects.
    """

    def __init__(
        self,
        ranges: TaskParameterRanges,
        dt: float = 0.02,
        device: Optional[torch.device] = None,
    ):
        self.ranges = ranges
        self.dt = dt
        self.device = device or torch.device("cpu")

    def sample(self, seed: Optional[int] = None) -> TaskPlantConfig:
        if seed is not None:
            torch.manual_seed(seed)

        def _uniform(low_high: Tuple[float, float]) -> float:
            low, high = low_high
            return float(low + (high - low) * torch.rand(1).item())

        mass = _uniform(self.ranges.mass)
        arm_length = _uniform(self.ranges.arm)
        thrust_ratio = _uniform(self.ranges.thrust_ratio)
        drag_xy = _uniform(self.ranges.drag_xy)
        drag_z = _uniform(self.ranges.drag_z)
        ground_coeff = _uniform(self.ranges.ground_coeff)
        pid_scale = _uniform(self.ranges.pid_scale)

        plant = DronePlant(
            dt=self.dt,
            use_urdf=False,
            mass=mass,
            arm_length=arm_length,
            thrust2weight_ratio=thrust_ratio,
            drag_coeff_xy=drag_xy,
            drag_coeff_z=drag_z,
            gnd_eff_coeff=ground_coeff,
        )

        controller = DroneControllerK(
            use_urdf=True,
            # control_timestep=0.02,
            # m=mass,
            # thrust2weight_ratio=thrust_ratio,
            # KF=plant.KF,
            # P_FOR=tuple(pid_scale * g for g in controller_gain_tuple("P_FOR")),
            # I_FOR=tuple(pid_scale * g for g in controller_gain_tuple("I_FOR")),
            # D_FOR=tuple(pid_scale * g for g in controller_gain_tuple("D_FOR")),
            # P_TOR=tuple(pid_scale * g for g in controller_gain_tuple("P_TOR")),
            # I_TOR=tuple(pid_scale * g for g in controller_gain_tuple("I_TOR")),
            # D_TOR=tuple(pid_scale * g for g in controller_gain_tuple("D_TOR")),
            p_d=(1.0, 1.0, 1.0),  # 设置目标点为 (1, 1, 1)
        )

        closed_loop = ClosedLoopSystem(plant, controller)
        return TaskPlantConfig(plant=plant, controller=controller, closed_loop=closed_loop)


def controller_gain_tuple(attr: str) -> Tuple[float, float, float]:
    """Helper to read default gains by instantiating a reference controller once."""
    reference = DroneControllerK(use_urdf=True)
    tensor = getattr(reference, attr)
    return tuple(float(x) for x in tensor.view(-1))  # type: ignore


def collect_task_data(
    task: TaskPlantConfig,
    x0: torch.Tensor,
    num_traj: int,
    horizon: int,
    batch_size: int,
    excitation_kwargs: Optional[Dict] = None,
    support_frac: float = 0.5,
) -> TaskDataLoaders:
    """
    Generate Strategy-3 data for a task and split into support/query loaders.
    """
    excitation_kwargs = excitation_kwargs or {}
    excitation = generate_wrench_excitation(num_traj, horizon, **excitation_kwargs)
    dataset = DroneWrenchExcitationDataset(
        excitation_data=excitation,
        closed_loop_system=task.closed_loop,
        x0=x0,
        output_noise_std=0.0,
        disturbance=None,
        use_normalization=False,      # ← 关键行
        global_stats=None,           # 可以不写，保持默认
    )

    support_size = int(len(dataset) * support_frac)
    query_size = len(dataset) - support_size
    support_dataset, query_dataset = random_split(dataset, [support_size, query_size])

    support_loader = DataLoader(support_dataset, batch_size=batch_size, shuffle=True)
    query_loader = DataLoader(query_dataset, batch_size=batch_size, shuffle=True)
    x0_tensor = dataset.normalized_x0.clone().float()
    return TaskDataLoaders(support=support_loader, query=query_loader, x0=x0_tensor)


class MAMLMetaLearner:
    """MAML training loop for Contractive REN-based Strategy-3 surrogates."""

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        output_dim: int,
        n_xi: int = 13,
        dim_nl: int = 13,
        inner_steps: int = 5,
        inner_lr: float = 1e-3,
        meta_lr: float = 5e-4,
        first_order: bool = False,
        grad_clip: float = 0.0,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cpu")
        self.state_dim = state_dim
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_xi = n_xi
        self.dim_nl = dim_nl
        self.inner_steps = inner_steps
        self.inner_lr = inner_lr
        self.meta_lr = meta_lr
        self.first_order = first_order
        self.grad_clip = grad_clip

        self.base_model = ContractiveREN(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            state_dim=self.n_xi,
            dim_nl=self.dim_nl,
            initialization_std=0.02,
        ).to(self.device)
        # Track parameters separately so we can reinitialize inner optimizers
        self.meta_optimizer = torch.optim.Adam(self.base_model.parameters(), lr=self.meta_lr)
        self.base_params = list(self.base_model.parameters())

    def _loader_loss(self, model: ContractiveREN, loader: DataLoader, x0: torch.Tensor) -> torch.Tensor:
        losses: List[torch.Tensor] = []
        x0_device = x0.to(self.device)
        for excitation, target in loader:
            excitation = excitation.to(self.device)
            target = target[:, :, : self.output_dim].to(self.device)
            batch_size = excitation.shape[0]
            x0_batch = x0_device.expand(batch_size, -1, -1)
            pred = model.run(x0_batch, excitation)
            losses.append(position_velocity_loss(pred, target))
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=self.device)

    def meta_train(
        self,
        tasks: Sequence[TaskDataLoaders],
        epochs: int = 10,
        task_batch_size: int = 1,
    ) -> List[float]:
        history: List[float] = []
        for _ in range(epochs):
            epoch_loss = 0.0
            batches = 0
            for idx in range(0, len(tasks), task_batch_size):
                task_batch = tasks[idx : idx + task_batch_size]
                self.meta_optimizer.zero_grad()
                for task in task_batch:
                    # create per-task inner optimizer operating on a cloned parameter set
                    inner_opt = torch.optim.SGD(self.base_model.parameters(), lr=self.inner_lr)
                    with higher.innerloop_ctx(
                        self.base_model,
                        inner_opt,
                        copy_initial_weights=True,
                        track_higher_grads=not self.first_order,
                    ) as (fmodel, diffopt):
                        for _ in range(self.inner_steps):
                            support_loss = self._loader_loss(fmodel, task.support, task.x0)
                            diffopt.step(support_loss)
                        query_loss = self._loader_loss(fmodel, task.query, task.x0)
                        
                        # 🔧 关键修复：使用 torch.autograd.grad 手动计算梯度
                        # 必须在 with 上下文内，并使用 fmodel.parameters(time=0)
                        grads = torch.autograd.grad(
                            query_loss / len(task_batch),
                            fmodel.parameters(time=0),
                            allow_unused=True
                        )
                        
                        # 手动累加梯度到 base_model
                        for param, grad in zip(self.base_model.parameters(), grads):
                            if grad is not None:
                                if param.grad is None:
                                    param.grad = grad
                                else:
                                    param.grad += grad
                        
                        epoch_loss += query_loss.item() / len(task_batch)
                
                # 🔧 梯度裁剪
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.base_model.parameters(), self.grad_clip)
                
                self.meta_optimizer.step()
                batches += 1
            history.append(epoch_loss / max(batches, 1))
        return history

    def clone_base_model(self) -> ContractiveREN:
        clone = ContractiveREN(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            state_dim=self.n_xi,
            dim_nl=self.dim_nl,
            initialization_std=0.02,
        ).to(self.device)
        clone.load_state_dict(self.base_model.state_dict())
        return clone

    def loader_loss_value(self, model: ContractiveREN, loader: DataLoader, x0: torch.Tensor) -> float:
        return float(self._loader_loss(model, loader, x0).detach().cpu().item())


def position_velocity_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute MSE on position (0:3) and velocity (3:6) components,
    matching the notebook's Strategy-3 loss.
    """
    pred_p = pred[:, :, 0:3]
    target_p = target[:, :, 0:3]
    mse_p = torch.mean((pred_p - target_p) ** 2)
    pred_v = pred[:, :, 3:6]
    target_v = target[:, :, 3:6]
    mse_v = torch.mean((pred_v - target_v) ** 2)
    target_quat = target[:, :, 6:10]
    pred_quat = pred[:, :, 6:10]
    mse_q = torch.mean((pred_quat - target_quat) ** 2)
    target_omega = target[:, :, 10:13]
    pred_omega = pred[:, :, 10:13]
    mse_w = torch.mean((pred_omega - target_omega) ** 2)

    idx = torch.tensor([2, 5])
    pred_zv   = pred.index_select(dim=2, index=idx.to(pred.device))
    target_zv = target.index_select(dim=2, index=idx.to(target.device))
    mse_zv = torch.mean((pred_zv - target_zv) ** 2)
    # return mse_zv
    return mse_p + mse_v + 0.1 * mse_q + 0.1 * mse_w
    
@dataclass
class TaskDataLoaders:
    support: DataLoader
    query: DataLoader
    x0: torch.Tensor  # Normalized initial state
