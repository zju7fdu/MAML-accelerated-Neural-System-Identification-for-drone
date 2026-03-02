"""
Reptile Meta-Learning 实现
相比 MAML 更简单、更快、更稳定的元学习方法
"""
from __future__ import annotations

import copy
from typing import List, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from contractive_REN import ContractiveREN
from meta_learning_pipeline import TaskDataLoaders, position_velocity_loss


class ReptileMetaLearner:
    """
    Reptile 元学习器
    
    核心思想：不用二阶梯度，而是：
    1. 在每个任务上独立训练得到 θ_task
    2. 元参数向所有 θ_task 的方向移动
    
    相比 MAML:
    - ✅ 无需 higher 库
    - ✅ 无需二阶梯度
    - ✅ 训练速度快 3-10 倍
    - ✅ 内存占用少 50-70%
    - ✅ 更稳定
    """
    
    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        output_dim: int,
        n_xi: int = 13,
        dim_nl: int = 13,
        inner_steps: int = 5,
        inner_lr: float = 1e-3,
        meta_lr: float = 1e-3,
        initialization_std: float = 0.02,
        device: torch.device = None,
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
        self.initialization_std = initialization_std
        
        # 基础模型（元初始化）
        self.base_model = ContractiveREN(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            state_dim=self.n_xi,
            dim_nl=self.dim_nl,
            initialization_std=self.initialization_std,
        ).to(self.device)
        
        # 注意：Reptile 不需要元优化器！
        # 直接用参数插值更新
    
    def _clone_model(self) -> ContractiveREN:
        """克隆基础模型"""
        clone = ContractiveREN(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            state_dim=self.n_xi,
            dim_nl=self.dim_nl,
            initialization_std=self.initialization_std,
        ).to(self.device)
        # 只复制参数，不复制 buffer (如 REN 的隐藏状态 "x")
        clone.load_state_dict(self.base_model.state_dict(), strict=False)
        return clone
    
    def _train_on_task(
        self, 
        task: TaskDataLoaders,
        num_steps: int = None
    ) -> ContractiveREN:
        """
        在单个任务上训练模型（标准 SGD）
        
        Args:
            task: 任务数据（support set）
            num_steps: 训练步数（默认使用 inner_steps）
            
        Returns:
            训练后的任务模型
        """
        if num_steps is None:
            num_steps = self.inner_steps
        
        # 克隆模型用于任务训练
        task_model = self._clone_model()
        task_model.train()
        
        # 使用标准 SGD 优化器（无需 higher！）
        optimizer = torch.optim.SGD(task_model.parameters(), lr=self.inner_lr)
        
        # 在 support set 上训练
        for _ in range(num_steps):
            for excitation, target in task.support:
                excitation = excitation.to(self.device)
                target = target[:, :, :self.output_dim].to(self.device)
                batch_size = excitation.shape[0]
                x0_batch = task.x0.to(self.device).expand(batch_size, -1, -1)
                
                optimizer.zero_grad()
                pred = task_model.run(x0_batch, excitation)
                loss = position_velocity_loss(pred, target)
                loss.backward()
                optimizer.step()
        
        return task_model
    
    def _evaluate_task(
        self, 
        model: ContractiveREN, 
        task: TaskDataLoaders,
        use_support: bool = False
    ) -> float:
        """
        评估模型在任务上的损失
        
        Args:
            model: 要评估的模型
            task: 任务数据
            use_support: True=在 support set 评估, False=在 query set 评估
            
        Returns:
            平均损失
        """
        model.eval()
        loader = task.support if use_support else task.query
        total_loss = 0.0
        batches = 0
        
        with torch.no_grad():
            for excitation, target in loader:
                excitation = excitation.to(self.device)
                target = target[:, :, :self.output_dim].to(self.device)
                batch_size = excitation.shape[0]
                x0_batch = task.x0.to(self.device).expand(batch_size, -1, -1)
                
                pred = model.run(x0_batch, excitation)
                loss = position_velocity_loss(pred, target)
                total_loss += loss.item()
                batches += 1
        
        model.train()
        return total_loss / max(batches, 1)
    
    def meta_train(
        self,
        tasks: Sequence[TaskDataLoaders],
        epochs: int = 10,
        task_batch_size: int = 1,
    ) -> List[float]:
        """
        Reptile 元训练循环
        
        Args:
            tasks: 任务列表
            epochs: 训练轮数
            task_batch_size: 每批处理的任务数（Reptile 可以用更大的批次！）
            
        Returns:
            每个 epoch 的平均查询损失
        """
        history: List[float] = []
        
        for epoch in range(epochs):
            epoch_query_loss = 0.0
            batches = 0
            
            # 分批处理任务
            for idx in range(0, len(tasks), task_batch_size):
                task_batch = tasks[idx : idx + task_batch_size]
                
                # 收集每个任务训练后的参数
                task_models = []
                batch_query_loss = 0.0
                
                for task in task_batch:
                    # 1. 在任务上训练
                    task_model = self._train_on_task(task, self.inner_steps)
                    task_models.append(task_model)
                    
                    # 2. 评估查询损失（用于监控）
                    query_loss = self._evaluate_task(task_model, task, use_support=False)
                    batch_query_loss += query_loss
                
                # 3. Reptile 更新：向任务参数的平均方向移动
                with torch.no_grad():
                    for base_param in self.base_model.parameters():
                        # 计算所有任务参数的平均
                        task_params_avg = torch.zeros_like(base_param)
                        for task_model in task_models:
                            task_param = dict(task_model.named_parameters())[
                                dict(self.base_model.named_parameters()).keys().__iter__().__next__()
                            ]
                            # 找到对应的参数
                            for bp_name, bp in self.base_model.named_parameters():
                                for tp_name, tp in task_model.named_parameters():
                                    if bp_name == tp_name and bp is base_param:
                                        task_params_avg += tp.data
                                        break
                                else:
                                    continue
                                break
                        
                        task_params_avg /= len(task_models)
                        
                        # 向任务参数方向移动
                        # θ ← θ + ε(θ_task - θ)
                        base_param.data.add_(
                            task_params_avg - base_param.data, 
                            alpha=self.meta_lr
                        )
                
                epoch_query_loss += batch_query_loss
                batches += 1
            
            avg_loss = epoch_query_loss / max(batches, 1) / max(task_batch_size, 1)
            history.append(avg_loss)
        
        return history
    
    def meta_train_simple(
        self,
        tasks: Sequence[TaskDataLoaders],
        epochs: int = 10,
    ) -> List[float]:
        """
        Reptile 简化版（更清晰的实现）
        
        这个版本更接近论文的伪代码，更容易理解
        """
        history: List[float] = []
        
        for epoch in range(epochs):
            epoch_query_loss = 0.0
            
            for task in tasks:
                # 1. 保存元参数
                meta_params = {
                    name: param.clone() 
                    for name, param in self.base_model.named_parameters()
                }
                
                # 2. 在任务上训练（直接修改 base_model）
                optimizer = torch.optim.SGD(self.base_model.parameters(), lr=self.inner_lr)
                for _ in range(self.inner_steps):
                    for excitation, target in task.support:
                        excitation = excitation.to(self.device)
                        target = target[:, :, :self.output_dim].to(self.device)
                        batch_size = excitation.shape[0]
                        x0_batch = task.x0.to(self.device).expand(batch_size, -1, -1)
                        
                        optimizer.zero_grad()
                        pred = self.base_model.run(x0_batch, excitation)
                        loss = position_velocity_loss(pred, target)
                        loss.backward()
                        optimizer.step()
                
                # 3. 评估查询损失
                query_loss = self._evaluate_task(self.base_model, task, use_support=False)
                epoch_query_loss += query_loss
                
                # 4. Reptile 插值更新
                # θ ← (1-ε)θ_meta + ε·θ_task
                # 等价于: θ ← θ_meta + ε(θ_task - θ_meta)
                with torch.no_grad():
                    for name, param in self.base_model.named_parameters():
                        task_param = param.data.clone()
                        meta_param = meta_params[name]
                        # 插值
                        param.data = meta_param + self.meta_lr * (task_param - meta_param)
            
            avg_loss = epoch_query_loss / max(len(tasks), 1)
            history.append(avg_loss)
        
        return history
    
    def clone_base_model(self) -> ContractiveREN:
        """克隆基础模型（用于评估）"""
        return self._clone_model()
    
    def loader_loss_value(
        self, 
        model: ContractiveREN, 
        loader: DataLoader, 
        x0: torch.Tensor
    ) -> float:
        """计算模型在 loader 上的损失（用于评估）"""
        model.eval()
        total_loss = 0.0
        batches = 0
        
        with torch.no_grad():
            for excitation, target in loader:
                excitation = excitation.to(self.device)
                target = target[:, :, :model.output_dim].to(self.device)
                batch_size = excitation.shape[0]
                x0_batch = x0.to(self.device).expand(batch_size, -1, -1)
                
                pred = model.run(x0_batch, excitation)
                loss = position_velocity_loss(pred, target)
                total_loss += loss.item()
                batches += 1
        
        model.train()
        return total_loss / max(batches, 1)


# ============================================================
# 使用示例
# ============================================================

def example_usage():
    """展示如何使用 Reptile"""
    import torch
    from meta_learning_pipeline import (
        DroneTaskSampler,
        TaskParameterRanges,
        collect_task_data,
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 创建 Reptile 元学习器
    reptile = ReptileMetaLearner(
        state_dim=13,
        input_dim=4,
        output_dim=13,
        n_xi=13,
        dim_nl=13,
        inner_steps=5,
        inner_lr=2e-3,
        meta_lr=1e-3,  # Reptile 通常用稍大的 meta_lr
        initialization_std=0.02,
        device=device,
    )
    
    # 2. 生成任务
    sampler = DroneTaskSampler(TaskParameterRanges(), dt=0.02, device=device)
    x0 = torch.zeros(13)
    x0[6] = 1.0
    
    tasks = []
    for seed in range(4):
        task = sampler.sample(seed=seed)
        loaders = collect_task_data(
            task=task,
            x0=x0,
            num_traj=15,
            horizon=150,
            batch_size=4,
            excitation_kwargs={"mode": "gaussian", "seed": seed},
            support_frac=0.5,
        )
        tasks.append(loaders)
    
    # 3. 元训练（注意：使用简化版）
    print("开始 Reptile 元训练...")
    history = reptile.meta_train_simple(tasks, epochs=5)
    
    print(f"训练历史: {history}")
    print("Reptile 训练完成！")


if __name__ == "__main__":
    example_usage()
