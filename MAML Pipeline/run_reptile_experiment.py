"""
运行 Reptile 元学习实验
与 run_maml_experiment.py 对应的 Reptile 版本
"""
import argparse
import json
from pathlib import Path
from typing import List

import torch

from contractive_REN import ContractiveREN
from reptile_meta_learning import ReptileMetaLearner
from meta_learning_pipeline import (
    DroneTaskSampler,
    TaskParameterRanges,
    collect_task_data,
    position_velocity_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Reptile on Strategy-3 cf2x tasks")
    parser.add_argument("--num_tasks", type=int, default=4)
    parser.add_argument("--num_traj", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--inner_steps", type=int, default=5)
    parser.add_argument("--inner_lr", type=float, default=2e-3)
    parser.add_argument("--meta_lr", type=float, default=1e-3)  # Reptile 通常用稍大的值
    parser.add_argument("--support_frac", type=float, default=0.5)
    parser.add_argument("--resample_interval", type=int, default=1)
    parser.add_argument("--output", type=str, default="reptile_results.json")
    parser.add_argument("--checkpoint", type=str, default="reptile_base_model.pt")
    parser.add_argument("--test_num_tasks", type=int, default=2)
    parser.add_argument("--test_num_traj", type=int, default=8)
    parser.add_argument("--test_horizon", type=int, default=150)
    parser.add_argument("--adapt_steps", type=int, default=3)
    return parser.parse_args()


def evaluate_fixed_tasks(reptile: ReptileMetaLearner, tasks: List, device: torch.device) -> float:
    """在固定测试任务上评估"""
    losses = []
    for task in tasks:
        model = reptile.clone_base_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=reptile.inner_lr)
        
        # 适应
        for _ in range(reptile.inner_steps):
            for excitation, target in task.support:
                excitation = excitation.to(device)
                target = target[:, :, :reptile.output_dim].to(device)
                optimizer.zero_grad()
                batch_size = excitation.shape[0]
                x0_batch = task.x0.to(device).expand(batch_size, -1, -1)
                pred = model.run(x0_batch, excitation)
                loss = position_velocity_loss(pred, target)
                loss.backward()
                optimizer.step()
        
        # 评估
        losses.append(reptile.loader_loss_value(model, task.query, task.x0))
    
    return sum(losses) / max(len(losses), 1)


def evaluate_adaptation_curve(
    reptile: ReptileMetaLearner,
    tasks: List,
    steps: int,
    device: torch.device,
) -> List[float]:
    """生成 Reptile 适应曲线（只生成元学习版本）"""
    curve = [0.0 for _ in range(steps + 1)]
    
    for task in tasks:
        model = reptile.clone_base_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=reptile.inner_lr)
        
        # 第 0 步
        curve[0] += reptile.loader_loss_value(model, task.query, task.x0)
        
        # 逐步适应
        for step in range(1, steps + 1):
            for excitation, target in task.support:
                excitation = excitation.to(device)
                target = target[:, :, :reptile.output_dim].to(device)
                optimizer.zero_grad()
                batch_size = excitation.shape[0]
                x0_batch = task.x0.to(device).expand(batch_size, -1, -1)
                pred = model.run(x0_batch, excitation)
                loss = position_velocity_loss(pred, target)
                loss.backward()
                optimizer.step()
            
            curve[step] += reptile.loader_loss_value(model, task.query, task.x0)
    
    # 平均
    curve = [val / max(len(tasks), 1) for val in curve]
    return curve


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("=" * 60)
    print("Reptile Meta-Learning for Drone System Identification")
    print("=" * 60)
    
    state_dim = 13
    input_dim = 4
    output_dim = 13
    
    x0 = torch.zeros(state_dim)
    x0[6] = 1.0
    
    sampler = DroneTaskSampler(TaskParameterRanges(), dt=0.02, device=device)
    
    # 创建 Reptile 元学习器
    reptile = ReptileMetaLearner(
        state_dim=state_dim,
        input_dim=input_dim,
        output_dim=output_dim,
        n_xi=13,
        dim_nl=13,
        inner_steps=args.inner_steps,
        inner_lr=args.inner_lr,
        meta_lr=args.meta_lr,
        device=device,
    )
    
    print(f"\n配置:")
    print(f"  内循环步数: {args.inner_steps}")
    print(f"  内循环学习率: {args.inner_lr}")
    print(f"  元学习率: {args.meta_lr}")
    print(f"  每 epoch 任务数: {args.num_tasks}")
    print(f"  总 epochs: {args.epochs}")
    print("-" * 60)
    
    # 生成固定测试任务
    test_tasks: List = []
    for seed in range(args.test_num_tasks):
        task = sampler.sample(seed=1000 + seed)
        loaders = collect_task_data(
            task=task,
            x0=x0,
            num_traj=args.test_num_traj,
            horizon=args.test_horizon,
            batch_size=args.batch_size,
            excitation_kwargs={"mode": "gaussian", "seed": 1000 + seed},
            support_frac=args.support_frac,
        )
        test_tasks.append(loaders)
    
    # 元训练主循环
    history: List[float] = []
    test_history: List[float] = []
    tasks_data: List = []
    
    for epoch in range(args.epochs):
        # 重采样任务
        if epoch % args.resample_interval == 0 or not tasks_data:
            tasks_data = []
            for seed in range(args.num_tasks):
                task = sampler.sample(seed=(epoch * args.num_tasks + seed))
                loaders = collect_task_data(
                    task=task,
                    x0=x0,
                    num_traj=args.num_traj,
                    horizon=args.horizon,
                    batch_size=args.batch_size,
                    excitation_kwargs={"mode": "gaussian", "seed": epoch * args.num_tasks + seed},
                    support_frac=args.support_frac,
                )
                tasks_data.append(loaders)
        
        # Reptile 训练（使用简化版）
        epoch_loss = reptile.meta_train_simple(
            tasks=tasks_data,
            epochs=1,
        )[0]
        history.append(epoch_loss)
        print(f"[Epoch {epoch + 1}/{args.epochs}] query loss: {epoch_loss:.9f}")
        
        # 在固定测试任务上评估
        test_loss = evaluate_fixed_tasks(reptile, test_tasks, device)
        test_history.append(test_loss)
        print(f"           fixed test loss: {test_loss:.9f}")
        
        # 生成适应曲线
        adaptation_curve = evaluate_adaptation_curve(reptile, test_tasks, args.adapt_steps, device)
        print(f"           adaptation curve: {adaptation_curve}")
    
    # 保存结果
    result = {
        "method": "Reptile",
        "history": history,
        "test_history": test_history,
        "num_tasks": args.num_tasks,
        "num_traj": args.num_traj,
        "horizon": args.horizon,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "inner_steps": args.inner_steps,
        "inner_lr": args.inner_lr,
        "meta_lr": args.meta_lr,
        "support_frac": args.support_frac,
        "device": str(device),
    }
    
    Path(args.output).write_text(json.dumps(result, indent=2))
    torch.save(reptile.base_model.state_dict(), args.checkpoint)
    
    print("\n" + "=" * 60)
    print(f"结果已保存到: {args.output}")
    print(f"模型已保存到: {args.checkpoint}")
    print("=" * 60)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
