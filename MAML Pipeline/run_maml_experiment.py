import argparse
import json
from pathlib import Path
from typing import List, Tuple

import torch

from contractive_REN import ContractiveREN
from meta_learning_pipeline import (
    DroneTaskSampler,
    MAMLMetaLearner,
    TaskParameterRanges,
    collect_task_data,
    position_velocity_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MAML on Strategy-3 cf2x tasks")
    parser.add_argument("--num_tasks", type=int, default=4)
    parser.add_argument("--num_traj", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--inner_steps", type=int, default=5)
    parser.add_argument("--inner_lr", type=float, default=2e-3)
    parser.add_argument("--meta_lr", type=float, default=2e-3)
    parser.add_argument("--first_order", action="store_true")
    parser.add_argument("--support_frac", type=float, default=0.5)
    parser.add_argument("--grad_clip", type=float, default=10.0, help="gradient clipping threshold")
    parser.add_argument("--lr_scheduler", type=str, default="none", choices=["none", "step", "cosine"], help="learning rate scheduler")
    parser.add_argument("--lr_decay_step", type=int, default=10, help="epochs between lr decay for step scheduler")
    parser.add_argument("--lr_decay_gamma", type=float, default=0.5, help="lr decay factor")
    parser.add_argument("--dynamic_resample", action="store_true", default=True, help="resample tasks dynamically (default: True)")
    parser.add_argument("--fixed_tasks", action="store_true", help="use fixed task seeds for overfitting experiments")
    parser.add_argument("--task_batch_size", type=int, default=8)
    parser.add_argument("--resample_interval", type=int, default=1, help="epochs between task resampling")
    parser.add_argument("--output", type=str, default="maml_results.json")
    parser.add_argument("--checkpoint", type=str, default="maml_base_model.pt")
    parser.add_argument("--test_num_tasks", type=int, default=2)
    parser.add_argument("--test_num_traj", type=int, default=8)
    parser.add_argument("--test_horizon", type=int, default=150)
    parser.add_argument("--adapt_steps", type=int, default=3)
    return parser.parse_args()


def evaluate_adaptation_curve(
    meta: MAMLMetaLearner,
    tasks: List,
    steps: int,
    device: torch.device,
) -> Tuple[List[float], List[float]]:
    meta_curve = [0.0 for _ in range(steps + 1)]
    random_curve = [0.0 for _ in range(steps + 1)]
    for curve, init in [(meta_curve, "meta"), (random_curve, "random")]:
        for task in tasks:
            if init == "meta":
                model = meta.clone_base_model()
            else:
                model = ContractiveREN(
                    input_dim=meta.input_dim,
                    output_dim=meta.output_dim,
                    state_dim=meta.n_xi,
                    dim_nl=meta.dim_nl,
                ).to(device)
            optimizer = torch.optim.SGD(model.parameters(), lr=meta.inner_lr)
            curve[0] += meta.loader_loss_value(model, task.query, task.x0)
            for step in range(1, steps + 1):
                for excitation, target in task.support:
                    excitation = excitation.to(device)
                    target = target[:, :, : meta.output_dim].to(device)
                    optimizer.zero_grad()
                    batch_size = excitation.shape[0]
                    x0_batch = task.x0.to(device).expand(batch_size, -1, -1)
                    pred = model.run(x0_batch, excitation)
                    loss = position_velocity_loss(pred, target)
                    loss.backward()
                    optimizer.step()
                curve[step] += meta.loader_loss_value(model, task.query, task.x0)
    meta_curve = [val / max(len(tasks), 1) for val in meta_curve]
    random_curve = [val / max(len(tasks), 1) for val in random_curve]
    return meta_curve, random_curve


def evaluate_fixed_tasks(meta: MAMLMetaLearner, tasks: List, device: torch.device) -> float:
    losses = []
    for task in tasks:
        model = meta.clone_base_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=meta.inner_lr)
        for _ in range(meta.inner_steps):
            for excitation, target in task.support:
                excitation = excitation.to(device)
                target = target[:, :, : meta.output_dim].to(device)
                optimizer.zero_grad()
                batch_size = excitation.shape[0]
                x0_batch = task.x0.to(device).expand(batch_size, -1, -1)
                pred = model.run(x0_batch, excitation)
                loss = position_velocity_loss(pred, target)
                loss.backward()
                optimizer.step()
        losses.append(meta.loader_loss_value(model, task.query, task.x0))
    return sum(losses) / max(len(losses), 1)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state_dim = 13
    input_dim = 4
    output_dim = 13

    x0 = torch.zeros(state_dim)
    x0[6] = 1.0

    sampler = DroneTaskSampler(TaskParameterRanges(), dt=0.02, device=device)

    meta = MAMLMetaLearner(
        state_dim=state_dim,
        input_dim=input_dim,
        output_dim=output_dim,
        n_xi=13,
        dim_nl=13,
        inner_steps=args.inner_steps,
        inner_lr=args.inner_lr,
        meta_lr=args.meta_lr,
        first_order=args.first_order,
        grad_clip=args.grad_clip,
        device=device,
    )

    # 🔧 添加学习率调度器
    if args.lr_scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            meta.meta_optimizer, step_size=args.lr_decay_step, gamma=args.lr_decay_gamma
        )
        print(f"Using StepLR scheduler: step={args.lr_decay_step}, gamma={args.lr_decay_gamma}")
    elif args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            meta.meta_optimizer, T_max=args.epochs, eta_min=args.meta_lr * 0.1
        )
        print(f"Using CosineAnnealingLR scheduler: T_max={args.epochs}")
    else:
        scheduler = None
        print("No learning rate scheduler")

    # fixed test tasks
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

    # 确保checkpoint目录存在
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    history: List[float] = []
    test_history: List[float] = []
    train_on_same_tasks_history: List[float] = []  # 新增：训练任务性能
    tasks_data: List = []
    for epoch in range(args.epochs):
        if epoch % args.resample_interval == 0 or not tasks_data:
            tasks_data = []
            for seed in range(args.num_tasks):
                # 🔧 默认动态采样：每个epoch采样不同任务
                # 使用 --fixed_tasks 可以切换到固定种子模式（用于过拟合实验）
                if args.fixed_tasks:
                    # 固定种子模式：用于调试/过拟合实验
                    task_seed = seed
                    exc_seed = seed
                else:
                    # 动态重采样模式（默认）：每个epoch不同的任务分布
                    task_seed = epoch * args.num_tasks + seed
                    exc_seed = epoch * args.num_tasks + seed
                
                task = sampler.sample(seed=task_seed)
                loaders = collect_task_data(
                    task=task,
                    x0=x0,
                    num_traj=args.num_traj,
                    horizon=args.horizon,
                    batch_size=args.batch_size,
                    excitation_kwargs={"mode": "gaussian", "seed": exc_seed},
                    support_frac=args.support_frac,
                )
                tasks_data.append(loaders)

        epoch_loss = meta.meta_train(
            tasks=tasks_data,
            epochs=1,
            task_batch_size=args.task_batch_size,
        )[0]
        
        history.append(epoch_loss)
        current_lr = meta.meta_optimizer.param_groups[0]['lr']
        print(f"[Epoch {epoch + 1}/{args.epochs}] query loss: {epoch_loss:.9f} (lr: {current_lr:.6f})")

        # 🔧 新增：在训练任务上评估（检测过拟合）
        train_loss = evaluate_fixed_tasks(meta, tasks_data, device)
        train_on_same_tasks_history.append(train_loss)
        print(f"           train task loss (same data): {train_loss:.9f}")

        # evaluate on fixed test tasks
        test_loss = evaluate_fixed_tasks(meta, test_tasks, device)
        test_history.append(test_loss)
        print(f"           test task loss (held-out): {test_loss:.9f}")
        meta_curve, random_curve = evaluate_adaptation_curve(meta, test_tasks, args.adapt_steps, device)
        print(f"           meta adaptation curve: {meta_curve}")
        print(f"           random adaptation curve: {random_curve}")
        
        # 🔧 学习率调度
        if scheduler is not None:
            scheduler.step()
            if (epoch + 1) % 5 == 0:
                print(f"           learning rate updated: {meta.meta_optimizer.param_groups[0]['lr']:.6f}")
        
        # 🔧 每20个epoch保存一次checkpoint
        if (epoch + 1) % 20 == 0:
            checkpoint_name = checkpoint_path.stem + f"_epoch{epoch + 1}" + checkpoint_path.suffix
            checkpoint_save_path = checkpoint_path.parent / checkpoint_name
            torch.save(meta.base_model.state_dict(), checkpoint_save_path)
            print(f"           checkpoint saved: {checkpoint_save_path}")

    result = {
        "history": history,
        "test_history": test_history,
        "train_on_same_tasks_history": train_on_same_tasks_history,  # 新增
        "num_tasks": args.num_tasks,
        "num_traj": args.num_traj,
        "horizon": args.horizon,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "inner_steps": args.inner_steps,
        "inner_lr": args.inner_lr,
        "meta_lr": args.meta_lr,
        "first_order": args.first_order,
        "support_frac": args.support_frac,
        "task_batch_size": args.task_batch_size,
        "device": str(device),
    }

    # 先保存关键的模型文件
    torch.save(meta.base_model.state_dict(), args.checkpoint)
    print(f"Final model saved: {args.checkpoint}")
    
    # 再保存JSON结果（确保目录存在）
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
