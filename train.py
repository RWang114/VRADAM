import argparse
from datetime import datetime
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets import load_dataset_splits
from models import build_model, setup_seed
from optimizers import SnapshotOptimizer, VRADAM


def compute_grad_norm(model):
    grad_norm_sq = 0.0
    for param in model.parameters():
        if param.grad is not None:
            grad_norm_sq += torch.norm(param.grad).item() ** 2
    return grad_norm_sq ** 0.5


def maybe_flatten(inputs, flatten_input):
    if flatten_input:
        return torch.flatten(inputs, start_dim=1, end_dim=-1)
    return inputs


def train_epoch(model, optim, train_loader, loss_fn, device, t0, n0, args, flatten_input=False):
    """Standard single-loop training epoch for ADAM and SGD baselines."""
    model.train()
    times, losses, num_grad, acc, grad_norms = [], [], [], [], []
    n = n0
    count = 0
    inner_loop_size = int(len(train_loader) / args.ADAM_reset) if args.ADAM_reset > 0 else 0

    for images, labels in train_loader:
        images = maybe_flatten(images, flatten_input).to(device)
        labels = labels.to(device)

        yhat = model(images)
        acc.append(np.array((torch.argmax(yhat, dim=1) == labels).cpu()).mean())
        loss_iter = loss_fn(yhat, labels)

        optim.zero_grad()
        loss_iter.backward()
        grad_norms.append(compute_grad_norm(model))
        n += 1
        optim.step()

        losses.append(loss_iter.data.item())
        if args.ADAM_reset > 0 and args.optimizer == 'ADAM' and count > 0 and count % inner_loop_size == 0:
            optim = torch.optim.Adam(
                model.parameters(),
                lr=args.lr,
                betas=(args.beta1, args.beta2),
                weight_decay=args.weight_decay,
            )
        count += 1
        times.append(time.time() - t0)
        num_grad.append(n)

    return losses, times, acc, num_grad, grad_norms, optim


@torch.no_grad()
def evaluate_epoch(model, data_loader, loss_fn, device, flatten_input=False):
    model.eval()
    losses, acc = [], []
    for images, labels in data_loader:
        images = maybe_flatten(images, flatten_input).to(device)
        labels = labels.to(device)
        yhat = model(images)
        acc.append(np.array((torch.argmax(yhat, dim=1) == labels).cpu()).mean())
        losses.append(loss_fn(yhat, labels).data.item())
    return losses, acc


def _compute_snapshot_grad(model_snapshot, optimizer_snapshot, optimizer_k, train_loader, loss_fn, device, online, flatten_input):
    """Compute full snapshot gradient (offline VRADAM) or 1-batch initial snapshot (Online VRADAM)."""
    optimizer_snapshot.set_param_groups(optimizer_k.get_param_groups())
    optimizer_snapshot.zero_grad()
    grad_evals = 0
    for imgs, lbls in train_loader:
        imgs = maybe_flatten(imgs, flatten_input).to(device)
        lbls = lbls.to(device)
        yht = model_snapshot(imgs)
        snapshot_loss = loss_fn(yht, lbls) / len(train_loader)
        snapshot_loss.backward()
        grad_evals += 1
        if online:
            break
    u = optimizer_snapshot.get_param_groups()
    optimizer_k.set_u(u)
    return grad_evals


def train_vradam_epoch(
    model_k,
    model_snapshot,
    optimizer_k,
    optimizer_snapshot,
    train_loader,
    loss_fn,
    device,
    start_inner_loop,
    end_inner_loop,
    args,
    t0,
    n0,
    online=False,
    flatten_input=False,
):
    """Training epoch for offline VRADAM (`online=False`) and Online VRADAM (`online=True`)."""
    model_k.train()
    model_snapshot.train()
    losses, times, full_grad_times, full_grad_nums, num_grad, acc, grad_norms = [], [], [], [], [], [], []
    n = n0

    if start_inner_loop:
        n += _compute_snapshot_grad(
            model_snapshot, optimizer_snapshot, optimizer_k, train_loader, loss_fn, device, online, flatten_input
        )
        full_grad_times.append(time.time() - t0)
        full_grad_nums.append(n)
        if args.full_gradient_descent:
            optimizer_k.step_fullgrad()
        if args.reset and not args.full_gradient_ADAM:
            optimizer_k.reset_states()

    inner_loop_size = max(1, int(len(train_loader) / args.inner_loop_per_epoch))
    count = 0
    first_step = 1

    for images, labels in train_loader:
        images = maybe_flatten(images, flatten_input).to(device)
        labels = labels.to(device)

        yhat = model_k(images)
        loss_iter = loss_fn(yhat, labels)
        acc.append(np.array((torch.argmax(yhat, dim=1) == labels).cpu()).mean())

        # Current mini-batch gradient \nabla F^{B_t}(w_k)
        optimizer_k.zero_grad()
        loss_iter.backward()
        grad_norm = compute_grad_norm(model_k)
        n += 1

        # Snapshot mini-batch gradient \nabla F^{B_t}(\tilde{w}_t)
        yhat2 = model_snapshot(images)
        loss2 = loss_fn(yhat2, labels)
        optimizer_snapshot.zero_grad()
        loss2.backward()

        this_group = optimizer_snapshot.get_param_groups()
        if online:
            optimizer_k.update_u(this_group)
            shrinkage = args.inner_lr_gamma ** (inner_loop_size - count)
            optimizer_k.step(this_group, shrinkage=shrinkage)
        else:
            optimizer_k.step(this_group)

        if args.reset and args.full_gradient_ADAM and first_step:
            optimizer_k.reset_states()
            first_step = 0

        grad_norms.append(grad_norm)
        losses.append(loss_iter.data.item())
        times.append(time.time() - t0)
        num_grad.append(n)

        if count > 0 and count % inner_loop_size == 0:
            n += _compute_snapshot_grad(
                model_snapshot, optimizer_snapshot, optimizer_k, train_loader, loss_fn, device, online, flatten_input
            )
            full_grad_times.append(time.time() - t0)
            full_grad_nums.append(n)
            if args.full_gradient_descent:
                optimizer_k.step_fullgrad()
            if args.reset and not args.full_gradient_ADAM:
                optimizer_k.reset_states()
            first_step = 1
            if online:
                count = 0
        count += 1

    if end_inner_loop:
        optimizer_snapshot.set_param_groups(optimizer_k.get_param_groups())

    return losses, times, full_grad_times, acc, num_grad, full_grad_nums, grad_norms


def parse_args():
    parser = argparse.ArgumentParser(description='Train VRADAM / OnlineVRADAM / ADAM / SGD on classification benchmarks.')
    parser.add_argument(
        '--optimizer',
        type=str,
        default='VRADAM',
        choices=['VRADAM', 'OnlineVRADAM', 'ADAM', 'SGD'],
        help='Optimizer to use.',
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default='CovType',
        choices=['CovType', 'MNIST', 'NI', 'NSL-KDD', 'CIFAR-10', 'CIFAR10_Emb'],
        help='Dataset name.',
    )
    parser.add_argument(
        '--model',
        type=str,
        default='Log_Reg',
        choices=['Log_Reg', 'LogReg', 'FFN', 'FFN_4layers', 'FFN_withbndropout', 'FFN_withbndropout_4layers', 'CNN', 'ResNet18', 'ResNet50'],
        help='Model architecture.',
    )
    parser.add_argument('--num_epoch', type=int, default=15, help='Number of training epochs.')
    parser.add_argument('--batch_size', type=int, default=64, help='Mini-batch size.')
    parser.add_argument('--lr', type=float, default=0.01, help='Initial learning rate.')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='L2 regularization weight decay.')
    parser.add_argument('--beta1', type=float, default=0.9, help='Adam/VRADAM beta1.')
    parser.add_argument('--beta2', type=float, default=0.999, help='Adam/VRADAM beta2.')
    parser.add_argument('--momentum', type=float, default=0.0, help='SGD momentum.')
    parser.add_argument('--inner_size', type=int, default=1, help='Number of epochs per outer snapshot loop.')
    parser.add_argument('--inner_loop_per_epoch', type=int, default=1, help='Number of snapshot refreshes per epoch.')
    parser.add_argument('--inner_lr_gamma', type=float, default=1.0, help='Inner-loop shrinkage gamma for OnlineVRADAM.')
    parser.add_argument('--reset', type=int, default=1, help='Reset Adam moments at each snapshot (1=Option A, 0=Option B).')
    parser.add_argument('--ADAM_reset', type=int, default=0, help='Number of ADAM state resets per epoch.')
    parser.add_argument('--full_gradient_descent', type=int, default=0, help='Take a full-gradient SGD step at snapshot.')
    parser.add_argument('--full_gradient_ADAM', type=int, default=0, help='Reset states after first inner step.')
    parser.add_argument('--lr_decay', type=str, default='invprop', choices=['none', 'invprop', 'exp'], help='LR scheduler.')
    parser.add_argument('--exp_decay_rate', type=float, default=0.95, help='Exponential LR decay factor.')
    parser.add_argument('--dataset_size', type=int, default=None, help='Optional dataset subset size.')
    parser.add_argument('--shuffle_dataset', action='store_true', help='Shuffle training dataloader.')
    parser.add_argument('--data_dir', type=str, default='./data', help='Directory for datasets.')
    parser.add_argument('--output_dir', type=str, default='outputs', help='Directory for saved metrics.')
    parser.add_argument('--exp_ID', type=int, default=0, help='Experiment ID prefix.')
    parser.add_argument('--seed', type=int, default=1, help='Random seed.')
    parser.add_argument('--eval_test', action='store_true', help='Evaluate on validation/test set every epoch.')
    return parser.parse_args()


def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    setup_seed(args.seed)

    train_set, test_set, input_dim, num_classes = load_dataset_splits(
        args.dataset, subset_size=args.dataset_size, data_dir=args.data_dir
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=args.shuffle_dataset)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False) if test_set is not None else None

    flatten_input = args.dataset == 'MNIST' and args.model in ('Log_Reg', 'LogReg', 'FFN')
    model = build_model(args.model, input_dim=input_dim, num_classes=num_classes, device=device)

    is_vr = args.optimizer in ('VRADAM', 'OnlineVRADAM')
    model_snapshot = None
    optimizer_snapshot = None
    if is_vr:
        model_snapshot = build_model(args.model, input_dim=input_dim, num_classes=num_classes, device=device)
        optimizer = VRADAM(
            model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2), weight_decay=args.weight_decay
        )
        optimizer_snapshot = SnapshotOptimizer(model_snapshot.parameters())
    elif args.optimizer == 'ADAM':
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2), weight_decay=args.weight_decay
        )
    elif args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
        )
    else:
        raise ValueError(f'Unknown optimizer: {args.optimizer}')

    scheduler = None
    if args.lr_decay == 'invprop':
        lambd = lambda epoch: args.lr / (epoch + 1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambd)
    elif args.lr_decay == 'exp':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.exp_decay_rate)

    loss_fn = nn.CrossEntropyLoss()

    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    run_name = f'{args.exp_ID}_{timestamp}_{args.optimizer}' if args.exp_ID != 0 else f'{timestamp}_{args.optimizer}'
    log_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    train_loss_all, train_time_all, num_grad_all, train_acc_all, grad_norm_all = [], [], [], [], []
    full_grad_time_all, full_grad_num_all, test_loss_all, test_acc_all = [], [], [], []

    t0 = time.time()
    n0 = 0
    for epoch in range(args.num_epoch):
        if is_vr:
            (
                train_loss,
                train_time,
                full_grad_time,
                train_acc,
                num_grad,
                full_grad_num,
                grad_norm,
            ) = train_vradam_epoch(
                model,
                model_snapshot,
                optimizer,
                optimizer_snapshot,
                train_loader,
                loss_fn,
                device,
                start_inner_loop=(epoch % args.inner_size == 0),
                end_inner_loop=(epoch % args.inner_size == (args.inner_size - 1)),
                args=args,
                t0=t0,
                n0=n0,
                online=(args.optimizer == 'OnlineVRADAM'),
                flatten_input=flatten_input,
            )
            full_grad_time_all.extend(full_grad_time)
            full_grad_num_all.extend(full_grad_num)
        else:
            train_loss, train_time, train_acc, num_grad, grad_norm, optimizer = train_epoch(
                model, optimizer, train_loader, loss_fn, device, t0, n0, args, flatten_input=flatten_input
            )

        if scheduler is not None:
            scheduler.step()

        train_loss_all.extend(train_loss)
        train_time_all.extend(train_time)
        num_grad_all.extend(num_grad)
        train_acc_all.extend(train_acc)
        grad_norm_all.extend(grad_norm)
        n0 = num_grad[-1]

        msg = (
            f'Epoch {epoch + 1}/{args.num_epoch} | '
            f'train_loss={np.mean(train_loss):.4f} | train_acc={np.mean(train_acc):.4f}'
        )
        if args.eval_test and test_loader is not None:
            test_loss, test_acc = evaluate_epoch(model, test_loader, loss_fn, device, flatten_input=flatten_input)
            test_loss_all.extend(test_loss)
            test_acc_all.extend(test_acc)
            msg += f' | test_loss={np.mean(test_loss):.4f} | test_acc={np.mean(test_acc):.4f}'
        print(msg)

        if (epoch + 1) % 5 == 0 or (epoch + 1) == args.num_epoch:
            np.savez(
                os.path.join(log_dir, 'train_stats.npz'),
                train_loss=np.array(train_loss_all),
                train_time=np.array(train_time_all),
                full_grad_time=np.array(full_grad_time_all),
                num_grad=np.array(num_grad_all),
                full_grad_num=np.array(full_grad_num_all),
                train_acc=np.array(train_acc_all),
                test_loss=np.array(test_loss_all),
                test_acc=np.array(test_acc_all),
                grad_norm=np.array(grad_norm_all),
            )

    open(os.path.join(log_dir, 'done'), 'a').close()


if __name__ == '__main__':
    main()
