import copy
import math
import torch
from torch.optim import Optimizer


class VRADAM(Optimizer):
    """Variance-Reduced Adam (VRADAM) and Online VRADAM optimizer.

    - Standard (offline) VRADAM: compute full snapshot gradient once at the start of each
      inner loop, call `set_u(snapshot_param_groups)`, and step using
      `g = p.grad - q.grad + u.grad`.
    - Online VRADAM: initialize snapshot buffer via `set_u()` (or `set_u(first_batch_u)`),
      call `update_u(snapshot_param_groups)` on each mini-batch to accumulate a running average
      of snapshot gradients, and step using
      `g = p.grad - q.grad + u.grad / num_sample` with optional inner-loop `shrinkage`.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.u = None
        self.num_sample = 0
        if lr < 0.0:
            raise ValueError(f'Invalid learning rate: {lr}')
        if weight_decay < 0.0:
            raise ValueError(f'Invalid weight decay: {weight_decay}')
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super(VRADAM, self).__init__(params, defaults)

    def get_param_groups(self):
        return self.param_groups

    def set_u(self, new_u=None):
        """Set or reset the snapshot gradient accumulator `u`.

        Pass `new_u=None` to clear the accumulator before online accumulation, or pass
        `snapshot_optimizer.get_param_groups()` to initialize `u` with a snapshot gradient.
        """
        if new_u is None:
            self.u = None
            self.num_sample = 0
            return

        if self.u is None:
            self.u = copy.deepcopy(new_u)
        for u_group, new_group in zip(self.u, new_u):
            for u, new_p in zip(u_group['params'], new_group['params']):
                if new_p.grad is not None:
                    u.grad = new_p.grad.clone()
                else:
                    u.grad = None
        self.num_sample = 1

    def update_u(self, new_u):
        """Accumulate a mini-batch snapshot gradient for Online VRADAM."""
        if self.u is None:
            self.u = copy.deepcopy(new_u)
            for u_group, new_group in zip(self.u, new_u):
                for u, new_p in zip(u_group['params'], new_group['params']):
                    u.grad = new_p.grad.clone() if new_p.grad is not None else None
            self.num_sample = 1
            return

        for u_group, new_group in zip(self.u, new_u):
            for u, new_p in zip(u_group['params'], new_group['params']):
                if new_p.grad is not None:
                    if u.grad is None:
                        u.grad = new_p.grad.clone()
                    else:
                        u.grad = u.grad + new_p.grad.clone()
        self.num_sample += 1

    def reset_states(self):
        """Reset Adam first/second moment states (Option A in Algorithm 2.2)."""
        for group in self.param_groups:
            for p in group['params']:
                self.state[p] = {}

    @torch.no_grad()
    def step(self, params, shrinkage=1.0, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self.u is None or self.num_sample == 0:
            raise RuntimeError('Snapshot gradient u is not initialized. Call set_u() or update_u() before step().')

        for group, new_group, u_group in zip(self.param_groups, params, self.u):
            weight_decay = group['weight_decay']
            beta_1, beta_2 = group['betas']

            params_with_grad = []
            grads = []
            exp_avgs = []
            exp_avg_sqs = []
            state_steps = []

            for p, q, u in zip(group['params'], new_group['params'], u_group['params']):
                if p.grad is not None and q.grad is not None and u.grad is not None:
                    params_with_grad.append(p)
                    if p.grad.is_sparse:
                        raise RuntimeError('VRADAM does not support sparse gradients.')

                    grads.append(p.grad - q.grad + u.grad / self.num_sample)

                    state = self.state[p]
                    if len(state) == 0:
                        state['step'] = 0
                        state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                    exp_avgs.append(state['exp_avg'])
                    exp_avg_sqs.append(state['exp_avg_sq'])
                    state['step'] += 1
                    state_steps.append(state['step'])

            for i, param in enumerate(params_with_grad):
                grad = grads[i]
                exp_avg = exp_avgs[i]
                exp_avg_sq = exp_avg_sqs[i]
                step = state_steps[i]

                bias_correction1 = 1 - beta_1 ** step
                bias_correction2 = 1 - beta_2 ** step

                if weight_decay != 0:
                    grad = grad.add(param, alpha=weight_decay)

                exp_avg.mul_(beta_1).add_(grad, alpha=1 - beta_1)
                exp_avg_sq.mul_(beta_2).addcmul_(grad, grad.conj(), value=1 - beta_2)
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group['eps'])
                step_size = group['lr'] / bias_correction1 * shrinkage
                param.addcdiv_(exp_avg, denom, value=-step_size)

        return loss

    @torch.no_grad()
    def step_fullgrad(self):
        for group, u_group in zip(self.param_groups, self.u):
            for p, u in zip(group['params'], u_group['params']):
                if p.grad is None or u.grad is None:
                    continue
                p.data.add_(u.grad.data, alpha=-group['lr'])


# Backward-compatible alias matching original codebase naming
VRADAM_k = VRADAM


class SnapshotOptimizer(Optimizer):
    """Helper optimizer holding snapshot model parameters for VRADAM / Online VRADAM."""

    def __init__(self, params):
        defaults = dict()
        super(SnapshotOptimizer, self).__init__(params, defaults)

    def get_param_groups(self):
        return self.param_groups

    def set_param_groups(self, new_params):
        for group, new_group in zip(self.param_groups, new_params):
            for p, q in zip(group['params'], new_group['params']):
                p.data.copy_(q.data)


# Backward-compatible alias matching original codebase naming
SVRG_Snapshot = SnapshotOptimizer
