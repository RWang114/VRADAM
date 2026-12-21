import argparse
import os
import numpy as np


def f(w, x, delta, C):
    if x:
        return w ** 2 / (2 * delta) + C * w
    return w ** 2 / (2 * delta) - w


def g(w, x, delta, C):
    if x:
        return w / delta + C
    return w / delta - 1


def F(w, delta):
    return w ** 2 / (2 * delta) + delta * w


def G(w, delta):
    return w / delta + delta


def one_trial_adam(delta, C, w0, trial_len, alpha, beta1=0.9, beta2=0.99):
    p = (delta + 1) / (C + 1)
    w = float(w0)
    m = 0.0
    v = 0.0
    err = []
    ws = []
    w_opt = -(delta ** 2)

    for i in range(trial_len):
        x = np.random.binomial(1, p)
        gw = g(w, x, delta, C)
        v = v * beta2 + (1 - beta2) * gw ** 2
        m = m * beta1 + (1 - beta1) * gw
        w = w - alpha / (i + 1) * m / np.sqrt(v)
        err.append((w - w_opt) ** 2)
        ws.append(w)
    return np.array(err), np.array(ws)


def one_trial_vradam(delta, C, w0, trial_len, alpha, inner_loop_size=200, beta1=0.9, beta2=0.99):
    p = (delta + 1) / (C + 1)
    w = float(w0)
    m = 0.0
    v = 1e-6
    w_tilde = w
    Gw = G(w_tilde, delta)
    err = []
    ws = []
    w_opt = -(delta ** 2)

    for i in range(trial_len):
        if i % inner_loop_size == 0:
            w_tilde = w
            Gw = G(w_tilde, delta)
            v = 1e-6
            m = 0.0
        x = np.random.binomial(1, p)
        gw = g(w, x, delta, C) - g(w_tilde, x, delta, C) + Gw
        v = v * beta2 + (1 - beta2) * gw ** 2
        m = m * beta1 + (1 - beta1) * gw
        w = w - alpha / (i + 1) * m / np.sqrt(v)
        err.append((w - w_opt) ** 2)
        ws.append(w)
    return np.array(err), np.array(ws)


def mc_simulation(delta, alpha, w0, trial_len, num_trial, inner_loop_size=200, vr=False):
    C = delta ** 4
    trial_fn = (
        lambda: one_trial_vradam(delta, C, w0, trial_len, alpha, inner_loop_size=inner_loop_size)
        if vr
        else one_trial_adam(delta, C, w0, trial_len, alpha)
    )
    err, ws = trial_fn()
    conv_count = int(err[-1] < 10)
    for _ in range(num_trial):
        err_temp, ws_temp = trial_fn()
        err = err + err_temp
        ws = ws + ws_temp
        if err_temp[-1] < 10:
            conv_count += 1
    err = err / (num_trial + 1)
    ws = ws / (num_trial + 1)
    return err, ws, conv_count


def parse_args():
    parser = argparse.ArgumentParser(description='Monte Carlo simulation on strongly convex OP(delta) divergent example.')
    parser.add_argument('--delta', type=float, default=10.0)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--w0', type=float, default=-100.0)
    parser.add_argument('--trial_len', type=int, default=10000)
    parser.add_argument('--num_trial', type=int, default=1000)
    parser.add_argument('--inner_loop_size', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--output_dir', type=str, default='outputs/diverge_example')
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    err_adam, ws_adam, conv_adam = mc_simulation(
        args.delta, args.alpha, args.w0, args.trial_len, args.num_trial, args.inner_loop_size, vr=False
    )
    err_vr, ws_vr, conv_vr = mc_simulation(
        args.delta, args.alpha, args.w0, args.trial_len, args.num_trial, args.inner_loop_size, vr=True
    )

    print(f'OP(delta={args.delta}), w0={args.w0}:')
    print(f'  ADAM   final E[(w-w*)^2]={err_adam[-1]:.4f}, final E[w]={ws_adam[-1]:.4f}, converged={conv_adam}/{args.num_trial + 1}')
    print(f'  VRADAM final E[(w-w*)^2]={err_vr[-1]:.4f}, final E[w]={ws_vr[-1]:.4f}, converged={conv_vr}/{args.num_trial + 1}')

    out_path = os.path.join(args.output_dir, f'op_delta={args.delta}_w0={args.w0}.npz')
    np.savez(out_path, err_adam=err_adam, ws_adam=ws_adam, err_vr=err_vr, ws_vr=ws_vr)


if __name__ == '__main__':
    main()
