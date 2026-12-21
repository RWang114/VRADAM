import argparse
import copy
import os
import random
import time

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader
from transformers import LlamaForCausalLM, LlamaTokenizer, get_scheduler

from optimizers import SnapshotOptimizer, VRADAM

CUTOFF_LEN = 256  # Covers ~96% of Alpaca examples
LORA_R = 1
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
VAL_SET_SIZE = 2000
TARGET_MODULES = ['q_proj', 'v_proj']


def generate_prompt(data_point):
    if data_point['input']:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{data_point["instruction"]}

### Input:
{data_point["input"]}

### Response:
{data_point["output"]}"""
    return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{data_point["instruction"]}

### Response:
{data_point["output"]}"""


def tokenize(prompt, tokenizer):
    result = tokenizer(
        prompt,
        truncation=True,
        max_length=CUTOFF_LEN + 1,
        padding='max_length',
    )
    return {
        'input_ids': result['input_ids'][:-1],
        'attention_mask': result['attention_mask'][:-1],
    }


@torch.no_grad()
def evaluate_llama(model, val_loader, device):
    model.eval()
    val_losses = []
    for eval_batch in val_loader:
        input_ids = torch.tensor([x['input_ids'] for x in eval_batch]).to(device)
        attention_mask = torch.tensor([x['attention_mask'] for x in eval_batch]).to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        val_losses.append(outputs.loss.item())
    model.train()
    return val_losses


def train(args):
    model = LlamaForCausalLM.from_pretrained(
        args.model_pretrained_name,
        load_in_8bit=True,
        device_map='auto',
    )
    tokenizer = LlamaTokenizer.from_pretrained(args.model_pretrained_name, add_eos_token=True)
    model = prepare_model_for_kbit_training(model)

    config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias='none',
        task_type='CAUSAL_LM',
    )
    model = get_peft_model(model, config)
    tokenizer.pad_token_id = 0

    model_snapshot = copy.deepcopy(model) if args.optimizer == 'OnlineVRADAM' else None

    data = load_dataset('json', data_files=args.data_path)
    train_val = data['train'].train_test_split(test_size=VAL_SET_SIZE, shuffle=True, seed=args.seed)
    train_data = train_val['train'].map(lambda x: tokenize(generate_prompt(x), tokenizer))
    val_data = train_val['test'].map(lambda x: tokenize(generate_prompt(x), tokenizer))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    def worker_init_fn(worker_id):
        worker_seed = torch.initial_seed() % 2 ** 32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    train_loader = DataLoader(
        train_data,
        batch_size=args.micro_batch_size,
        shuffle=True,
        collate_fn=lambda x: x,
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.micro_batch_size,
        shuffle=False,
        collate_fn=lambda x: x,
    )

    optimizer_snapshot = None
    if args.optimizer == 'OnlineVRADAM':
        optimizer = VRADAM(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
        optimizer_snapshot = SnapshotOptimizer(model_snapshot.parameters())
    elif args.optimizer == 'ADAM':
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    elif args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=0.0)
    else:
        raise ValueError(f'Unknown optimizer: {args.optimizer}')

    scheduler = None
    if args.scheduler_mode == 'batch':
        total_steps = (len(train_loader) // max(1, args.batch_size // args.micro_batch_size)) * args.epochs
        scheduler = get_scheduler('linear', optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps)
    elif args.scheduler_mode == 'steps':
        total_steps = len(train_loader) * args.epochs
        scheduler = get_scheduler('linear', optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.train()
    if model_snapshot is not None:
        model_snapshot.to(device)
        model_snapshot.train()

    os.makedirs(args.log_dir, exist_ok=True)
    losses, grad_norms, times, eval_losses = [], [], [], []
    t0 = time.time()

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        count = 0
        for step, batch in enumerate(train_loader):
            if args.optimizer == 'OnlineVRADAM' and step % args.inner_size == 0:
                optimizer_snapshot.set_param_groups(optimizer.get_param_groups())
                optimizer_snapshot.zero_grad()
                optimizer.set_u(None)
                count = 0

            optimizer.zero_grad()
            input_ids = torch.tensor([x['input_ids'] for x in batch]).to(device)
            attention_mask = torch.tensor([x['attention_mask'] for x in batch]).to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            loss = outputs.loss
            loss.backward()

            grad_norm = sum(torch.norm(p.grad).item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5

            if args.optimizer == 'OnlineVRADAM':
                outputs_snapshot = model_snapshot(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
                loss_snapshot = outputs_snapshot.loss
                optimizer_snapshot.zero_grad()
                loss_snapshot.backward()

                this_group = optimizer_snapshot.get_param_groups()
                optimizer.update_u(this_group)
                optimizer.step(this_group, shrinkage=args.inner_lr_gamma ** (args.inner_size - count))
                count += 1
            else:
                optimizer.step()

            if scheduler is not None:
                scheduler.step()

            losses.append(loss.item())
            grad_norms.append(grad_norm)
            times.append(time.time() - t0)
            epoch_loss += loss.item()

            if step % args.eval_every == 0:
                step_val_losses = evaluate_llama(model, val_loader, device)
                eval_losses.extend(step_val_losses)
                print(
                    f'Epoch {epoch + 1}, Step {step}, Loss: {loss.item():.4f}, '
                    f'ValLoss: {float(np.mean(step_val_losses)):.4f}'
                )
                out_file = os.path.join(args.log_dir, f'{args.optimizer}_{args.ID}_seed={args.seed}.npz')
                np.savez(out_file, losses=losses, times=times, grad_norms=grad_norms, eval_losses=eval_losses)

        print(f'Epoch {epoch + 1} completed. Average Loss: {epoch_loss / len(train_loader):.4f}')

    model.save_pretrained(args.output_dir)


def parse_args():
    parser = argparse.ArgumentParser(description='Fine-tune Llama-7B on Alpaca with OnlineVRADAM, ADAM, or SGD.')
    parser.add_argument('--optimizer', type=str, default='OnlineVRADAM', choices=['OnlineVRADAM', 'ADAM', 'SGD'])
    parser.add_argument('--ID', type=int, default=0)
    parser.add_argument('--data_path', type=str, default='alpaca_data_cleaned.json')
    parser.add_argument('--micro_batch_size', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--warmup_steps', type=int, default=100)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--model_pretrained_name', type=str, default='linhvu/decapoda-research-llama-7b-hf')
    parser.add_argument('--output_dir', type=str, default='lora-alpaca')
    parser.add_argument('--log_dir', type=str, default='outputs')
    parser.add_argument('--inner_size', type=int, default=1000)
    parser.add_argument('--inner_lr_gamma', type=float, default=1.0)
    parser.add_argument('--scheduler_mode', type=str, default='batch', choices=['batch', 'steps', 'none'])
    parser.add_argument('--eval_every', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


if __name__ == '__main__':
    train(parse_args())
