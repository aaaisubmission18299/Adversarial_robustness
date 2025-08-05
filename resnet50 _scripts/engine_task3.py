# FILE: engine_task3.py

import torch
import torch.nn.functional as F
from tqdm import tqdm
import copy

def fgsm_attack(model, images, labels, eps):
    images_adv = images.clone().detach().requires_grad_(True)
    logits = model(images_adv)
    loss = F.cross_entropy(logits, labels)
    model.zero_grad(); loss.backward()
    grad_sign = images_adv.grad.data.sign()
    return torch.clamp(images_adv + eps * grad_sign, 0, 1).detach()

def train_unlearning_epoch(model, forget_loader, remain_loader, optimizer, criterion, device, epoch, args):
    model.train()
    num_batches = min(len(forget_loader), len(remain_loader))
    iterator_forget, iterator_remain = iter(forget_loader), iter(remain_loader)
    pbar = tqdm(range(num_batches), desc=f"Unlearning Epoch {epoch}/{args.forget_epochs}")
    
    for _ in pbar:
        inputs_forget, labels_forget = next(iterator_forget)
        inputs_remain, labels_remain = next(iterator_remain)
        
        inputs_forget, labels_forget = inputs_forget.to(device), labels_forget.to(device)
        inputs_remain, labels_remain = inputs_remain.to(device), labels_remain.to(device)

        if args.use_fgsm:
            inputs_forget = fgsm_attack(model, inputs_forget, labels_forget, args.fgsm_eps)

        outputs_forget = model(inputs_forget)
        outputs_remain = model(inputs_remain)
        
        loss_remain = criterion(outputs_remain, labels_remain)
        raw_forget_loss = criterion(outputs_forget, labels_forget)
        loss_forget = -F.relu(args.BND - raw_forget_loss)
        
        total_loss = loss_remain - args.beta * loss_forget

        optimizer.zero_grad(); total_loss.backward(); optimizer.step()
        pbar.set_postfix(rem_loss=loss_remain.item(), fgt_loss=loss_forget.item())

def _evaluate_subset(model, dataloader, device, use_fgsm=False, fgsm_eps=0.0):
    model_copy = copy.deepcopy(model); model_copy.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            if use_fgsm:
                with torch.enable_grad():
                    x_adv = x.clone().detach().requires_grad_(True)
                    logits_for_attack = model_copy(x_adv)
                    loss_for_attack = F.cross_entropy(logits_for_attack, y)
                    model_copy.zero_grad()
                    loss_for_attack.backward()
                    x = x_adv + fgsm_eps * x_adv.grad.data.sign()
                    x = torch.clamp(x, 0, 1)
            logits = model_copy(x)
            preds = logits.argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct, total

def generate_report(model, forget_loader, remain_loader, device, fgsm_eps, use_fgsm_in_report=False):
    print("  Calculating report...")
    forget_correct_clean, forget_total_clean = _evaluate_subset(model, forget_loader, device)
    remain_correct_clean, remain_total_clean = _evaluate_subset(model, remain_loader, device)
    total_correct_clean = forget_correct_clean + remain_correct_clean
    total_samples_clean = forget_total_clean + remain_total_clean
    acc_total_clean = 100 * total_correct_clean / total_samples_clean
    acc_forget_clean = 100 * forget_correct_clean / forget_total_clean if forget_total_clean > 0 else 0
    acc_remain_clean = 100 * remain_correct_clean / remain_total_clean if remain_total_clean > 0 else 0

    print("\n" + "-"*40); print(f"{'METRIC':<25} | {'TEST (CLEAN)'}"); print("-"*40)
    print(f"{'Overall Accuracy':<25} | {acc_total_clean:.2f}%")
    print(f"{'Forget Set Accuracy':<25} | {acc_forget_clean:.2f}%")
    print(f"{'Remain Set Accuracy':<25} | {acc_remain_clean:.2f}%"); print("-"*40 + "\n")