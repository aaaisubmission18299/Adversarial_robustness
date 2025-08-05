# FILE: task3_vit_tafim_unlearning.py
# Updated to use the stronger TAFIM (PGD) attack instead of FGSM.

import os
import random
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from tqdm import tqdm

from vit_pytorch_face.vits_face import ViTs_face
import loralib as lora
from config import get_config
from timm.optim import create_optimizer

# =============================================================================
# --- Self-contained Engine Functions (Adapted for ViT & TAFIM) ---

def tafim_attack(model, images, labels, eps, alpha, steps):
    """
    Implements the TAFIM / PGD attack.
    This is an iterative version of FGSM.
    """
    original_images = images.clone().detach()
    perturbed_images = images.clone().detach()

    for _ in range(steps):
        perturbed_images.requires_grad = True
        # ViT model returns a tuple (logits, features)
        logits, _ = model(perturbed_images.float(), labels)
        
        model.zero_grad()
        loss = F.cross_entropy(logits, labels)
        loss.backward()

        # Take a step
        with torch.no_grad():
            grad_sign = perturbed_images.grad.sign()
            perturbed_images = perturbed_images + alpha * grad_sign
            
            # Project back into the epsilon-ball around the original image
            eta = torch.clamp(perturbed_images - original_images, -eps, eps)
            perturbed_images = torch.clamp(original_images + eta, 0, 1)
            
    return perturbed_images.detach()


def evaluate(model, forget_loader, remain_loader, device):
    """ Fast evaluation for ViT, setting eval/train mode correctly. """
    model.eval()
    forget_correct, forget_total = 0, 0
    with torch.no_grad():
        for x, y in tqdm(forget_loader, desc="  Eval Forget Set", leave=False):
            x, y = x.to(device), y.to(device)
            logits, _ = model(x.float(), y)
            forget_correct += (logits.argmax(1) == y).sum().item()
            forget_total += y.size(0)
    forget_acc = 100 * forget_correct / forget_total if forget_total > 0 else 0
    
    remain_correct, remain_total = 0, 0
    with torch.no_grad():
        for x, y in tqdm(remain_loader, desc="  Eval Remain Set", leave=False):
            x, y = x.to(device), y.to(device)
            logits, _ = model(x.float(), y)
            remain_correct += (logits.argmax(1) == y).sum().item()
            remain_total += y.size(0)
    remain_acc = 100 * remain_correct / remain_total if remain_total > 0 else 0
    
    print(f"  -> Forget Set Accuracy: {forget_acc:.2f}%")
    print(f"  -> Remain Set Accuracy: {remain_acc:.2f}%")
    model.train()

# =============================================================================
# --- Main Script Logic ---

def parse_args():
    p = argparse.ArgumentParser(description="Task 3: ViT Selective Unlearning with TAFIM attack.")
    # Unlearning arguments
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--input_model_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--forget_epochs", type=int, default=10)
    p.add_argument("--forget_lr", type=float, default=1e-4)
    p.add_argument("--forget_ratio", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=50.0)
    p.add_argument("--BND", type=float, default=20.0)
    p.add_argument("--lora_rank", type=int, default=8)
    
    # TAFIM attack arguments
    p.add_argument("--use_tafim", action="store_true", help="Enable TAFIM attack on forget set during unlearning.")
    p.add_argument("--tafim_epsilon", type=float, default=0.03, help="Epsilon: Total perturbation budget.")
    p.add_argument("--tafim_alpha", type=float, default=0.007, help="Alpha: Step size for each iteration.")
    p.add_argument("--tafim_steps", type=int, default=10, help="Steps: Number of attack iterations.")

    # Arguments for ViT ecosystem
    p.add_argument("-w", "--workers_id", default="0", type=str)
    p.add_argument("-b", "--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("-d", "--data_mode", default="vggface2", type=str)
    p.add_argument("-n", "--net", default="ViTs", type=str)
    p.add_argument("-head", "--head", default="Softmax", type=str)
    p.add_argument("--vit_depth", type=int, default=6)
    p.add_argument("--opt", default="adamw", type=str)
    p.add_argument("--weight_decay", type=float, default=0.05); p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--loss_type", default="ArcFace", type=str); p.add_argument("--resume", type=str, default="")
    p.add_argument("--outdir", type=str, default="./temp_out"); p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("-e", "--epochs", type=int, default=1, help="Dummy argument for config compatibility")
    return p.parse_args()

def main():
    args = parse_args()
    cfg = get_config(args)
    device = cfg['DEVICE']
    gpu_ids = cfg['GPU_ID']
    print(f"→ Using device: {device}")

    if args.data_mode == "vggface2": num_classes = 540
    else: num_classes = len(datasets.ImageFolder(os.path.join(args.data_root, "train")).classes)
    
    print(f"→ Building ViTs model with LoRA rank = {args.lora_rank}")
    model = ViTs_face(
        loss_type=args.head, GPU_ID=gpu_ids, num_class=num_classes, image_size=112, 
        patch_size=8, ac_patch_size=12, pad=4, dim=cfg['EMBEDDING_SIZE'], 
        depth=args.vit_depth, heads=8, mlp_dim=2048, lora_rank=args.lora_rank
    )
    print(f"→ Loading fine-tuned model from: {args.input_model_path}")
    state_dict = torch.load(args.input_model_path, map_location="cpu", weights_only=True)
    missing_keys, _ = model.load_state_dict(state_dict, strict=False)
    print(f"  -> Loading complete. Found {len(missing_keys)} missing LoRA keys (this is expected).")
    model.to(device)

    tf = transforms.Compose([transforms.Resize((112, 112)), transforms.ToTensor()])
    full_train_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"), transform=tf)
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf)
    
    N_train, N_test = len(full_train_dataset), len(test_dataset)
    k_train, k_test = int(args.forget_ratio * N_train), int(args.forget_ratio * N_test)
    
    all_train_idxs = list(range(N_train)); random.shuffle(all_train_idxs)
    forget_train_idxs, remain_train_idxs = all_train_idxs[:k_train], all_train_idxs[k_train:]
    forget_train_loader = DataLoader(Subset(full_train_dataset, forget_train_idxs), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    remain_train_loader = DataLoader(Subset(full_train_dataset, remain_train_idxs), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    
    all_test_idxs = list(range(N_test)); random.shuffle(all_test_idxs)
    forget_test_idxs, remain_test_idxs = all_test_idxs[:k_test], all_test_idxs[k_test:]
    forget_test_loader = DataLoader(Subset(test_dataset, forget_test_idxs), batch_size=args.batch_size, num_workers=args.num_workers)
    remain_test_loader = DataLoader(Subset(test_dataset, remain_test_idxs), batch_size=args.batch_size, num_workers=args.num_workers)

    print("\n--- BASELINE PERFORMANCE of the loaded 'Expert Model' ---")
    evaluate(model, forget_test_loader, remain_test_loader, device)

    print("\n" + "#"*60); print("### Performing Selective Unlearning with ViT LoRA (TAFIM Attack) ###"); print("#"*60 + "\n")
    lora.mark_only_lora_as_trainable(model)
    print("→ LoRA adapters activated. Trainable parameters:", [n for n, p in model.named_parameters() if p.requires_grad])
    
    args.lr = args.forget_lr
    optimizer = create_optimizer(args, model)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(1, args.forget_epochs + 1):
        model.train()
        desc = f"Unlearning Epoch {epoch}/{args.forget_epochs}"
        pbar = tqdm(forget_train_loader, desc=desc)
        it_remain = iter(remain_train_loader)
        
        for inputs_forget, labels_forget in pbar:
            try:
                inputs_remain, labels_remain = next(it_remain)
            except StopIteration:
                it_remain = iter(remain_train_loader)
                inputs_remain, labels_remain = next(it_remain)

            inputs_forget, labels_forget = inputs_forget.to(device), labels_forget.to(device)
            inputs_remain, labels_remain = inputs_remain.to(device), labels_remain.to(device)
            
            # --- The main change: Use TAFIM instead of FGSM ---
            if args.use_tafim:
                inputs_forget = tafim_attack(
                    model, inputs_forget, labels_forget, 
                    eps=args.tafim_epsilon, alpha=args.tafim_alpha, steps=args.tafim_steps
                )
            
            outputs_forget, _ = model(inputs_forget.float(), labels_forget)
            outputs_remain, _ = model(inputs_remain.float(), labels_remain)
            
            loss_remain = criterion(outputs_remain, labels_remain)
            raw_forget_loss = criterion(outputs_forget, labels_forget)
            loss_forget = -F.relu(args.BND - raw_forget_loss)
            total_loss = loss_remain + args.beta * loss_forget
            
            optimizer.zero_grad(); total_loss.backward(); optimizer.step()
            pbar.set_postfix(rem_loss=f"{loss_remain.item():.4f}", fgt_loss=f"{loss_forget.item():.4f}")
        
        print(f"\n--- After Epoch {epoch} ---")
        evaluate(model, forget_test_loader, remain_test_loader, device)

    print("\n→ Process complete.")
    os.makedirs(args.output_dir, exist_ok=True)
    final_state_dict = lora.lora_state_dict(model)
    final_save_path = os.path.join(args.output_dir, "unlearned_vit_tafim_lora.pth")
    torch.save(final_state_dict, final_save_path)
    print(f"✅ Final unlearned LoRA adapters saved to: {final_save_path}")

if __name__ == "__main__":
    main()