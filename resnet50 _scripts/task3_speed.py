# FILE: task3_selective_unlearning.py (Final, High-Performance, Self-Contained)

import os
import random
import argparse
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
from tqdm import tqdm


def fgsm_attack(model, images, labels, eps):
    images_adv = images.clone().detach().requires_grad_(True)
    logits = model(images_adv)
    loss = F.cross_entropy(logits, labels)
    model.zero_grad()
    loss.backward()
    grad_sign = images_adv.grad.data.sign()
    return torch.clamp(images_adv + eps * grad_sign, 0, 1).detach()

def evaluate(model, forget_loader, remain_loader, device, use_fgsm=True):

     model.eval()
    
     # Evaluate Forget Set
     forget_correct, forget_total = 0, 0
     with torch.no_grad():
         for x, y in tqdm(forget_loader, desc="  Eval Forget Set"):
             x, y = x.to(device), y.to(device)
             forget_correct += (model(x).argmax(1) == y).sum().item()
             forget_total += y.size(0)
     forget_acc = 100 * forget_correct / forget_total if forget_total > 0 else 0
    
#     # Evaluate Remain Set
     remain_correct, remain_total = 0, 0
     with torch.no_grad():
         for x, y in tqdm(remain_loader, desc="  Eval Remain Set"):
             x, y = x.to(device), y.to(device)
             remain_correct += (model(x).argmax(1) == y).sum().item()
             remain_total += y.size(0)
     remain_acc = 100 * remain_correct / remain_total if remain_total > 0 else 0
    
     print(f"  -> Forget Set Accuracy: {forget_acc:.2f}%")
     print(f"  -> Remain Set Accuracy: {remain_acc:.2f}%")
    
#     # IMPORTANT: Set the model back to training mode for the next loop.
     model.train()

class LoraLinear(nn.Module):
    def __init__(self, original_linear, rank, alpha):
        super().__init__()
        self.linear = original_linear
        self.rank, self.alpha = rank, alpha
        device, dtype = original_linear.weight.device, original_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.zeros((rank, original_linear.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((original_linear.out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        
    def forward(self, x):
        # Original, frozen path (very fast)
        original_output = self.linear(x)
        
        # Efficient LoRA path (projects down then up, very fast)
        lora_output = (x @ self.lora_A.T) @ self.lora_B.T
        
        # Combine and scale
        return original_output + (self.alpha / self.rank) * lora_output


def parse_args():
    p = argparse.ArgumentParser(description="Task 3: Load a fine-tuned model and perform selective unlearning.")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--input_model_path", type=str, required=True, help="Path to the fine-tuned model from Task 1.")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--forget_epochs", type=int, default=10)
    p.add_argument("--forget_lr", type=float, default=1e-4)
    p.add_argument("--forget_ratio", type=float, default=0.1)
    p.add_argument("--use_fgsm", action="store_true", help="Enable FGSM attack on forget set during unlearning.")
    p.add_argument("--fgsm_eps", type=float, default=0.02)
    p.add_argument("--beta", type=float, default=50.0, help="Aggressive weight for the forgetting loss.")
    p.add_argument("--BND", type=float, default=20.0)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=16)
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"→ Using device: {device}")

    temp_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"))
    num_classes = len(temp_dataset.classes)
    
    # --- Load the Expert Model from Task 1 ---
    print(f"→ Loading expert model from: {args.input_model_path}")
    model = models.resnet50(weights=None) # Start with an uninitialized model structure
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(args.input_model_path, map_location=device))
    model.to(device)

    # --- Create Dataloaders for Forget/Remain Sets ---
    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_test = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    full_train_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"), transform=tf_train)
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_test)
    
    # Create random forget/remain splits for training and testing
    N_train, N_test = len(full_train_dataset), len(test_dataset)
    k_train, k_test = int(args.forget_ratio * N_train), int(args.forget_ratio * N_test)
    
    all_train_idxs = list(range(N_train)); random.shuffle(all_train_idxs)
    forget_train_idxs, remain_train_idxs = all_train_idxs[:k_train], all_train_idxs[k_train:]
    forget_train_loader = DataLoader(Subset(full_train_dataset, forget_train_idxs), batch_size=max(1, args.batch_size // 2), shuffle=True, num_workers=args.num_workers)
    remain_train_loader = DataLoader(Subset(full_train_dataset, remain_train_idxs), batch_size=max(1, args.batch_size // 2), shuffle=True, num_workers=args.num_workers)
    
    all_test_idxs = list(range(N_test)); random.shuffle(all_test_idxs)
    forget_test_idxs, remain_test_idxs = all_test_idxs[:k_test], all_test_idxs[k_test:]
    forget_test_loader = DataLoader(Subset(test_dataset, forget_test_idxs), batch_size=args.batch_size, num_workers=args.num_workers)
    remain_test_loader = DataLoader(Subset(test_dataset, remain_test_idxs), batch_size=args.batch_size, num_workers=args.num_workers)

    print("\n--- BASELINE PERFORMANCE of the loaded 'Expert Model' ---")
    evaluate(model, forget_test_loader, remain_test_loader, device)

    # --- Prepare model for unlearning ---
    print("\n" + "#"*60); print("### Performing Selective Unlearning with Manual LoRA ###"); print("#"*60 + "\n")
    for param in model.parameters():
        param.requires_grad = False
    model.fc = LoraLinear(model.fc, rank=args.lora_rank, alpha=args.lora_alpha).to(device)
    model.fc.lora_A.requires_grad = True
    model.fc.lora_B.requires_grad = True
    print("→ LoRA adapters attached manually. Trainable parameters:", [n for n, p in model.named_parameters() if p.requires_grad])
    
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.forget_lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(1, args.forget_epochs + 1):
        model.train() # Ensure model is in train mode for the epoch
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
            
            if args.use_fgsm:
                inputs_forget = fgsm_attack(model, inputs_forget, labels_forget, args.fgsm_eps)
            
            outputs_forget = model(inputs_forget)
            outputs_remain = model(inputs_remain)
            
            loss_remain = criterion(outputs_remain, labels_remain)
            raw_forget_loss = criterion(outputs_forget, labels_forget)
            #loss_forget = -F.relu(raw_forget_loss -args.BND)
            
           
            loss_forget = -F.relu(args.BND - raw_forget_loss)
            #total_loss = loss_remain + args.beta * loss_forget
            total_loss = loss_remain + args.beta * loss_forget
            
            optimizer.zero_grad(); total_loss.backward(); optimizer.step()
            pbar.set_postfix(remain_loss=loss_remain.item(), forget_loss=loss_forget.item())
        
        print(f"\n--- After Epoch {epoch} ---")
        #evaluate(model, forget_test_loader, remain_test_loader, device)
        evaluate(model, forget_test_loader, remain_test_loader, device, use_fgsm=True, fgsm_eps=args.fgsm_eps)

    print("\n→ Process complete.")
    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.output_dir, "unlearned_model_final.pth"))
    print(f"✅ Final unlearned model saved to: {os.path.join(args.output_dir, 'unlearned_model_final.pth')}")

if __name__ == "__main__":
    main()
print("\n--- Final Evaluation on Attacked Forget Set ---")
evaluate(model, forget_test_loader, remain_test_loader, device, use_fgsm=True, fgsm_eps=args.fgsm_eps)



# def evaluate(model, forget_loader, remain_loader, device, use_fgsm=True, fgsm_eps=0.02):
#     model.eval()

#     # Forget set
#     forget_correct, forget_total = 0, 0
#     for x, y in tqdm(forget_loader, desc="  Eval Forget Set"):
#         x, y = x.to(device), y.to(device)
#         if use_fgsm:
#             x.requires_grad = True
#             outputs = model(x)
#             loss = F.cross_entropy(outputs, y)
#             model.zero_grad()
#             loss.backward()
#             x = x + fgsm_eps * x.grad.sign()
#             x = torch.clamp(x, 0, 1).detach()

#         preds = model(x).argmax(1)
#         forget_correct += (preds == y).sum().item()
#         forget_total += y.size(0)

#     forget_acc = 100 * forget_correct / forget_total if forget_total > 0 else 0

#     # Remain set (always clean)
#     remain_correct, remain_total = 0, 0
#     for x, y in tqdm(remain_loader, desc="  Eval Remain Set"):
#         x, y = x.to(device), y.to(device)
#         preds = model(x).argmax(1)
#         remain_correct += (preds == y).sum().item()
#         remain_total += y.size(0)

#     remain_acc = 100 * remain_correct / remain_total if remain_total > 0 else 0

#     tag = "(FGSM)" if use_fgsm else "(Clean)"
#     print(f"  -> Forget Set Accuracy: {forget_acc:.2f}% {tag}")
#     print(f"  -> Remain Set Accuracy: {remain_acc:.2f}% (Clean)")

#     model.train()

# =============================================================================