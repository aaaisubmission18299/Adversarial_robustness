# import os
# import random
# import argparse
# import math
# import torch
# import torch.nn as nn
# import torch.optim as optim
# import torch.nn.functional as F
# from torch.utils.data import DataLoader, Subset
# import torchvision.transforms as transforms
# import torchvision.datasets as datasets
# import torchvision.models as models
# from tqdm import tqdm

# def fgsm_attack(model, images, labels, eps):
#     images_adv = images.clone().detach().requires_grad_(True)
#     logits = model(images_adv)
#     loss = F.cross_entropy(logits, labels)
#     model.zero_grad()
#     loss.backward()
#     grad_sign = images_adv.grad.data.sign()
#     return torch.clamp(images_adv + eps * grad_sign, 0, 1).detach()

# def evaluate(model, forget_loader, remain_loader, device, fgsm_eps=0.02, attack_fraction=1.0):
#     model.eval()

#     # Joint Forget Set Accuracy: 80% clean, 20% FGSM
#     forget_correct, forget_total = 0, 0
#     for x, y in tqdm(forget_loader, desc="  Eval Forget Set (Joint)"):
#         x, y = x.to(device), y.to(device)
#         batch_size = x.size(0)
#         indices = torch.randperm(batch_size, device=device)
#         n_attack = int(batch_size * attack_fraction)
#         attack_idx = indices[:n_attack]
#         clean_idx = indices[n_attack:]

#         # Clean subset
#         x_clean, y_clean = x[clean_idx], y[clean_idx]
#         if x_clean.shape[0] > 0:
#             with torch.no_grad():
#                 preds_clean = model(x_clean).argmax(1)
#             forget_correct += (preds_clean == y_clean).sum().item()
#             forget_total += y_clean.size(0)

#         # Attack subset
#         x_attack, y_attack = x[attack_idx], y[attack_idx]
#         if x_attack.shape[0] > 0:
#             x_attack_adv = fgsm_attack(model, x_attack, y_attack, fgsm_eps)
#             with torch.no_grad():
#                 preds_attack = model(x_attack_adv).argmax(1)
#             forget_correct += (preds_attack == y_attack).sum().item()
#             forget_total += y_attack.size(0)

#     forget_acc = 100 * forget_correct / forget_total if forget_total > 0 else 0

#     # Remain Set (always clean)
#     remain_correct, remain_total = 0, 0
#     with torch.no_grad():
#         for x, y in tqdm(remain_loader, desc="  Eval Remain Set (Clean)"):
#             x, y = x.to(device), y.to(device)
#             preds = model(x).argmax(1)
#             remain_correct += (preds == y).sum().item()
#             remain_total += y.size(0)
#     remain_acc = 100 * remain_correct / remain_total if remain_total > 0 else 0

#     print(f"  -> Forget Set Accuracy: {forget_acc:.2f}% (Attack)")
#     print(f"  -> Remain Set Accuracy: {remain_acc:.2f}% (Clean)")
#     model.train()


# class LoraLinear(nn.Module):
#     def __init__(self, original_linear, rank, alpha):
#         super().__init__()
#         self.linear = original_linear
#         self.rank, self.alpha = rank, alpha
#         device, dtype = original_linear.weight.device, original_linear.weight.dtype
#         self.lora_A = nn.Parameter(torch.zeros((rank, original_linear.in_features), device=device, dtype=dtype))
#         self.lora_B = nn.Parameter(torch.zeros((original_linear.out_features, rank), device=device, dtype=dtype))
#         nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        
#     def forward(self, x):
#         original_output = self.linear(x)
#         lora_output = (x @ self.lora_A.T) @ self.lora_B.T
#         return original_output + (self.alpha / self.rank) * lora_output

# def parse_args():
#     p = argparse.ArgumentParser(description="Task 3: Load a fine-tuned model and perform selective unlearning.")
#     p.add_argument("--data_root", type=str, required=True)
#     p.add_argument("--input_model_path", type=str, required=True, help="Path to the fine-tuned model from Task 1.")
#     p.add_argument("--output_dir", type=str, required=True)
#     p.add_argument("--device", type=str, default="cuda:0")
#     p.add_argument("--batch_size", type=int, default=128)
#     p.add_argument("--num_workers", type=int, default=8)
#     p.add_argument("--forget_epochs", type=int, default=10)
#     p.add_argument("--forget_lr", type=float, default=1e-4)
#     p.add_argument("--forget_ratio", type=float, default=1.0)
#     p.add_argument("--fgsm_eps", type=float, default=0.02)
#     p.add_argument("--beta", type=float, default=50.0, help="Aggressive weight for the forgetting loss.")
#     p.add_argument("--BND", type=float, default=20.0)
#     p.add_argument("--lora_rank", type=int, default=8)
#     p.add_argument("--lora_alpha", type=int, default=16)
    
#     return p.parse_args()

# def main():
#     args = parse_args()
#     device = torch.device(args.device if torch.cuda.is_available() else "cpu")
#     print(f"→ Using device: {device}")

#     temp_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"))
#     num_classes = len(temp_dataset.classes)
    
#     # --- Load the Expert Model from Task 1 ---
#     print(f"→ Loading expert model from: {args.input_model_path}")
#     model = models.resnet50(weights=None)
#     model.fc = nn.Linear(model.fc.in_features, num_classes)
#     model.load_state_dict(torch.load(args.input_model_path, map_location=device))
#     model.to(device)

#     # --- Create Dataloaders for Forget/Remain Sets ---
#     tf_train = transforms.Compose([
#         transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
#         transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
#     ])
#     tf_test = transforms.Compose([
#         transforms.Resize((224, 224)), transforms.ToTensor(),
#         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
#     ])
#     full_train_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"), transform=tf_train)
#     test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_test)
    
#     N_train, N_test = len(full_train_dataset), len(test_dataset)
#     k_train, k_test = int(args.forget_ratio * N_train), int(args.forget_ratio * N_test)
    
#     all_train_idxs = list(range(N_train)); random.shuffle(all_train_idxs)
#     forget_train_idxs, remain_train_idxs = all_train_idxs[:k_train], all_train_idxs[k_train:]
#     forget_train_loader = DataLoader(Subset(full_train_dataset, forget_train_idxs), batch_size=max(1, args.batch_size // 2), shuffle=True, num_workers=args.num_workers)
#     remain_train_loader = DataLoader(Subset(full_train_dataset, remain_train_idxs), batch_size=max(1, args.batch_size // 2), shuffle=True, num_workers=args.num_workers)
    
#     all_test_idxs = list(range(N_test)); random.shuffle(all_test_idxs)
#     forget_test_idxs, remain_test_idxs = all_test_idxs[:k_test], all_test_idxs[k_test:]
#     forget_test_loader = DataLoader(Subset(test_dataset, forget_test_idxs), batch_size=args.batch_size, num_workers=args.num_workers)
#     remain_test_loader = DataLoader(Subset(test_dataset, remain_test_idxs), batch_size=args.batch_size, num_workers=args.num_workers)

#     print("\n--- BASELINE PERFORMANCE of the loaded 'Expert Model' ---")
#     evaluate(model, forget_test_loader, remain_test_loader, device, fgsm_eps=args.fgsm_eps)

#     # --- Prepare model for unlearning ---
#     print("\n" + "#"*60); print("### Performing Selective Unlearning with Manual LoRA ###"); print("#"*60 + "\n")
#     for param in model.parameters():
#         param.requires_grad = False
#     model.fc = LoraLinear(model.fc, rank=args.lora_rank, alpha=args.lora_alpha).to(device)
#     model.fc.lora_A.requires_grad = True
#     model.fc.lora_B.requires_grad = True
#     print("→ LoRA adapters attached manually. Trainable parameters:", [n for n, p in model.named_parameters() if p.requires_grad])
    
#     optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.forget_lr)
#     criterion = nn.CrossEntropyLoss()
    
#     for epoch in range(1, args.forget_epochs + 1):
#         model.train()
#         desc = f"Unlearning Epoch {epoch}/{args.forget_epochs}"
#         pbar = tqdm(forget_train_loader, desc=desc)
#         it_remain = iter(remain_train_loader)
        
#         for inputs_forget, labels_forget in pbar:
#             try:
#                 inputs_remain, labels_remain = next(it_remain)
#             except StopIteration:
#                 it_remain = iter(remain_train_loader)
#                 inputs_remain, labels_remain = next(it_remain)

#             inputs_forget = inputs_forget.to(device)
#             labels_forget = labels_forget.to(device)
#             inputs_remain = inputs_remain.to(device)
#             labels_remain = labels_remain.to(device)

#             # # --- 80-20 split for forget set: 80% CE, 20% custom forget loss includes 2 losses only not for robustness loss ---
#             # batch_size = inputs_forget.size(0)
#             # indices = torch.randperm(batch_size, device=device)
#             # n_clean = int(0.6 * batch_size)
#             # clean_idx = indices[:n_clean]
#             # attack_idx = indices[n_clean:]

#             # # 80% clean - use CE
#             # forget_imgs_clean = inputs_forget[clean_idx]
#             # forget_labels_clean = labels_forget[clean_idx]
#             # loss_forget_clean = criterion(model(forget_imgs_clean), forget_labels_clean) if forget_imgs_clean.shape[0] > 0 else 0.0

#             # # 20% FGSM - use CE
#             # forget_imgs_attack = inputs_forget[attack_idx]
#             # forget_labels_attack = labels_forget[attack_idx]
#             # if forget_imgs_attack.shape[0] > 0:
#             #     fgsm_adv_imgs = fgsm_attack(model, forget_imgs_attack, forget_labels_attack, args.fgsm_eps)
#             #     outputs_attack = model(fgsm_adv_imgs)
#             #     raw_forget_loss_attack = criterion(outputs_attack, forget_labels_attack)
#             #     loss_forget_attack = -F.relu(args.BND - raw_forget_loss_attack)
#             # else:
#             #     loss_forget_attack = 0.0

#             # # Remain set logic unchanged
#             # outputs_remain = model(inputs_remain)
#             # loss_remain = criterion(outputs_remain, labels_remain)

#             # total_loss = loss_remain + args.beta * (loss_forget_clean + loss_forget_attack)
#             #losses =3 all 3 losses hand in hand with combined effect in forget set
#             batch_size = inputs_forget.size(0)
#             indices = torch.randperm(batch_size, device=device)
#             n_clean = int(0.5 * batch_size)
#             n_attack_forget = int(0.1 * batch_size)
#             n_attack_robust = batch_size - n_clean - n_attack_forget  # ensures sum to batch_size

#             clean_idx = indices[:n_clean]
#             attack_forget_idx = indices[n_clean:n_clean + n_attack_forget]
#             attack_robust_idx = indices[n_clean + n_attack_forget:]

#             # 80% clean - use CE
#             forget_imgs_clean = inputs_forget[clean_idx]
#             forget_labels_clean = labels_forget[clean_idx]
#             loss_forget_clean = criterion(model(forget_imgs_clean), forget_labels_clean) if forget_imgs_clean.shape[0] > 0 else 0.0

#             # 10% FGSM - negative ReLU (hard forgetting)
#             forget_imgs_attack_forget = inputs_forget[attack_forget_idx]
#             forget_labels_attack_forget = labels_forget[attack_forget_idx]
#             if forget_imgs_attack_forget.shape[0] > 0:
#                 fgsm_forget_imgs = fgsm_attack(model, forget_imgs_attack_forget, forget_labels_attack_forget, args.fgsm_eps)
#                 outputs_attack_forget = model(fgsm_forget_imgs)
#                 raw_loss_forget = criterion(outputs_attack_forget, forget_labels_attack_forget)
#                 loss_attack_forget = -F.relu(args.BND - raw_loss_forget)
#             else:
#                 loss_attack_forget = 0.0

#             # 10% FGSM - multi-objective (soft forgetting & robustness)
#             forget_imgs_attack_robust = inputs_forget[attack_robust_idx]
#             forget_labels_attack_robust = labels_forget[attack_robust_idx]
#             lambda_ = 0.2  # adjust 0 (robust) <--> 1 (forget)
#             if forget_imgs_attack_robust.shape[0] > 0:
#                 fgsm_robust_imgs = fgsm_attack(model, forget_imgs_attack_robust, forget_labels_attack_robust, args.fgsm_eps)
#                 outputs_attack_robust = model(fgsm_robust_imgs)
#                 raw_loss_robust = criterion(outputs_attack_robust, forget_labels_attack_robust)
#                 loss_attack_robust = lambda_ * (-F.relu(args.BND - raw_loss_robust)) + (1 - lambda_) * raw_loss_robust
#             else:
#                 loss_attack_robust = 0.0

#             # Remain set (always clean)
#             outputs_remain = model(inputs_remain)
#             loss_remain = criterion(outputs_remain, labels_remain)

#             # Total loss
#             total_loss = loss_remain + args.beta * (loss_forget_clean + loss_attack_forget + loss_attack_robust)


#             optimizer.zero_grad()
#             total_loss.backward()
#             optimizer.step()
#             pbar.set_postfix(
#                 remain_loss=loss_remain.item(),
#                 forget_loss_clean=loss_forget_clean if isinstance(loss_forget_clean, float) else loss_forget_clean.item(),
#                 forget_loss_attack=loss_attack_forget if isinstance(loss_attack_forget, float) else loss_attack_forget.item(),
#                 forget_loss_robust=loss_attack_robust if isinstance(loss_attack_robust, float) else loss_attack_robust.item()
#             )

#         print(f"\n--- After Epoch {epoch} ---")
#         evaluate(model, forget_test_loader, remain_test_loader, device, fgsm_eps=args.fgsm_eps, attack_fraction=1.0)

#     print("\n→ Process complete.")
#     os.makedirs(args.output_dir, exist_ok=True)
#     torch.save(model.state_dict(), os.path.join(args.output_dir, "unlearned_model_final.pth"))
#     print(f"✅ Final unlearned model saved to: {os.path.join(args.output_dir, 'unlearned_model_final.pth')}")

#     print("\n--- Final Evaluation on Forget Set (FGSM) ---")
#     evaluate(model, forget_test_loader, remain_test_loader, device,  fgsm_eps=args.fgsm_eps)

# if __name__ == "__main__":
#     main()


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

def evaluate(model, forget_loader, remain_loader, device, fgsm_eps=0.02, attack_fraction=1.0):
    model.eval()

    # Forget Set: All attacked if attack_fraction=1.0
    forget_correct, forget_total = 0, 0
    for x, y in tqdm(forget_loader, desc="  Eval Forget Set (All Attacked)"):
        x, y = x.to(device), y.to(device)
        batch_size = x.size(0)
        indices = torch.randperm(batch_size, device=device)
        n_attack = int(batch_size * attack_fraction)
        attack_idx = indices[:n_attack]
        clean_idx = indices[n_attack:]

        # Clean subset (will be empty if attack_fraction=1.0)
        x_clean, y_clean = x[clean_idx], y[clean_idx]
        if x_clean.shape[0] > 0:
            with torch.no_grad():
                preds_clean = model(x_clean).argmax(1)
            forget_correct += (preds_clean == y_clean).sum().item()
            forget_total += y_clean.size(0)

        # Attack subset (should be all images if attack_fraction=1.0)
        x_attack, y_attack = x[attack_idx], y[attack_idx]
        if x_attack.shape[0] > 0:
            x_attack_adv = fgsm_attack(model, x_attack, y_attack, fgsm_eps)
            with torch.no_grad():
                preds_attack = model(x_attack_adv).argmax(1)
            forget_correct += (preds_attack == y_attack).sum().item()
            forget_total += y_attack.size(0)

    forget_acc = 100 * forget_correct / forget_total if forget_total > 0 else 0

    # Remain Set (always clean)
    remain_correct, remain_total = 0, 0
    with torch.no_grad():
        for x, y in tqdm(remain_loader, desc="  Eval Remain Set (Clean)"):
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(1)
            remain_correct += (preds == y).sum().item()
            remain_total += y.size(0)
    remain_acc = 100 * remain_correct / remain_total if remain_total > 0 else 0

    print(f"  -> Forget Set Accuracy: {forget_acc:.2f}% (FGSM Attack)")
    print(f"  -> Remain Set Accuracy: {remain_acc:.2f}% (Clean)")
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
        original_output = self.linear(x)
        lora_output = (x @ self.lora_A.T) @ self.lora_B.T
        return original_output + (self.alpha / self.rank) * lora_output

def parse_args():
    p = argparse.ArgumentParser(description="Task 3: Load a fine-tuned model and perform selective unlearning.")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--input_model_path", type=str, required=True, help="Path to the fine-tuned model from Task 1.")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:5")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--forget_epochs", type=int, default=10)
    p.add_argument("--forget_lr", type=float, default=1e-4)
    p.add_argument("--forget_ratio", type=float, default=0.2)
    p.add_argument("--fgsm_eps", type=float, default=0.02)
    p.add_argument("--beta", type=float, default=10.0, help="Aggressive weight for the forgetting loss.")
    p.add_argument("--BND", type=float, default=5.0)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"→ Using device: {device}")

    temp_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"))
    num_classes = len(temp_dataset.classes)
    
    # --- Load the Expert Model from Task 1 ---
    print(f"→ Loading expert model from: {args.input_model_path}")
    model = models.resnet50(weights=None)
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
    evaluate(model, forget_test_loader, remain_test_loader, device, fgsm_eps=args.fgsm_eps, attack_fraction=1.0)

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

            inputs_forget = inputs_forget.to(device)
            labels_forget = labels_forget.to(device)
            inputs_remain = inputs_remain.to(device)
            labels_remain = labels_remain.to(device)

            batch_size = inputs_forget.size(0)
            indices = torch.randperm(batch_size, device=device)
            n_clean = int(0.5 * batch_size)
            n_attack_forget = int(0.1 * batch_size)
            n_attack_robust = batch_size - n_clean - n_attack_forget

            clean_idx = indices[:n_clean]
            attack_forget_idx = indices[n_clean:n_clean + n_attack_forget]
            attack_robust_idx = indices[n_clean + n_attack_forget:]

            # Clean loss
            forget_imgs_clean = inputs_forget[clean_idx]
            forget_labels_clean = labels_forget[clean_idx]
            loss_forget_clean = criterion(model(forget_imgs_clean), forget_labels_clean) if forget_imgs_clean.shape[0] > 0 else 0.0

            # Forget loss (hard forgetting)
            forget_imgs_attack_forget = inputs_forget[attack_forget_idx]
            forget_labels_attack_forget = labels_forget[attack_forget_idx]
            if forget_imgs_attack_forget.shape[0] > 0:
                fgsm_forget_imgs = fgsm_attack(model, forget_imgs_attack_forget, forget_labels_attack_forget, args.fgsm_eps)
                outputs_attack_forget = model(fgsm_forget_imgs)
                raw_loss_forget = criterion(outputs_attack_forget, forget_labels_attack_forget)
                loss_attack_forget = -F.relu(args.BND - raw_loss_forget)
            else:
                loss_attack_forget = 0.0

            # Robustness loss (soft forgetting & robustness)
            forget_imgs_attack_robust = inputs_forget[attack_robust_idx]
            forget_labels_attack_robust = labels_forget[attack_robust_idx]
            lambda_ = 0.2
            if forget_imgs_attack_robust.shape[0] > 0:
                fgsm_robust_imgs = fgsm_attack(model, forget_imgs_attack_robust, forget_labels_attack_robust, args.fgsm_eps)
                outputs_attack_robust = model(fgsm_robust_imgs)
                raw_loss_robust = criterion(outputs_attack_robust, forget_labels_attack_robust)
                loss_attack_robust = lambda_ * (-F.relu(args.BND - raw_loss_robust)) + (1 - lambda_) * raw_loss_robust
            else:
                loss_attack_robust = 0.0

            outputs_remain = model(inputs_remain)
            loss_remain = criterion(outputs_remain, labels_remain)

            total_loss = loss_remain + args.beta * (loss_forget_clean + loss_attack_forget + loss_attack_robust)

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            pbar.set_postfix(
                remain_loss=loss_remain.item(),
                forget_loss_clean=loss_forget_clean if isinstance(loss_forget_clean, float) else loss_forget_clean.item(),
                forget_loss_attack=loss_attack_forget if isinstance(loss_attack_forget, float) else loss_attack_forget.item(),
                forget_loss_robust=loss_attack_robust if isinstance(loss_attack_robust, float) else loss_attack_robust.item()
            )

        print(f"\n--- After Epoch {epoch} ---")
        evaluate(model, forget_test_loader, remain_test_loader, device, fgsm_eps=args.fgsm_eps, attack_fraction=1.0)

    print("\n→ Process complete.")
    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.output_dir, "unlearned_model_final.pth"))
    print(f"✅ Final unlearned model saved to: {os.path.join(args.output_dir, 'unlearned_model_final.pth')}")

    print("\n--- Final Evaluation on Forget Set (FGSM) ---")
    evaluate(model, forget_test_loader, remain_test_loader, device, fgsm_eps=args.fgsm_eps, attack_fraction=1.0)

if __name__ == "__main__":
    main()
