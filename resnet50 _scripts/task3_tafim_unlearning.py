# FILE: task3_tafim_unlearning.py (Final, High-Performance, GPU-Corrected Version)

import os, random, argparse, math, copy
import torch, torch.nn as nn, torch.optim as optim, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms, torchvision.datasets as datasets, torchvision.models as models
from tqdm import tqdm

# Make sure this imports from your robust attacks.py file
from attacks import tafim_attack

# =============================================================================
# --- Manual LoRA Layer with EFFICIENT and GPU-AWARE implementation ---
class LoraLinear(nn.Module):
    def __init__(self, original_linear, rank, alpha):
        super().__init__()
        self.linear = original_linear
        self.rank, self.alpha = rank, alpha
        
        # Inherit device and dtype from the original layer to prevent mismatches
        device, dtype = original_linear.weight.device, original_linear.weight.dtype
        
        self.lora_A = nn.Parameter(torch.zeros((rank, original_linear.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((original_linear.out_features, rank), device=device, dtype=dtype))
        
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        
    def forward(self, x):
        # Original, frozen path
        original_output = self.linear(x)
        
        # --- THIS IS THE HIGH-PERFORMANCE FIX ---
        # Efficient LoRA path: projects down then up, no transposing the input batch
        lora_output = (x @ self.lora_A.T) @ self.lora_B.T
        
        # Combine and scale
        return original_output + (self.alpha / self.rank) * lora_output

# =============================================================================
# --- Engine function for evaluation ---
def evaluate(model, forget_loader, remain_loader, device):
    model.eval()
    forget_correct, forget_total, remain_correct, remain_total = 0, 0, 0, 0
    with torch.no_grad():
        for x, y in tqdm(forget_loader, desc="  Eval Forget Set", leave=False):
            x, y = x.to(device), y.to(device)
            forget_correct += (model(x).argmax(1) == y).sum().item()
            forget_total += y.size(0)
    with torch.no_grad():
        for x, y in tqdm(remain_loader, desc="  Eval Remain Set", leave=False):
            x, y = x.to(device), y.to(device)
            remain_correct += (model(x).argmax(1) == y).sum().item()
            remain_total += y.size(0)
            
    forget_acc = 100 * forget_correct / forget_total if forget_total > 0 else 0
    remain_acc = 100 * remain_correct / remain_total if remain_total > 0 else 0
    print(f"  -> Forget Set Accuracy: {forget_acc:.2f}%")
    print(f"  -> Remain Set Accuracy: {remain_acc:.2f}%")
    model.train()

# =============================================================================
# --- Main Script Logic ---
def parse_args():
    # (The parser from your script is fine)
    p = argparse.ArgumentParser(description="Task 3: Unlearning with TAFIM attack.")
    p.add_argument("--data_root", type=str, required=True); p.add_argument("--input_model_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True); p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch_size", type=int, default=128); p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--forget_epochs", type=int, default=10); p.add_argument("--forget_lr", type=float, default=1e-4)
    p.add_argument("--forget_ratio", type=float, default=0.1); p.add_argument("--beta", type=float, default=2.0)
    p.add_argument("--BND", type=float, default=3.0); p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=16)
    p.add_argument("--use_tafim", action="store_true")
    p.add_argument("--tafim_eps", type=float, default=0.03)
    p.add_argument("--tafim_steps", type=int, default=10)
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"→ Using device: {device}")

    # Dataset and Model Loading
    temp_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"))
    num_classes = len(temp_dataset.classes)
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(args.input_model_path, map_location=device))
    model.to(device)
    
    # Dataloader setup
    tf_unnormalized = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    tf_normalized = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    train_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"), transform=tf_unnormalized)
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_normalized)
    N_train, N_test = len(train_dataset), len(test_dataset)
    k_train, k_test = int(args.forget_ratio * N_train), int(args.forget_ratio * N_test)
    all_train_idxs, all_test_idxs = list(range(N_train)), list(range(N_test)); random.shuffle(all_train_idxs); random.shuffle(all_test_idxs)
    forget_train_idxs, remain_train_idxs = all_train_idxs[:k_train], all_train_idxs[k_train:]
    forget_test_idxs, remain_test_idxs = all_test_idxs[:k_test], all_test_idxs[k_test:]
    forget_train_loader = DataLoader(Subset(train_dataset, forget_train_idxs), batch_size=max(1, args.batch_size // 2), shuffle=True)
    remain_train_loader = DataLoader(Subset(train_dataset, remain_train_idxs), batch_size=max(1, args.batch_size // 2), shuffle=True)
    forget_test_loader = DataLoader(Subset(test_dataset, forget_test_idxs), batch_size=args.batch_size, num_workers=args.num_workers)
    remain_test_loader = DataLoader(Subset(test_dataset, remain_test_idxs), batch_size=args.batch_size, num_workers=args.num_workers)

    print("\n--- BASELINE PERFORMANCE ---"); evaluate(model, forget_test_loader, remain_test_loader, device)

    # Prepare for unlearning
    print("\n" + "#"*60); print("### Performing Selective Unlearning with TAFIM ###"); print("#"*60 + "\n")
    for param in model.parameters(): param.requires_grad = False
    
    # --- THIS IS THE GPU FIX ---
    # Replace the fc layer, then move the whole model back to the GPU
    model.fc = LoraLinear(model.fc, rank=args.lora_rank, alpha=args.lora_alpha)
    model.to(device)
    # --- END OF FIX ---
    
    model.fc.lora_A.requires_grad = True; model.fc.lora_B.requires_grad = True
    print("→ LoRA adapters attached manually. Trainable parameters:", [n for n, p in model.named_parameters() if p.requires_grad])
    
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.forget_lr)
    criterion = nn.CrossEntropyLoss()
    normalize_for_model = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])

    # Unlearning Loop
    for epoch in range(1, args.forget_epochs + 1):
        model.train()
        desc = f"Unlearning Epoch {epoch}/{args.forget_epochs}"
        pbar = tqdm(forget_train_loader, desc=desc)
        it_remain = iter(remain_train_loader)
        for inputs_forget, labels_forget in pbar:
            try: inputs_remain, labels_remain = next(it_remain)
            except StopIteration: it_remain = iter(remain_train_loader); inputs_remain, labels_remain = next(it_remain)
            
            inputs_forget, labels_forget = inputs_forget.to(device), labels_forget.to(device)
            inputs_remain, labels_remain = inputs_remain.to(device), labels_remain.to(device)
            
            if args.use_tafim:
                model_for_attack = copy.deepcopy(model)
                attacked_inputs_forget = tafim_attack(
                    model_for_attack, inputs_forget, labels_forget, normalize_for_model, 
                    eps=args.tafim_eps, steps=args.tafim_steps
                )
            else:
                attacked_inputs_forget = inputs_forget

            outputs_forget = model(normalize_for_model(attacked_inputs_forget))
            outputs_remain = model(normalize_for_model(inputs_remain))
            
            loss_remain = criterion(outputs_remain, labels_remain)
            raw_forget_loss = criterion(outputs_forget, labels_forget)
            loss_forget = -F.relu(args.BND - raw_forget_loss) # This is a FORGETTING loss
            total_loss = loss_remain + args.beta * loss_forget
            
            optimizer.zero_grad(); total_loss.backward(); optimizer.step()
            pbar.set_postfix(rem_loss=loss_remain.item(), fgt_loss=loss_forget.item())
        
        print(f"\n--- After Epoch {epoch} ---"); evaluate(model, forget_test_loader, remain_test_loader, device)

    print("\n→ Process complete.")
    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.output_dir, "unlearned_model_tafim.pth"))
    print(f"✅ Final TAFIM-unlearned model saved to: {os.path.join(args.output_dir, 'unlearned_model_tafim.pth')}")

if __name__ == "__main__":
    main()