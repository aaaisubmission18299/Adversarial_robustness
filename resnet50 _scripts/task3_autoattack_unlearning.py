import os, random, argparse, math
import torch, torch.nn as nn, torch.optim as optim, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms, torchvision.datasets as datasets, torchvision.models as models
from tqdm import tqdm
from autoattack import AutoAttack

# -------------------------------
# LoRA Linear Adapter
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
        return self.linear(x) + (self.alpha / self.rank) * ((x @ self.lora_A.T) @ self.lora_B.T)

# -------------------------------
def evaluate(model, forget_loader, remain_loader, device):
    model.eval()
    forget_correct, forget_total, remain_correct, remain_total = 0, 0, 0, 0
    with torch.no_grad():
        for x, y in tqdm(forget_loader, desc="  Eval Forget Set", leave=False):
            x, y = x.to(device), y.to(device)
            forget_correct += (model(x).argmax(1) == y).sum().item()
            forget_total += y.size(0)
        for x, y in tqdm(remain_loader, desc="  Eval Remain Set", leave=False):
            x, y = x.to(device), y.to(device)
            remain_correct += (model(x).argmax(1) == y).sum().item()
            remain_total += y.size(0)
    print(f"  -> Forget Set Accuracy: {100 * forget_correct / forget_total:.2f}%")
    print(f"  -> Remain Set Accuracy: {100 * remain_correct / remain_total:.2f}%")
    model.train()

# -------------------------------
def autoattack_wrapper(model, x, y, normalize, eps):
    class WrappedModel(nn.Module):
        def __init__(self, base_model): 
            super().__init__()
            self.model = base_model
            self.norm = normalize
        def forward(self, x): return self.model(self.norm(x))
    
    model.eval()
    attack = AutoAttack(WrappedModel(model), norm='Linf', eps=eps, version='standard', verbose=False, device=x.device)
    return attack.run_standard_evaluation(x, y)

# -------------------------------
def freeze_batchnorm_layers(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

# -------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Unlearning with AutoAttack + LoRA")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--input_model_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--forget_epochs", type=int, default=5)
    p.add_argument("--forget_lr", type=float, default=1e-4)
    p.add_argument("--forget_ratio", type=float, default=0.1)
    p.add_argument("--autoattack_eps", type=float, default=0.002)
    p.add_argument("--beta", type=float, default=4.0)
    p.add_argument("--BND", type=float, default=20.0)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=16)
    return p.parse_args()

# -------------------------------
def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"→ Using device: {device}")
    torch.manual_seed(42); random.seed(42)

    # Load dataset
    base_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf = transforms.Compose([base_tf, norm])

    train_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"), transform=base_tf)
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf)
    N_train = len(train_dataset); N_test = len(test_dataset)
    k_train = int(args.forget_ratio * N_train); k_test = int(args.forget_ratio * N_test)

    indices = list(range(N_train)); test_indices = list(range(N_test))
    random.shuffle(indices); random.shuffle(test_indices)

    forget_train_loader = DataLoader(Subset(train_dataset, indices[:k_train]), batch_size=max(1, args.batch_size // 2), shuffle=True)
    remain_train_loader = DataLoader(Subset(train_dataset, indices[k_train:]), batch_size=max(1, args.batch_size // 2), shuffle=True)
    forget_test_loader = DataLoader(Subset(test_dataset, test_indices[:k_test]), batch_size=args.batch_size)
    remain_test_loader = DataLoader(Subset(test_dataset, test_indices[k_test:]), batch_size=args.batch_size)

    # Load model
    temp = datasets.ImageFolder(os.path.join(args.data_root, "train"))
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(temp.classes))
    model.load_state_dict(torch.load(args.input_model_path, map_location=device))
    model.to(device)

    print("\n--- BASELINE PERFORMANCE ---")
    evaluate(model, forget_test_loader, remain_test_loader, device)

    # Inject LoRA
    for p in model.parameters(): p.requires_grad = False
    model.fc = LoraLinear(model.fc, rank=args.lora_rank, alpha=args.lora_alpha).to(device)
    freeze_batchnorm_layers(model)
    model.fc.lora_A.requires_grad = True
    model.fc.lora_B.requires_grad = True

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.forget_lr)
    criterion = nn.CrossEntropyLoss()

    print("\n--- UNLEARNING STARTED ---")
    for epoch in range(1, args.forget_epochs + 1):
        model.train()
        it_remain = iter(remain_train_loader)
        for inputs_fgt, labels_fgt in tqdm(forget_train_loader, desc=f"Epoch {epoch}"):
            try: inputs_rem, labels_rem = next(it_rem)
            except StopIteration:
                it_rem = iter(remain_train_loader)
                inputs_rem, labels_rem = next(it_rem)
            
            inputs_fgt, labels_fgt = inputs_fgt.to(device), labels_fgt.to(device)
            inputs_rem, labels_rem = inputs_rem.to(device), labels_rem.to(device)

            # Run attack
            adv_inputs_fgt = autoattack_wrapper(model, inputs_fgt, labels_fgt, norm, args.autoattack_eps)

            # Forward
            outputs_fgt = model(norm(adv_inputs_fgt))
            outputs_rem = model(norm(inputs_rem))

            # Loss
            loss_rem = criterion(outputs_rem, labels_rem)
            raw_fgt_loss = criterion(outputs_fgt, labels_fgt)
            loss_fgt = -torch.tanh(raw_fgt_loss - args.BND)  # smoother than ReLU
            total_loss = loss_rem + args.beta * loss_fgt

            optimizer.zero_grad(); total_loss.backward(); optimizer.step()

        print(f"\n--- After Epoch {epoch} ---")
        evaluate(model, forget_test_loader, remain_test_loader, device)
        torch.save(model.state_dict(), f"{args.output_dir}/checkpoint_epoch{epoch}.pth")

    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "unlearned_model_autoattack.pth")
    torch.save(model.state_dict(), path)
    print(f"\n✅ Final model saved at: {path}")

if __name__ == "__main__":
    main()
