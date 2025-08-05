import os, random, argparse, math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms, torchvision.datasets as datasets, torchvision.models as models
from tqdm import tqdm
from autoattack import AutoAttack 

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

def auto_attack_wrapper(model, images, labels, normalize_transform, eps):
    class ModelForAttack(nn.Module):
        def __init__(self, model_to_wrap):
            super().__init__(); self.model = model_to_wrap
            self.normalize = normalize_transform
        def forward(self, x): return self.model(self.normalize(x))
    device = images.device
    model.eval()
    adversary_model = ModelForAttack(model).to(device)
    adversary = AutoAttack(adversary_model, norm='Linf', eps=eps, version='standard', verbose=False, device=device)
    x_adv = adversary.run_standard_evaluation(images, labels)
    return x_adv

def evaluate_clean(model, forget_loader, remain_loader, device, normalize_for_model):
    """Evaluate on clean data only (for true baseline accuracy)."""
    model.eval()
    forget_correct, forget_total = 0, 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(tqdm(forget_loader, desc="  Eval Forget Set (Clean)", leave=False)):
            x, y = x.to(device), y.to(device)
            preds = model(normalize_for_model(x)).argmax(1)
            forget_correct += (preds == y).sum().item()
            forget_total += y.size(0)
            if batch_idx == 0:
                print("[DEBUG] Sample preds (forget set):", preds[:10].cpu().numpy())
                print("[DEBUG] Sample labels (forget set):", y[:10].cpu().numpy())
                unique, counts = torch.unique(preds, return_counts=True)
                print("[DEBUG] Prediction class distribution (forget set):", dict(zip(unique.cpu().numpy(), counts.cpu().numpy())))
    forget_acc = 100 * forget_correct / forget_total if forget_total > 0 else 0

    remain_correct, remain_total = 0, 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(tqdm(remain_loader, desc="  Eval Remain Set (Clean)", leave=False)):
            x, y = x.to(device), y.to(device)
            preds = model(normalize_for_model(x)).argmax(1)
            remain_correct += (preds == y).sum().item()
            remain_total += y.size(0)
            if batch_idx == 0:
                print("[DEBUG] Sample preds (remain set):", preds[:10].cpu().numpy())
                print("[DEBUG] Sample labels (remain set):", y[:10].cpu().numpy())
                unique, counts = torch.unique(preds, return_counts=True)
                print("[DEBUG] Prediction class distribution (remain set):", dict(zip(unique.cpu().numpy(), counts.cpu().numpy())))
    remain_acc = 100 * remain_correct / remain_total if remain_total > 0 else 0

    print(f"  -> Forget Set Clean Accuracy: {forget_acc:.2f}%")
    print(f"  -> Remain Set Clean Accuracy: {remain_acc:.2f}%")
    model.train()
    return forget_acc, remain_acc

def evaluate_joint(model, forget_loader, remain_loader, device, normalize_for_model, aa_eps=0.02, attack_fraction=1.0):
    """Evaluate forget set with a mixture of clean and attacked samples."""
    model.eval()
    forget_correct, forget_total = 0, 0
    for x, y in tqdm(forget_loader, desc="  Eval Forget Set (Joint)", leave=False):
        x, y = x.to(device), y.to(device)
        batch_size = x.size(0)
        indices = torch.randperm(batch_size, device=device)
        n_attack = int(batch_size * attack_fraction)
        attack_idx = indices[:n_attack]
        clean_idx = indices[n_attack:]

        # Clean
        x_clean, y_clean = x[clean_idx], y[clean_idx]
        if x_clean.shape[0] > 0:
            with torch.no_grad():
                preds_clean = model(normalize_for_model(x_clean)).argmax(1)
            forget_correct += (preds_clean == y_clean).sum().item()
            forget_total += y_clean.size(0)

        # Attack
        x_attack, y_attack = x[attack_idx], y[attack_idx]
        if x_attack.shape[0] > 0:
            x_attack_adv = auto_attack_wrapper(model, x_attack, y_attack, normalize_for_model, eps=aa_eps)
            with torch.no_grad():
                preds_attack = model(normalize_for_model(x_attack_adv)).argmax(1)
            forget_correct += (preds_attack == y_attack).sum().item()
            forget_total += y_attack.size(0)

    forget_acc = 100 * forget_correct / forget_total if forget_total > 0 else 0

    # Remain set (clean only)
    remain_correct, remain_total = 0, 0
    with torch.no_grad():
        for x, y in tqdm(remain_loader, desc="  Eval Remain Set (Clean)", leave=False):
            x, y = x.to(device), y.to(device)
            preds = model(normalize_for_model(x)).argmax(1)
            remain_correct += (preds == y).sum().item()
            remain_total += y.size(0)
    remain_acc = 100 * remain_correct / remain_total if remain_total > 0 else 0

    print(f"  -> Forget Set Joint Accuracy (clean+attack): {forget_acc:.2f}%")
    print(f"  -> Remain Set Clean Accuracy: {remain_acc:.2f}%")
    model.train()
    return forget_acc, remain_acc

def parse_args():
    p = argparse.ArgumentParser(description="Task 3: Unlearning with AutoAttack (multi-loss, joint acc).")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--input_model_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--forget_epochs", type=int, default=3)
    p.add_argument("--forget_lr", type=float, default=1e-5)
    p.add_argument("--forget_ratio", type=float, default=0.7)
    p.add_argument("--autoattack_eps", type=float, default=0.02)
    p.add_argument("--beta", type=float, default=2)
    p.add_argument("--BND", type=float, default=2)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=16)
    p.add_argument("--lambda_aa", type=float, default=0.1)
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"→ Using device: {device}")

    temp_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"))
    num_classes = len(temp_dataset.classes)
    print("Num classes detected:", num_classes)

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    print("Model defined, FC out features:", model.fc.out_features)

    checkpoint = torch.load(args.input_model_path, map_location=device)
    print("Checkpoint keys:", checkpoint.keys())
    print("Checkpoint FC weight shape:", checkpoint['fc.weight'].shape)
    print("Checkpoint FC first 5 weights:", checkpoint['fc.weight'][0][:5])
    model.load_state_dict(checkpoint)
    model.to(device)
    print("Loaded model from:", args.input_model_path)
    print("Model FC out_features:", model.fc.out_features)

    # Check class order and print
    forget_train_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"))
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"))
    print("Forget train classes (first 20):", forget_train_dataset.classes[:20])
    print("Test classes (first 20):", test_dataset.classes[:20])
    print("Total classes in train:", len(forget_train_dataset.classes))
    print("Total classes in test:", len(test_dataset.classes))
    print("Are class lists identical?", forget_train_dataset.classes == test_dataset.classes)

    assert forget_train_dataset.classes == test_dataset.classes, "Train/Test class order mismatch! Fix dataset directories."

    tf_normalized = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        #transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    forget_train_dataset.transform = tf_normalized
    test_dataset.transform = tf_normalized

    N_train, N_test = len(forget_train_dataset), len(test_dataset)
    k_train, k_test = int(args.forget_ratio * N_train), int(args.forget_ratio * N_test)
    all_train_idxs, all_test_idxs = list(range(N_train)), list(range(N_test))
    random.shuffle(all_train_idxs); random.shuffle(all_test_idxs)
    forget_train_idxs, remain_train_idxs = all_train_idxs[:k_train], all_train_idxs[k_train:]
    forget_test_idxs, remain_test_idxs = all_test_idxs[:k_test], all_test_idxs[k_test:]

    forget_train_loader = DataLoader(Subset(forget_train_dataset, forget_train_idxs), batch_size=max(1, args.batch_size // 2), shuffle=True, num_workers=args.num_workers)
    remain_train_loader = DataLoader(Subset(forget_train_dataset, remain_train_idxs), batch_size=max(1, args.batch_size // 2), shuffle=True, num_workers=args.num_workers)
    forget_test_loader = DataLoader(Subset(test_dataset, forget_test_idxs), batch_size=args.batch_size)
    remain_test_loader = DataLoader(Subset(test_dataset, remain_test_idxs), batch_size=args.batch_size)

    normalize_for_model = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])

    print("\n--- BASELINE PERFORMANCE (CLEAN DATA) ---")
    forget_acc, remain_acc = evaluate_clean(model, forget_test_loader, remain_test_loader, device, normalize_for_model)

    if forget_acc == 0 and remain_acc == 0:
        return

    # Optionally, uncomment to report joint accuracy for reference
    # print("\n--- BASELINE PERFORMANCE (JOINT, CLEAN+ATTACK) ---")
    # evaluate_joint(model, forget_test_loader, remain_test_loader, device, normalize_for_model, aa_eps=args.autoattack_eps, attack_fraction=0.2)

    print("\n" + "#"*60); print("### Performing Selective Unlearning with AutoAttack ###"); print("#"*60 + "\n")
    for param in model.parameters():
        param.requires_grad = False
    model.fc = LoraLinear(model.fc, rank=args.lora_rank, alpha=args.lora_alpha).to(device)
    model.fc.lora_A.requires_grad = True; model.fc.lora_B.requires_grad = True
    print("→ LoRA adapters attached manually. Trainable parameters:", [n for n, p in model.named_parameters() if p.requires_grad])

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.forget_lr)
    criterion = nn.CrossEntropyLoss()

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

            batch_size = inputs_forget.size(0)
            indices = torch.randperm(batch_size, device=device)
            n_clean = int(0.9 * batch_size)
            n_attack_forget = int(0.1 * batch_size)
            n_attack_robust = batch_size - n_clean - n_attack_forget
            clean_idx = indices[:n_clean]
            attack_forget_idx = indices[n_clean:n_clean + n_attack_forget]
            attack_robust_idx = indices[n_clean + n_attack_forget:]

            # Clean (80%)
            forget_imgs_clean = inputs_forget[clean_idx]
            forget_labels_clean = labels_forget[clean_idx]
            loss_forget_clean = criterion(model(normalize_for_model(forget_imgs_clean)), forget_labels_clean) if forget_imgs_clean.shape[0] > 0 else 0.0

            # 10% attack-forget: negative ReLU loss
            forget_imgs_attack_forget = inputs_forget[attack_forget_idx]
            forget_labels_attack_forget = labels_forget[attack_forget_idx]
            if forget_imgs_attack_forget.shape[0] > 0:
                aa_imgs = auto_attack_wrapper(model, forget_imgs_attack_forget, forget_labels_attack_forget, normalize_for_model, eps=args.autoattack_eps)
                outputs_attack_forget = model(normalize_for_model(aa_imgs))
                raw_loss_forget = criterion(outputs_attack_forget, forget_labels_attack_forget)
                loss_attack_forget = -F.relu(args.BND - raw_loss_forget)
            else:
                loss_attack_forget = 0.0

            # 10% attack-robust: blend neg ReLU and CE
            forget_imgs_attack_robust = inputs_forget[attack_robust_idx]
            forget_labels_attack_robust = labels_forget[attack_robust_idx]
            lambda_ = args.lambda_aa
            if forget_imgs_attack_robust.shape[0] > 0:
                aa_imgs_robust = auto_attack_wrapper(model, forget_imgs_attack_robust, forget_labels_attack_robust, normalize_for_model, eps=args.autoattack_eps)
                outputs_attack_robust = model(normalize_for_model(aa_imgs_robust))
                raw_loss_robust = criterion(outputs_attack_robust, forget_labels_attack_robust)
                loss_attack_robust = lambda_ * (-F.relu(args.BND - raw_loss_robust)) + (1 - lambda_) * raw_loss_robust
            else:
                loss_attack_robust = 0.0

            # Remain set (clean)
            outputs_remain = model(normalize_for_model(inputs_remain))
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
        evaluate_joint(model, forget_test_loader, remain_test_loader, device, normalize_for_model, aa_eps=args.autoattack_eps, attack_fraction=1.0)

    print("\n→ Process complete.")
    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.output_dir, "unlearned_model_autoattack.pth"))
    print(f"✅ Final AutoAttack-unlearned model saved to: {os.path.join(args.output_dir, 'unlearned_model_autoattack.pth')}")

    print("\n--- Final Evaluation on Forget Set (JOINT FORGET, CLEAN REMAIN) ---")
    evaluate_joint(model, forget_test_loader, remain_test_loader, device, normalize_for_model, aa_eps=args.autoattack_eps, attack_fraction=1.0)

if __name__ == "__main__":
    main()
