# FILE: task3_vit_autoattack_unlearning.py (Final, Fully Compatible Version)

import os, random, argparse, copy
import torch, torch.nn as nn, torch.optim as optim, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms, torchvision.datasets as datasets
from tqdm import tqdm

# --- Imports from your project's ecosystem ---
from vit_pytorch_face.vits_face import ViTs_face
import loralib as lora
from timm.optim import create_optimizer
from timm.scheduler import create_scheduler
from config import get_config
from autoattack import AutoAttack

def auto_attack_wrapper(model, images, labels, eps):
    class ModelForAttack(nn.Module):
        def __init__(self, model_to_wrap): super().__init__(); self.model = model_to_wrap
        def forward(self, x):
            dummy_labels = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            logits, _ = self.model(x.float(), dummy_labels)
            return logits
    device = images.device; model.eval()
    adversary_model = ModelForAttack(model).to(device)
    adversary = AutoAttack(adversary_model, norm='Linf', eps=eps, version='standard', verbose=False, device=device)
    x_adv = adversary.run_standard_evaluation(images, labels)
    model.train()
    return x_adv

def evaluate(model, forget_loader, remain_loader, device):
    model.eval()
    def get_accuracy(loader, desc):
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in tqdm(loader, desc=desc, leave=False):
                x, y = x.to(device), y.to(device)
                logits, _ = model(x.float(), y)
                correct += (logits.argmax(1) == y).sum().item(); total += y.size(0)
        return 100 * correct / total if total > 0 else 0
    forget_acc = get_accuracy(forget_loader, "  Eval Forget Set")
    remain_acc = get_accuracy(remain_loader, "  Eval Remain Set")
    print(f"\n  -> Forget Set Accuracy: {forget_acc:.2f}%"); print(f"  -> Remain Set Accuracy: {remain_acc:.2f}%")
    model.train()

def parse_args():
    # --- THIS PARSER IS NOW FULLY COMPATIBLE ---
    p = argparse.ArgumentParser(description="ViT Selective Unlearning with AutoAttack.")
    p.add_argument("--data_root", required=True, type=str) # <-- FIX: Added back
    p.add_argument("--input_model_path", required=True); p.add_argument("--output_dir", required=True)
    p.add_argument("-w", "--workers_id", default="0", type=str)
    p.add_argument("--device", default="cuda:0", type=str) # <-- FIX: Added back
    p.add_argument("-e", "--epochs", default=10, type=int)
    p.add_argument("-b", "--batch_size", default=16, type=int)
    p.add_argument("--num_workers", default=8, type=int)
    p.add_argument("--forget_ratio", default=0.1, type=float)
    p.add_argument("--beta", default=50.0, type=float)
    p.add_argument("--BND", default=20.0, type=float)
    p.add_argument("--autoattack_eps", default=4/255, type=float)
    p.add_argument("-d", "--data_mode", default="vggface2", type=str)
    p.add_argument("-n", "--net", default="ViTs", type=str)
    p.add_argument("-head", "--head", default="ArcFace", type=str)
    p.add_argument("--vit_depth", default=6, type=int) # <-- FIX: Added back
    p.add_argument("--lora_rank", default=8, type=int)
    p.add_argument("--lora_pos", default="FFN", type=str)
    p.add_argument("--opt", default="adamw", type=str); p.add_argument("--lr", default=1e-4, type=float)
    p.add_argument("--weight_decay", default=0.05, type=float); p.add_argument("--momentum", default=0.9, type=float)
    p.add_argument("--sched", default="cosine", type=str); p.add_argument("--min_lr", default=1e-6, type=float)
    p.add_argument("--warmup_lr", default=1e-7, type=float); p.add_argument("--warmup_epochs", default=5, type=int)
    p.add_argument("--cooldown_epochs", default=5, type=int); p.add_argument("--outdir", default="./temp_out", type=str)
    p.add_argument("-r", "--resume", default="", type=str)
    p.add_argument("--alpha", type=float, default=0.0) # For compatibility with engine
    return p.parse_args()

def main():
    args = parse_args()
    cfg = get_config(args)
    device = cfg['DEVICE']
    gpu_ids = cfg['GPU_ID']
    # Use data_root from args, not from cfg, as shell script provides it
    DATA_ROOT = args.data_root
    print(f"→ Using device: {device}")

    if args.data_mode == "vggface2": num_classes = 540
    else: num_classes = len(datasets.ImageFolder(os.path.join(DATA_ROOT, "train")).classes)
    
    model = ViTs_face(
        loss_type=args.head, GPU_ID=gpu_ids, num_class=num_classes,
        image_size=cfg['INPUT_SIZE'][0], patch_size=8, ac_patch_size=12, pad=4,
        dim=cfg['EMBEDDING_SIZE'], depth=args.vit_depth, heads=8, mlp_dim=2048,
        lora_rank=args.lora_rank
    )
    
    print(f"→ Loading fine-tuned model from: {args.input_model_path}")
    state_dict = torch.load(args.input_model_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    
    # Dataloaders
    data_transform = transforms.Compose([transforms.Resize((112, 112)), transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    full_train_dataset = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), transform=data_transform)
    test_dataset = datasets.ImageFolder(os.path.join(DATA_ROOT, "test"), transform=data_transform)
    N_train, N_test = len(full_train_dataset), len(test_dataset)
    k_train, k_test = int(args.forget_ratio * N_train), int(args.forget_ratio * N_test)
    all_train_idxs = list(range(N_train)); random.shuffle(all_train_idxs)
    forget_train_idxs, remain_train_idxs = all_train_idxs[:k_train], all_train_idxs[k_train:]
    all_test_idxs = list(range(N_test)); random.shuffle(all_test_idxs)
    forget_test_idxs, remain_test_idxs = all_test_idxs[:k_test], all_test_idxs[k_test:]
    forget_train_loader = DataLoader(Subset(full_train_dataset, forget_train_idxs), batch_size=args.batch_size, shuffle=True)
    remain_train_loader = DataLoader(Subset(full_train_dataset, remain_train_idxs), batch_size=args.batch_size, shuffle=True)
    forget_test_loader = DataLoader(Subset(test_dataset, forget_test_idxs), batch_size=args.batch_size)
    remain_test_loader = DataLoader(Subset(test_dataset, remain_test_idxs), batch_size=args.batch_size)

    print("\n--- BASELINE PERFORMANCE ---"); evaluate(model, forget_test_loader, remain_test_loader, device)
    
    print("\n" + "#"*60); print("### Performing Selective Unlearning with AutoAttack ###"); print("#"*60 + "\n")
    lora.mark_only_lora_as_trainable(model)
    print("→ LoRA adapters activated. Trainable parameters:", len([p for p in model.parameters() if p.requires_grad]))
    
    optimizer = create_optimizer(args, model)
    scheduler, _ = create_scheduler(args, optimizer)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(zip(forget_train_loader, remain_train_loader), total=min(len(forget_train_loader), len(remain_train_loader)), desc=f"Unlearning Epoch {epoch}")
        for (inputs_forget, labels_forget), (inputs_remain, labels_remain) in pbar:
            inputs_forget, labels_forget = inputs_forget.to(device), labels_forget.to(device)
            inputs_remain, labels_remain = inputs_remain.to(device), labels_remain.to(device)
            
            attacked_inputs_forget = auto_attack_wrapper(model, inputs_forget, labels_forget, eps=args.autoattack_eps)
            
            outputs_forget, _ = model(attacked_inputs_forget.float(), labels_forget)
            outputs_remain, _ = model(inputs_remain.float(), labels_remain)
            
            loss_remain = criterion(outputs_remain, labels_remain)
            raw_forget_loss = criterion(outputs_forget, labels_forget)
            loss_forget = -F.relu(raw_forget_loss - args.BND)
            total_loss = loss_remain + args.beta * loss_forget
            
            optimizer.zero_grad(); total_loss.backward(); optimizer.step()
            pbar.set_postfix(rem_loss=loss_remain.item(), fgt_loss=loss_forget.item())
        
        scheduler.step(epoch)
        print(f"\n--- After Epoch {epoch} ---")
        evaluate(model, forget_test_loader, remain_test_loader, device)

    print("\n→ Process complete.")
    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.output_dir, "unlearned_model_autoattack.pth"))
    print(f"✅ Final AutoAttack-unlearned model saved to: {os.path.join(args.output_dir, 'unlearned_model_autoattack.pth')}")

if __name__ == "__main__":
    main()