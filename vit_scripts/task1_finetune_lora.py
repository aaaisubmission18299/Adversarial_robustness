# FILE: task1_finetune_lora.py (Corrected for Consistency)

import os, argparse, torch, torch.nn as nn, torch.optim as optim
import torchvision.transforms as transforms, torchvision.datasets as datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
from vit_pytorch_face.vit_face import ViT_face
from vit_pytorch_face.vits_face import ViTs_face
from timm.scheduler import create_scheduler
from timm.optim import create_optimizer
from config import get_config

def parse_args():
    p = argparse.ArgumentParser(description="Task 1: Fine-tune a ViT model compatible with the unlearning script.")
    
    # --- Arguments required by your config.py and main script ---
    p.add_argument("-w", "--workers_id", help="gpu ids or cpu", default="0", type=str)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--output_model_path", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:0") # This will be overridden by workers_id
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("-e", "--epochs", type=int, default=50)
    p.add_argument("-d", "--data_mode", default="vggface2", type=str)
    
    # --- THIS IS THE FIX: Use uppercase choices to match config.py ---
    p.add_argument("-n", "--net", default="VITs", type=str, choices=["VIT", "VITs", "VIT_B16"])
    # --- END OF FIX ---
    
    p.add_argument("-head", "--head", default="ArcFace", type=str)
    p.add_argument("--loss_type", default="ArcFace", type=str) # Alias for compatibility
    p.add_argument("--opt", default="adamw", type=str)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--momentum",type=float,default=0.9)
    p.add_argument("--opt_eps",default=1e-8,type=float)
    p.add_argument("--opt_betas",default=None,type=float,nargs='+')
    p.add_argument("--sched",default="cosine",type=str)
    p.add_argument("--min_lr",type=float,default=1e-6)
    p.add_argument("--warmup_lr",type=float,default=1e-7)
    p.add_argument("--warmup_epochs",type=int,default=5)
    p.add_argument("--cooldown_epochs",type=int,default=5)
    p.add_argument("--vit_depth", type=int, default=6)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_pos", type=str, default="FFN")
    # Add dummy args that might be in your get_config but not used here
    p.add_argument("--outdir", type=str, default="./temp_out") # Dummy for get_config
    p.add_argument("--resume", type=str, default="") # Dummy for get_config


    return p.parse_args()

def main():
    args = parse_args()
    cfg = get_config(args) 
    
    device = cfg['DEVICE']
    gpu_ids = cfg['GPU_ID']
    print("\n" + "="*60); print("### Task 1: Fine-Tuning COMPATIBLE ViT Model ###"); print("="*60)
    print(f"  {'Device:':<20} {device}")
    
    # Dataset and Dataloader setup
    data_transform = transforms.Compose([transforms.Resize((112, 112)), transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    train_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"), transform=data_transform)
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=data_transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    if args.data_mode == "vggface2":
        num_classes = 540
    else:
        num_classes = len(train_dataset.classes)
    
    print(f"→ Found {num_classes} classes. Training on {len(train_dataset)} images.")

    # Model Build
    BACKBONE_DICT = {
        "VIT": ViT_face(loss_type=args.head, GPU_ID=gpu_ids, num_class=num_classes, image_size=112, patch_size=8, dim=cfg['EMBEDDING_SIZE'], depth=args.vit_depth, heads=8, mlp_dim=2048, lora_rank=args.lora_rank, lora_pos=args.lora_pos),
        "VITs": ViTs_face(loss_type=args.head, GPU_ID=gpu_ids, num_class=num_classes, image_size=112, patch_size=8, ac_patch_size=12, pad=4, dim=cfg['EMBEDDING_SIZE'], depth=args.vit_depth, heads=8, mlp_dim=2048, lora_rank=args.lora_rank)
    }
    model = BACKBONE_DICT[args.net].to(device)

    # Fine-Tuning Phase
    print("\n" + "#"*60); print("### Starting Fine-Tuning ###"); print("#"*60 + "\n")
    for param in model.parameters(): param.requires_grad = True
    optimizer = create_optimizer(args, model)
    scheduler, _ = create_scheduler(args, optimizer)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"ViT Fine-Tuning Epoch {epoch}/{args.epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, _ = model(images.float(), labels) 
            loss = criterion(logits, labels)
            loss.backward(); optimizer.step()
            pbar.set_postfix(loss=loss.item(), lr=optimizer.param_groups[0]['lr'])
        scheduler.step(epoch)

    # Evaluation
    print("\n→ Fine-tuning complete.")
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating on test set"):
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images.float(), labels)
            total += labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
    overall_accuracy = 100 * correct / total if total > 0 else 0
    print(f"\nOverall Test Accuracy: {overall_accuracy:.2f}%")
    
    os.makedirs(os.path.dirname(args.output_model_path), exist_ok=True)
    torch.save(model.state_dict(), args.output_model_path)
    print(f"\n✅ Fine-tuned compatible ViT model saved to: {args.output_model_path}")

if __name__ == "__main__":
    main()