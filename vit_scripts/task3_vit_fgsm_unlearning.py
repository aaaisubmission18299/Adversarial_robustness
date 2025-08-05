# FILE: task3_vit_tafim_unlearning.py

import os, argparse, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms, torchvision.datasets as datasets
import random

# --- Import from YOUR existing codebase ---
from vit_pytorch_face.vits_face import ViTs_face
from timm.scheduler import create_scheduler
from timm.optim import create_optimizer
import loralib as lora
from engine_TAFM import train_one_epoch, eval_data
from util.utils import AverageMeter, get_config

def parse_args():
    # This parser contains all arguments needed by your config, model, and engine
    p = argparse.ArgumentParser(description="Task 3: ViT Selective Unlearning with TAFIM.")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--input_model_path", type=str, required=True, help="Path to the fine-tuned ViT from Task 1.")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("-w", "--workers_id", default="0", type=str)
    p.add_argument("-b", "--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("-e", "--epochs", type=int, default=10, dest='forget_epochs')
    
    # Unlearning parameters
    p.add_argument("--forget_ratio", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=0.7)
    p.add_argument("--BND", type=float, default=10.0)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=0.0) # For structure loss, not LoRA alpha
    
    # Attack parameters
    p.add_argument("--use_tafim", action="store_true")
    p.add_argument("--tafim_epsilon", type=float, default=0.03)
    p.add_argument("--tafim_alpha", type=float, default=0.007)
    p.add_argument("--tafim_steps", type=int, default=10)

    # Args for model/optimizer creation
    p.add_argument("-d", "--data_mode", default="vggface2", type=str)
    p.add_argument("-n", "--net", default="ViTs", type=str)
    p.add_argument("-head", "--head", default="ArcFace", type=str)
    p.add_argument("--loss_type", default="ArcFace", type=str)
    p.add_argument("--vit_depth", type=int, default=6)
    p.add_argument("--lora_pos", type=str, default="FFN")
    p.add_argument("--opt", default="adamw", type=str)
    p.add_argument("--lr", type=float, default=5e-4, dest='forget_lr')
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--sched", default="cosine", type=str)
    p.add_argument("--min_lr",type=float,default=1e-6); p.add_argument("--warmup_lr",type=float,default=1e-7)
    p.add_argument("--warmup_epochs",type=int,default=5); p.add_argument("--cooldown_epochs",type=int,default=5)
    
    # Dummy args for compatibility with your config/engine
    p.add_argument("--outdir", type=str, default="./temp_out"); p.add_argument("--resume", type=str, default="")
    p.add_argument("--num_of_first_cls", type=int, default=0); p.add_argument("--per_forget_cls", type=int, default=0)
    
    return p.parse_args()

def main():
    args = parse_args()
    cfg = get_config(args)
    device = cfg['DEVICE']
    gpu_ids = cfg['GPU_ID']
    print(f"→ Using device: {device}")
    
    # Determine number of classes
    if args.data_mode == "vggface2": num_classes = 540
    else: num_classes = len(datasets.ImageFolder(os.path.join(args.data_root, "train")).classes)
    
    # --- THIS IS THE KEY: Build the model for unlearning ---
    # 1. Build the model architecture WITH LoRA layers.
    print(f"→ Building ViTs model with LoRA rank = {args.lora_rank}")
    model = ViTs_face(
        loss_type=args.head, GPU_ID=gpu_ids, num_class=num_classes, depth=args.vit_depth,
        lora_rank=args.lora_rank, lora_pos=args.lora_pos
    )
    
    # 2. Load the state_dict from the NON-LoRA fine-tuned model from Task 1.
    print(f"→ Loading fine-tuned model from: {args.input_model_path}")
    state_dict = torch.load(args.input_model_path, map_location="cpu")
    # strict=False is CRITICAL: it loads all matching weights and correctly
    # reports the LoRA keys as missing from the checkpoint file.
    missing_keys, _ = model.load_state_dict(state_dict, strict=False)
    print(f"  -> Loading complete. Found {len(missing_keys)} missing LoRA keys (this is expected).")
    model.to(device)

    # Dataloaders
    data_transform = transforms.Compose([transforms.Resize((112, 112)), transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    full_train_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"), transform=data_transform)
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=data_transform)
    N_train, N_test = len(full_train_dataset), len(test_dataset)
    k_train, k_test = int(args.forget_ratio * N_train), int(args.forget_ratio * N_test)
    all_train_idxs, all_test_idxs = list(range(N_train)), list(range(N_test)); random.shuffle(all_train_idxs); random.shuffle(all_test_idxs)
    forget_train_idxs, remain_train_idxs = all_train_idxs[:k_train], all_train_idxs[k_train:]
    forget_test_idxs, remain_test_idxs = all_test_idxs[:k_test], all_test_idxs[k_test:]
    forget_train_loader = DataLoader(Subset(full_train_dataset, forget_train_idxs), batch_size=args.batch_size, shuffle=True)
    remain_train_loader = DataLoader(Subset(full_train_dataset, remain_train_idxs), batch_size=args.batch_size, shuffle=True)
    forget_test_loader = DataLoader(Subset(test_dataset, forget_test_idxs), batch_size=args.batch_size)
    remain_test_loader = DataLoader(Subset(test_dataset, remain_test_idxs), batch_size=args.batch_size)

    print("\n--- BASELINE PERFORMANCE of loaded ViT model ---")
    forget_acc_before = eval_data(model, forget_test_loader, device, "Forget Set")
    
    # --- Prepare for unlearning ---
    print("\n" + "#"*60); print("### Performing Selective Unlearning on ViT with TAFIM ###"); print("#"*60 + "\n")
    lora.mark_only_lora_as_trainable(model)
    print("→ LoRA adapters activated. Trainable parameters:", [n for n,p in model.named_parameters() if p.requires_grad])

    args.lr = args.forget_lr
    optimizer = create_optimizer(args, model)
    scheduler, _ = create_scheduler(args, optimizer)
    criterion = nn.CrossEntropyLoss()

    # --- Unlearning Loop using YOUR original engine ---
    batch, highest_H_mean = 0, 0.0
    for epoch in range(1, args.forget_epochs + 1):
        scheduler.step(epoch)
        print(f"\n--- Unlearning Epoch {epoch}/{args.forget_epochs} ---")
        # This call now correctly uses your existing, complex engine
        batch, highest_H_mean, *_ = train_one_epoch(
            model=model, dataloader_forget=forget_train_loader, dataloader_remain=remain_train_loader,
            device=device, criterion=criterion, optimizer=optimizer, epoch=epoch,
            batch=batch, testloader_forget=forget_test_loader, testloader_remain=remain_test_loader,
            forget_acc_before=forget_acc_before, highest_H_mean=highest_H_mean,
            beta=args.beta, BND=args.BND, use_tafim=args.use_tafim, 
            tafim_epsilon=args.tafim_epsilon, tafim_alpha=args.tafim_alpha, tafim_steps=args.tafim_steps,
            # Pass dummy/default values for the other args your engine expects
            losses_forget=AverageMeter(), top1_forget=AverageMeter(), losses_remain=AverageMeter(),
            top1_remain=AverageMeter(), losses_total=AverageMeter(), losses_structure=AverageMeter(), alpha=0.0,
            cfg=cfg, use_prototype=False
        )
    
    print("\n→ Process complete.")
    # The engine already saves the best checkpoints based on H-mean metric.

if __name__ == "__main__":
    main()