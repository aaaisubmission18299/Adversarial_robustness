# FILE: visualize_perturbation.py (Final Version with Average Image)

import os, random, argparse, copy
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms, torchvision.datasets as datasets
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from vit_pytorch_face.vits_face import ViTs_face

# =============================================================================
# --- Self-Contained Functions ---

def tafim_attack(model, images, labels, normalize_transform, eps=8/255, steps=10, alpha=2/255):
    # (This function is correct and unchanged)
    model.eval()
    images, labels = images.clone().detach(), labels.clone().detach()
    adv_images = images.clone().detach()
    momentum = torch.zeros_like(images, device=images.device).detach()
    criterion = F.cross_entropy
    for _ in range(steps):
        adv_images.requires_grad = True
        outputs, _ = model(normalize_transform(adv_images).float(), labels)
        loss = criterion(outputs, labels)
        model.zero_grad(); loss.backward()
        if adv_images.grad is None: continue
        grad = adv_images.grad.data
        grad_norm = torch.mean(torch.abs(grad), dim=(1,2,3), keepdim=True)
        grad = grad / (grad_norm + 1e-8)
        grad = grad + momentum * 1.0
        momentum = grad
        adv_images = adv_images.detach() + alpha * grad.sign()
        delta = torch.clamp(adv_images - images, min=-eps, max=eps)
        adv_images = torch.clamp(images + delta, min=0, max=1).detach()
    return adv_images

def get_average_perturbation(model, dataloader, device, attack_eps, attack_steps):
    # (This function is correct and unchanged)
    model.eval()
    total_perturbation = None
    num_samples = 0
    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    for images, labels in tqdm(dataloader, desc="  Generating Perturbations"):
        images, labels = images.to(device), labels.to(device)
        attacked_images = tafim_attack(model, images, labels, normalize, eps=attack_eps, steps=attack_steps)
        perturbation = torch.abs(attacked_images - images)
        if total_perturbation is None:
            total_perturbation = perturbation.sum(dim=0)
        else:
            total_perturbation += perturbation.sum(dim=0)
        num_samples += images.size(0)
    avg_perturbation = total_perturbation / num_samples
    return avg_perturbation.cpu()

# --- NEW FUNCTION TO GET THE AVERAGE IMAGE ---
def get_average_image(dataloader, device):
    """Calculates the average of all images in a dataloader."""
    total_images = None
    num_samples = 0
    for images, _ in tqdm(dataloader, desc="  Calculating Average Image"):
        images = images.to(device)
        if total_images is None:
            total_images = images.sum(dim=0)
        else:
            total_images += images.sum(dim=0)
        num_samples += images.size(0)
    avg_image = total_images / num_samples
    return avg_image.cpu()
# --- END OF NEW FUNCTION ---

# =============================================================================

def parse_args():
    # (Parser is unchanged)
    p = argparse.ArgumentParser(description="Visualize the average adversarial perturbation for ViT models.")
    p.add_argument("--data_root", required=True); p.add_argument("--expert_model_path", required=True)
    p.add_argument("--unlearned_model_path", required=True); p.add_argument("--output_image_path", required=True)
    p.add_argument("--device", default="cuda:0"); p.add_argument("--harden_ratio", default=0.1, type=float)
    p.add_argument("--batch_size", default=32, type=int)
    p.add_argument("--tafim_eps", default=0.03, type=float); p.add_argument("--tafim_steps", default=10, type=int)
    p.add_argument("--head", default="Softmax", type=str); p.add_argument("--depth", default=6, type=int)
    p.add_argument("--dim", default=512, type=int); p.add_argument("--heads", default=8, type=int)
    p.add_argument("--mlp_dim", default=2048, type=int); p.add_argument("--lora_rank", default=8, type=int)
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"→ Using device: {device}")

    # Dataset Setup
    tf = transforms.Compose([transforms.Resize((112, 112)), transforms.ToTensor()])
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf)
    num_classes = len(test_dataset.classes)
    N_test = len(test_dataset); k_test = int(args.harden_ratio * N_test)
    all_test_idxs = list(range(N_test)); random.shuffle(all_test_idxs)
    harden_test_idxs = all_test_idxs[:k_test]
    harden_test_loader = DataLoader(Subset(test_dataset, harden_test_idxs), batch_size=args.batch_size)
    print(f"→ Analyzing perturbations on {len(harden_test_idxs)} samples.")

    # Load Models (unchanged)
    gpu_ids = [int(args.device.split(':')[-1])]
    def build_model(lora_rank): # (This function is unchanged)
        return ViTs_face(
            loss_type=args.head, GPU_ID=gpu_ids, num_class=num_classes, image_size=112,
            patch_size=8, ac_patch_size=12, pad=4, dim=args.dim, depth=args.depth,
            heads=args.heads, mlp_dim=args.mlp_dim, lora_rank=lora_rank )
    expert_model = build_model(lora_rank=0); expert_model.load_state_dict(torch.load(args.expert_model_path, map_location="cpu"), strict=False); expert_model.to(device).eval()
    robust_model = build_model(lora_rank=args.lora_rank); robust_model.load_state_dict(torch.load(args.unlearned_model_path, map_location="cpu"), strict=False); robust_model.to(device).eval()
    
    # --- Generate Maps ---
    # --- MODIFIED: Call the new function to get the average image ---
    reference_avg_image = get_average_image(harden_test_loader, device)
    
    print("\n--- Generating perturbation map for EXPERT model ---")
    expert_perturbation = get_average_perturbation(expert_model, harden_test_loader, device, args.tafim_eps, args.tafim_steps)
    print("\n--- Generating perturbation map for ROBUST model ---")
    robust_perturbation = get_average_perturbation(robust_model, harden_test_loader, device, args.tafim_eps, args.tafim_steps)

    # --- Plotting ---
    print("\n→ Generating plot...")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

    # --- MODIFIED: Use the calculated average image ---
    avg_image_np = reference_avg_image.permute(1, 2, 0).numpy() # Convert from (C, H, W) to (H, W, C)
    avg_image_np = np.clip(avg_image_np, 0, 1) # Clip values to be safe for display

    ax1.imshow(avg_image_np)
    ax1.set_title("a) Average of Test Images", fontsize=14)
    ax1.axis('off')

    # Flip the perturbation maps vertically and take mean over color channels
    expert_map = np.flipud(expert_perturbation.mean(dim=0).numpy())
    robust_map = np.flipud(robust_perturbation.mean(dim=0).numpy())
    
    im2 = ax2.imshow(expert_map, cmap='inferno')
    ax2.set_title("b) Perturbation Map for Expert Model", fontsize=14)
    ax2.axis('off')
    fig.colorbar(im2, ax=ax2, orientation='vertical', fraction=0.046, pad=0.04)

    im3 = ax3.imshow(robust_map, cmap='inferno')
    ax3.set_title("c) Perturbation Map for Robust Model", fontsize=14)
    ax3.axis('off')
    fig.colorbar(im3, ax=ax3, orientation='vertical', fraction=0.046, pad=0.04)
    
    fig.suptitle("Average Adversarial Perturbation (Absolute Magnitude)", fontsize=18)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    os.makedirs(os.path.dirname(args.output_image_path), exist_ok=True)
    plt.savefig(args.output_image_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Perturbation visualization saved to: {args.output_image_path}")

if __name__ == "__main__":
    main()