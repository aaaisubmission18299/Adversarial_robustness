# # FILE: task2_evaluate_tafim.py

# import os, argparse, torch, torch.nn as nn, torch.nn.functional as F
# import torchvision.transforms as transforms
# import torchvision.datasets as datasets
# from torch.utils.data import DataLoader
# from tqdm import tqdm

# from vit_pytorch_face.vits_face import ViTs_face
# from config import get_config

# def tafim_attack(model, images, labels, eps, alpha, steps):
#     """
#     Implements the TAFIM / PGD attack on-the-fly.
#     This is an iterative, stronger version of FGSM.
#     """
#     # Store the original images to project back to the epsilon-ball
#     original_images = images.clone().detach()
#     # Start the attack from the original images
#     perturbed_images = images.clone().detach()

#     for _ in range(steps):
#         perturbed_images.requires_grad = True
#         # Get model output for the current perturbed image
#         logits, _ = model(perturbed_images.float(), labels)
        
#         model.zero_grad()
#         loss = F.cross_entropy(logits, labels)
#         loss.backward()

#         # Update the image with a small step in the direction of the gradient
#         with torch.no_grad():
#             grad_sign = perturbed_images.grad.sign()
#             perturbed_images = perturbed_images + alpha * grad_sign
            
#             # Project the perturbation back into the epsilon-ball around the original image
#             # 1. Calculate the total perturbation from the original image
#             eta = torch.clamp(perturbed_images - original_images, -eps, eps)
#             # 2. Apply the clipped perturbation to the original image and ensure it's a valid image
#             perturbed_images = torch.clamp(original_images + eta, 0, 1)
            
#     return perturbed_images.detach()

# def parse_args():
#     p = argparse.ArgumentParser(description="Task 2: Evaluate a fine-tuned ViT model under TAFIM (PGD) attack.")
    
#     # --- Arguments for loading the model and data ---
#     p.add_argument("--input_model_path", type=str, required=True)
#     p.add_argument("--data_root", type=str, required=True)
    
#     # --- Arguments for the TAFIM attack ---
#     p.add_argument("--tafim_epsilon", type=float, default=0.03, help="Epsilon: Total perturbation budget.")
#     p.add_argument("--tafim_alpha", type=float, default=0.007, help="Alpha: Step size for each iteration.")
#     p.add_argument("--tafim_steps", type=int, default=10, help="Steps: Number of attack iterations.")

#     # --- Arguments required to REBUILD the model architecture correctly ---
#     p.add_argument("-w", "--workers_id", help="gpu ids or cpu", default="0", type=str)
#     p.add_argument("-b", "--batch_size", type=int, default=64) # Smaller batch size recommended for iterative attacks
#     p.add_argument("--num_workers", type=int, default=8)
#     p.add_argument("-d", "--data_mode", default="vggface2", type=str)
#     p.add_argument("-n", "--net", default="ViTs", type=str)
#     p.add_argument("-head", "--head", default="Softmax", type=str)
#     p.add_argument("--vit_depth", type=int, default=6)
#     p.add_argument("--lora_rank", type=int, default=8)

#     # --- Dummy arguments to satisfy the shared config.py file ---
#     p.add_argument("-e", "--epochs", type=int, default=1)
#     p.add_argument("--resume", type=str, default="")
#     p.add_argument("--outdir", type=str, default="./temp_out")
#     p.add_argument("--loss_type", default="ArcFace", type=str)
#     p.add_argument("--lr", type=float, default=0.1)
    
#     return p.parse_args()

# def main():
#     args = parse_args()
#     cfg = get_config(args) 
#     device = cfg['DEVICE']
#     gpu_ids = cfg['GPU_ID']
    
#     print("\n" + "="*60); print("### Task 2: Evaluating ViT Model under TAFIM (PGD) Attack ###"); print("="*60)
#     print(f"  {'Model Path:':<20} {args.input_model_path}")
#     print(f"  {'Device:':<20} {device}")
#     print(f"  {'TAFIM Epsilon:':<20} {args.tafim_epsilon:.4f}")
#     print(f"  {'TAFIM Alpha:':<20} {args.tafim_alpha:.4f}")
#     print(f"  {'TAFIM Steps:':<20} {args.tafim_steps}")

#     # Use non-shuffling transform for evaluation
#     data_transform = transforms.Compose([transforms.Resize((112, 112)), transforms.ToTensor()])
#     test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=data_transform)
#     test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
#     num_classes = 540 if args.data_mode == "vggface2" else len(test_dataset.classes)
#     print(f"→ Found {num_classes} classes. Evaluating on {len(test_dataset)} test images.")

#     # Rebuild the Model Architecture
#     model = ViTs_face(
#         loss_type=args.head, GPU_ID=gpu_ids, num_class=num_classes, image_size=112, 
#         patch_size=8, ac_patch_size=12, pad=4, dim=cfg['EMBEDDING_SIZE'], 
#         depth=args.vit_depth, heads=8, mlp_dim=2048, lora_rank=args.lora_rank
#     )
    
#     # Load the saved weights from Task 1
#     try:
#         # Here we don't expect LoRA keys, so strict=True is fine.
#         model.load_state_dict(torch.load(args.input_model_path, map_location=device, weights_only=True), strict=True)
#         print("→ Successfully loaded model weights.")
#     except Exception as e:
#         print(f"\nERROR: Could not load model weights. Ensure all architecture args match Task 1.")
#         print(f"Pytorch Error: {e}")
#         return

#     model.to(device)
#     model.eval()

#     # Evaluation counters
#     correct, total = 0, 0
#     class_correct = torch.zeros(num_classes).to(device)
#     class_total = torch.zeros(num_classes).to(device)

#     print("\n" + "#"*60); print("### Starting TAFIM Attack and Evaluation ###"); print("#"*60 + "\n")
    
#     for images, labels in tqdm(test_loader, desc="Attacking and Evaluating"):
#         images, labels = images.to(device), labels.to(device)
        
#         # --- TAFIM Attack Generation ---
#         perturbed_images = tafim_attack(
#             model, images, labels, 
#             eps=args.tafim_epsilon, alpha=args.tafim_alpha, steps=args.tafim_steps
#         )

#         # --- Evaluate on the Adversarial Examples ---
#         with torch.no_grad():
#             outputs, _ = model(perturbed_images.float(), labels)
#             _, predicted = torch.max(outputs.data, 1)
            
#             total += labels.size(0)
#             correct += (predicted == labels).sum().item()
            
#             for i in range(len(labels)):
#                 label = labels[i]
#                 class_total[label] += 1
#                 if predicted[i] == label:
#                     class_correct[label] += 1

#     # --- Print Results ---
#     print("\n" + "="*60); print("### Evaluation Results on TAFIM Adversarial Examples ###"); print("="*60)
    
#     overall_accuracy = 100 * correct / total
#     print(f"\n{'Overall Accuracy under TAFIM Attack:':<40} {overall_accuracy:.2f}%")
    
#     print("\n--- Per-Class Accuracies ---")
#     class_correct = class_correct.cpu()
#     class_total = class_total.cpu()
#     class_names = test_dataset.classes
#     for i in range(num_classes):
#         if class_total[i] > 0:
#             class_acc = 100 * class_correct[i] / class_total[i]
#             print(f"  Class '{class_names[i]}' ({int(class_total[i])} samples): {class_acc:.2f}%")
#         else:
#             print(f"  Class '{class_names[i]}' (0 samples): N/A")
            
#     print("\n✅ TAFIM evaluation complete.")

# if __name__ == "__main__":
#     main()



import os, argparse, torch, torch.nn as nn, torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
import random
import numpy as np

from vit_pytorch_face.vits_face import ViTs_face
from config import get_config

def tafim_attack(model, images, labels, eps, alpha, steps):
    original_images = images.clone().detach()
    perturbed_images = images.clone().detach()
    for _ in range(steps):
        perturbed_images.requires_grad = True
        logits, _ = model(perturbed_images.float(), labels)
        model.zero_grad()
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        with torch.no_grad():
            grad_sign = perturbed_images.grad.sign()
            perturbed_images = perturbed_images + alpha * grad_sign
            eta = torch.clamp(perturbed_images - original_images, -eps, eps)
            perturbed_images = torch.clamp(original_images + eta, 0, 1)
    return perturbed_images.detach()

def parse_args():
    p = argparse.ArgumentParser(description="Task 2: Evaluate ViT model under TAFIM attack with attack fraction.")
    # Model and data
    p.add_argument("--input_model_path", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    # TAFIM attack params
    p.add_argument("--tafim_epsilon", type=float, default=0.02)
    p.add_argument("--tafim_alpha", type=float, default=0.007)
    p.add_argument("--tafim_steps", type=int, default=10)
    # Model rebuild params
    p.add_argument("-w", "--workers_id", default="0", type=str)
    p.add_argument("-b", "--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("-d", "--data_mode", default="vggface2", type=str)
    p.add_argument("-n", "--net", default="ViTs", type=str)
    p.add_argument("-head", "--head", default="Softmax", type=str)
    p.add_argument("--vit_depth", type=int, default=6)
    p.add_argument("--lora_rank", type=int, default=8)
    # Dummy config args
    p.add_argument("-e", "--epochs", type=int, default=1)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--outdir", type=str, default="./temp_out")
    p.add_argument("--loss_type", default="ArcFace", type=str)
    p.add_argument("--lr", type=float, default=0.1)
    # Attack fraction
    p.add_argument("--attack_fraction", type=float, default=1.0, help="Fraction of test set to attack (0 < f ≤ 1)")
    p.add_argument("--random_seed", type=int, default=42)
    return p.parse_args()

def main():
    args = parse_args()
    cfg = get_config(args) 
    device = cfg['DEVICE']
    gpu_ids = cfg['GPU_ID']

    print("\n" + "="*60)
    print("### Task 2: Evaluating ViT Model under TAFIM (PGD) Attack ###")
    print("="*60)
    print(f"  Model Path:        {args.input_model_path}")
    print(f"  Device:            {device}")
    print(f"  TAFIM Epsilon:     {args.tafim_epsilon:.4f}")
    print(f"  TAFIM Alpha:       {args.tafim_alpha:.4f}")
    print(f"  TAFIM Steps:       {args.tafim_steps}")
    print(f"  Attack Fraction:   {args.attack_fraction:.2f}")

    data_transform = transforms.Compose([transforms.Resize((112, 112)), transforms.ToTensor()])
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=data_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    num_classes = 540 if args.data_mode == "vggface2" else len(test_dataset.classes)
    print(f"→ Found {num_classes} classes. Evaluating on {len(test_dataset)} test images.")

    # Build the model
    model = ViTs_face(
        loss_type=args.head, GPU_ID=gpu_ids, num_class=num_classes, image_size=112, 
        patch_size=8, ac_patch_size=12, pad=4, dim=cfg['EMBEDDING_SIZE'], 
        depth=args.vit_depth, heads=8, mlp_dim=2048, lora_rank=args.lora_rank
    )
    try:
        model.load_state_dict(torch.load(args.input_model_path, map_location=device, weights_only=True), strict=True)
        print("→ Successfully loaded model weights.")
    except Exception as e:
        print("\nERROR: Could not load model weights. Ensure all architecture args match Task 1.")
        print(f"Pytorch Error: {e}")
        return
    model.to(device)
    model.eval()

    # Select attack indices
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    n_total = len(test_dataset)
    n_attack = int(args.attack_fraction * n_total)
    indices = list(range(n_total))
    random.shuffle(indices)
    attack_indices = set(indices[:n_attack])
    clean_indices = set(indices[n_attack:])

    print(f"Attacking {len(attack_indices)} samples, clean: {len(clean_indices)}")

    # Evaluation counters
    clean_correct, clean_total = 0, 0
    attack_correct, attack_total = 0, 0
    overall_correct, overall_total = 0, 0

    img_idx = 0
    for images, labels in tqdm(test_loader, desc="Evaluating (TAFIM)"):
        images, labels = images.to(device), labels.to(device)
        batch_size = images.size(0)
        for i in range(batch_size):
            global_idx = img_idx + i
            img = images[i].unsqueeze(0)
            lbl = labels[i].unsqueeze(0)
            if global_idx in attack_indices:
                # TAFIM attack
                perturbed = tafim_attack(
                    model, img, lbl, 
                    eps=args.tafim_epsilon, alpha=args.tafim_alpha, steps=args.tafim_steps
                )
                with torch.no_grad():
                    out, _ = model(perturbed.float(), lbl)
                    pred = torch.argmax(out.data, 1)
                    attack_correct += (pred == lbl).sum().item()
                    attack_total += 1
                    overall_correct += (pred == lbl).sum().item()
                    overall_total += 1
            else:
                with torch.no_grad():
                    out, _ = model(img.float(), lbl)
                    pred = torch.argmax(out.data, 1)
                    clean_correct += (pred == lbl).sum().item()
                    clean_total += 1
                    overall_correct += (pred == lbl).sum().item()
                    overall_total += 1
        img_idx += batch_size

    print("\n" + "="*60)
    if clean_total > 0:
        print(f"Clean sample accuracy   ({clean_total} images):  {100.0 * clean_correct/clean_total:.2f}%")
    else:
        print("Clean sample accuracy: N/A")
    if attack_total > 0:
        print(f"Attacked sample accuracy({attack_total} images): {100.0 * attack_correct/attack_total:.2f}%")
    else:
        print("Attacked sample accuracy: N/A")
    print(f"Overall test accuracy   ({overall_total} images):    {100.0 * overall_correct/overall_total:.2f}%")
    print("="*60)

if __name__ == "__main__":
    main()
