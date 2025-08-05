# FILE: task2_vit_evaluation.py (Final, Self-Contained, Failsafe Version)

import os, argparse, torch, torch.nn as nn, torch.optim as optim, torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms, torchvision.datasets as datasets
from tqdm import tqdm

from vit_pytorch_face.vits_face import ViTs_face

def parse_args():
    p = argparse.ArgumentParser(description="Task 2: Evaluate a ViT's robustness.")
    p.add_argument("--data_root", required=True); p.add_argument("--input_model_path", required=True)
    p.add_argument("--device", default="cuda:0"); p.add_argument("--batch_size", default=64, type=int)
    p.add_argument("--attack_eps", default=1/255, type=float, help="Start with a very weak attack.")
    p.add_argument("--attack_steps", default=7, type=int)
    p.add_argument("--attack_alpha", default=0.5/255, type=float)
    # Args to build the model structure
    p.add_argument("--head", default="ArcFace", type=str); p.add_argument("--depth", default=6, type=int)
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"→ Using device: {device}")

    # Dataloader provides UN-NORMALIZED images in [0, 1] range.
    tf_test = transforms.Compose([transforms.Resize((112, 112)), transforms.ToTensor()])
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_test)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    num_classes = len(test_dataset.classes)
    class_names = test_dataset.classes

    # Build the non-LoRA model to match the checkpoint
    gpu_ids = [int(args.device.split(':')[-1])]
    model = ViTs_face(
        loss_type=args.head, GPU_ID=gpu_ids, num_class=num_classes, depth=args.depth, lora_rank=0
    )
    print(f"→ Loading fine-tuned weights from: {args.input_model_path}")
    model.load_state_dict(torch.load(args.input_model_path, map_location="cpu"), strict=False)
    model.to(device)
    model.eval()

    # Define the normalization transform
    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    print("\n" + "#"*60); print("### Evaluating ViT Performance Under PGD Attack ###"); print("#"*60 + "\n")
    
    # --- Evaluation Logic ---
    clean_correct, attacked_correct, total = 0, 0, 0
    clean_class_correct, attacked_class_correct, class_total = [0]*num_classes, [0]*num_classes, [0]*num_classes

    for images, labels in tqdm(test_loader, desc="Attacking and Evaluating"):
        images, labels = images.to(device), labels.to(device)
        
        # --- 1. Evaluate on Clean Images ---
        with torch.no_grad():
            clean_outputs, _ = model(images.float(), labels)
            clean_preds = clean_outputs.argmax(1)
            clean_correct += (clean_preds == labels).sum().item()
        
        # --- 2. Generate Attacked Images (PGD) ---
        # The attack works on un-normalized [0,1] images
        adv_images = images.clone().detach()
        adv_images = adv_images + torch.empty_like(adv_images).uniform_(-args.attack_eps, args.attack_eps)
        adv_images = torch.clamp(adv_images, 0, 1)

        for _ in range(args.attack_steps):
            adv_images.requires_grad = True
            # The model needs normalized input to calculate gradients
            outputs_for_attack, _ = model(normalize(adv_images).float(), labels)
            loss = F.cross_entropy(outputs_for_attack, labels)
            model.zero_grad()
            loss.backward()
            
            # Update the un-normalized adversarial image
            adv_images = adv_images.detach() + args.attack_alpha * adv_images.grad.sign()
            delta = torch.clamp(adv_images - images, min=-args.attack_eps, max=args.attack_eps)
            adv_images = torch.clamp(images + delta, min=0, max=1).detach()
            
        # --- 3. Evaluate on Attacked Images ---
        with torch.no_grad():
            attacked_outputs, _ = model(normalize(adv_images).float(), labels)
            attacked_preds = attacked_outputs.argmax(1)
            attacked_correct += (attacked_preds == labels).sum().item()

        # --- 4. Tally Per-Class Results ---
        for i in range(len(labels)):
            label = labels[i].item()
            class_total[label] += 1
            if clean_preds[i] == label:
                clean_class_correct[label] += 1
            if attacked_preds[i] == label:
                attacked_class_correct[label] += 1
        
        total += labels.size(0)

    # --- 5. Reporting ---
    print("\n" + "="*50); print("### Final Performance Report ###"); print("="*50 + "\n")
    print(f"Overall Clean Accuracy: {100 * clean_correct / total:.2f}%")
    print(f"Overall Attacked Accuracy: {100 * attacked_correct / total:.2f}%")
    print("\n" + "-" * 55)
    print(f"{'Class Name':<15} | {'Clean Accuracy':<20} | {'Attacked Accuracy':<20}")
    print("-" * 55)
    for i in range(num_classes):
        if class_total[i] > 0:
            clean_acc = 100 * clean_class_correct[i] / class_total[i]
            attacked_acc = 100 * attacked_class_correct[i] / class_total[i]
            print(f"{class_names[i]:<15} | {clean_acc:<19.2f}% | {attacked_acc:<19.2f}%")
    print("-" * 55)


if __name__ == "__main__":
    main()