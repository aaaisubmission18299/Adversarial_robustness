import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
from tqdm import tqdm
import random
import numpy as np

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a model's robustness: attack only a fraction of the test set.")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--input_model_path", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--fgsm_eps", type=float, default=0.03)
    p.add_argument("--attack_fraction", type=float, default=0.1, help="Fraction of test set to attack (0 < f < 1)")
    p.add_argument("--random_seed", type=int, default=42)
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"→ Using device: {device}")
    print(f"→ FGSM attack epsilon: {args.fgsm_eps}")
    print(f"→ Attack fraction: {args.attack_fraction:.2f}")

    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    tf_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_test)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    num_classes = len(test_dataset.classes)
    class_names = test_dataset.classes

    n_total = len(test_dataset)
    n_attack = int(args.attack_fraction * n_total)
    indices = list(range(n_total))
    random.shuffle(indices)
    attack_indices = set(indices[:n_attack])
    clean_indices  = set(indices[n_attack:])

    print(f"→ Test images: {n_total}, Attacked: {len(attack_indices)}, Clean: {len(clean_indices)}")

    # Load model
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    print(f"→ Loading weights from: {args.input_model_path}")
    model.load_state_dict(torch.load(args.input_model_path, map_location=device))
    model.to(device)
    model.eval()
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    # Storage for separate accuracy reporting
    clean_correct = 0
    attack_correct = 0
    clean_total = 0
    attack_total = 0
    overall_correct = 0
    all_total = 0

    clean_preds, clean_labels = [], []
    attack_preds, attack_labels = [], []

    # Evaluation
    pbar = tqdm(enumerate(test_loader), total=len(test_loader), desc="Evaluating")
    img_idx = 0
    for batch_idx, (images, labels) in pbar:
        images, labels = images.to(device), labels.to(device)
        batch_size = images.shape[0]
        for i in range(batch_size):
            global_idx = img_idx + i
            img = images[i].unsqueeze(0)
            lbl = labels[i].unsqueeze(0)
            if global_idx in attack_indices:
                # ATTACKED SAMPLE
                img_adv = img.clone().detach().requires_grad_(True)
                with torch.enable_grad():
                    out = model(normalize(img_adv))
                    loss = F.cross_entropy(out, lbl)
                    model.zero_grad()
                    loss.backward()
                    grad = img_adv.grad.data
                    img_adv = img_adv + args.fgsm_eps * grad.sign()
                    img_adv = torch.clamp(img_adv, 0, 1)
                with torch.no_grad():
                    pred = model(normalize(img_adv)).argmax(dim=1)
                attack_preds.append(pred.item())
                attack_labels.append(lbl.item())
                attack_correct += (pred == lbl).sum().item()
                attack_total += 1
            else:
                # CLEAN SAMPLE
                with torch.no_grad():
                    pred = model(normalize(img)).argmax(dim=1)
                clean_preds.append(pred.item())
                clean_labels.append(lbl.item())
                clean_correct += (pred == lbl).sum().item()
                clean_total += 1
            # For overall stats
            overall_correct += (pred == lbl).sum().item()
            all_total += 1
        img_idx += batch_size

    print("\n" + "="*60)
    print(f"Clean sample accuracy   ({clean_total} images):  {100.0 * clean_correct/clean_total:.2f}%")
    print(f"Attacked sample accuracy({attack_total} images): {100.0 * attack_correct/attack_total:.2f}%")
    print(f"Overall test accuracy   ({all_total} images):    {100.0 * overall_correct/all_total:.2f}%")
    print("="*60)

if __name__ == "__main__":
    main()
