# # # FILE: task2_apgd_evaluation.py (Manual APGD Attack)

# # import os
# # import argparse
# # import torch
# # import torch.nn as nn
# # import torchvision.models as models
# # import torchvision.transforms as transforms
# # import torchvision.datasets as datasets
# # from torch.utils.data import DataLoader
# # from tqdm import tqdm

# # # =============================================================================
# # # --- Manual APGD-CE Attack Implementation ---
# # def apgd_attack(model, images, labels, eps=8/255, steps=100, n_restarts=1):
# #     """
# #     Performs a manual APGD-CE (Auto-PGD on Cross-Entropy) attack.
# #     This is the core component of AutoAttack.
# #     Assumes the model and images are already on the correct device.
# #     Assumes the model expects NORMALIZED images.
# #     """
# #     model.eval()
    
# #     max_loss = torch.zeros(images.shape[0]).to(images.device)
# #     adv_images = images.clone().detach()

# #     for _ in range(n_restarts):
# #         # Start with a random perturbation
# #         x_adv = images.detach() + torch.empty_like(images).uniform_(-eps, eps)
# #         x_adv = torch.clamp(x_adv, min=0, max=1).detach() # Note: Clamping in [0,1] space

# #         # --- APGD logic ---
# #         n_iter = steps
# #         step_size = eps * 2.0 # Initial large step size
# #         rho = 0.75 # Step size reduction factor
        
# #         # Checkpoints for step size reduction
# #         p_1 = int(n_iter * 0.22)
# #         p_2 = int(n_iter * 0.44)
# #         p_3 = int(n_iter * 0.66)
# #         p_4 = int(n_iter * 0.88)
        
# #         for i in range(n_iter):
# #             x_adv.requires_grad = True
            
# #             # Get logits from the normalized adversarial image
# #             logits = model(x_adv)
# #             loss_indiv = nn.CrossEntropyLoss(reduction='none')(logits, labels)
# #             loss = loss_indiv.sum()
            
# #             model.zero_grad()
# #             loss.backward()
            
# #             grad = x_adv.grad.data
            
# #             # --- Update Step Size ---
# #             if i == p_1: step_size /= 2.0
# #             elif i == p_2: step_size /= 2.0
# #             elif i == p_3: step_size /= 2.0
# #             elif i == p_4: step_size /= 2.0

# #             # --- Update Image ---
# #             x_adv = x_adv.detach() + step_size * grad.sign()
# #             # Project back into epsilon ball around original image
# #             delta = torch.clamp(x_adv - images, min=-eps, max=eps)
# #             x_adv = torch.clamp(images + delta, min=0, max=1).detach()

# #         # Check if this restart produced a better attack
# #         final_loss = nn.CrossEntropyLoss(reduction='none')(model(x_adv), labels)
# #         is_better = final_loss > max_loss
# #         max_loss = torch.where(is_better, final_loss, max_loss)
# #         adv_images = torch.where(is_better.view(-1, 1, 1, 1), x_adv, adv_images)

# #     return adv_images

# # # =============================================================================

# # def parse_args():
# #     p = argparse.ArgumentParser(description="Task 2: Evaluate robustness under manual APGD attack.")
# #     p.add_argument("--data_root", type=str, required=True); p.add_argument("--input_model_path", type=str, required=True)
# #     p.add_argument("--device", type=str, default="cuda:0"); p.add_argument("--batch_size", type=int, default=32)
# #     p.add_argument("--num_workers", type=int, default=8)
# #     p.add_argument("--attack_eps", type=float, default=1/255, help="Epsilon for APGD attack. Start small.")
# #     return p.parse_args()

# # def main():
# #     args = parse_args()
# #     device = torch.device(args.device if torch.cuda.is_available() else "cpu")
# #     print(f"→ Using device: {device}")

# #     # The dataloader now provides NORMALIZED images directly.
# #     # The attack function will work in this normalized space.
# #     tf_test = transforms.Compose([
# #         transforms.Resize((224, 224)),
# #         transforms.ToTensor(),
# #         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# #     ])
# #     test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_test)
# #     test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
# #     num_classes = len(test_dataset.classes)
# #     class_names = test_dataset.classes

# #     # Load the Fine-Tuned Model
# #     model = models.resnet50(weights=None)
# #     model.fc = nn.Linear(model.fc.in_features, num_classes)
# #     model.load_state_dict(torch.load(args.input_model_path, map_location=device))
# #     model.to(device)
# #     model.eval()

# #     print("\n" + "#"*60); print("### Evaluating Model Performance Under APGD Attack ###"); print("#"*60 + "\n")
# #     correct_predictions, class_correct, class_total = 0, [0]*num_classes, [0]*num_classes
    
# #     for images, labels in tqdm(test_loader, desc="Attacking test set"):
# #         images, labels = images.to(device), labels.to(device)
        
# #         # Generate APGD adversarial examples. The function gets the normalized images.
# #         attacked_images = apgd_attack(model, images, labels, eps=args.attack_eps, steps=20) # 20 steps is a decent attack

# #         # Predict on the attacked images. No extra normalization needed.
# #         with torch.no_grad():
# #             outputs = model(attacked_images)
# #             preds = outputs.argmax(dim=1)
            
# #             for i in range(len(labels)):
# #                 label, pred = labels[i], preds[i]
# #                 if label == pred:
# #                     correct_predictions += 1
# #                     class_correct[label] += 1
# #                 class_total[label] += 1

# #     # Reporting
# #     overall_accuracy = 100 * correct_predictions / len(test_dataset)
# #     print("\n" + "="*50); print(f"Overall Test Accuracy (under APGD attack): {overall_accuracy:.2f}%"); print("="*50 + "\n")
# #     print("-" * 55); print(f"{'Class ID':<10} | {'Class Name':<15} | {'Attacked Accuracy':<25}"); print("-" * 55)
# #     for i in range(num_classes):
# #         if class_total[i] > 0:
# #             accuracy = 100 * class_correct[i] / class_total[i]
# #             print(f"{i:<10} | {class_names[i]:<15} | {accuracy:.2f}%")
# #     print("-" * 55)

# # if __name__ == "__main__":
# #     main()



# import os
# import argparse
# import torch
# import torch.nn as nn
# import torchvision.models as models
# import torchvision.transforms as transforms
# import torchvision.datasets as datasets
# from torch.utils.data import DataLoader
# from tqdm import tqdm
# import random
# import numpy as np

# # --- Manual APGD-CE Attack Implementation ---
# def apgd_attack(model, images, labels, eps=0.02, steps=1, n_restarts=1):
#     model.eval()
#     max_loss = torch.zeros(images.shape[0]).to(images.device)
#     adv_images = images.clone().detach()

#     for _ in range(n_restarts):
#         x_adv = images.detach() + torch.empty_like(images).uniform_(-eps, eps)
#         x_adv = torch.clamp(x_adv, min=0, max=1).detach()
#         n_iter = steps
#         step_size = eps * 2.0
#         p_1, p_2, p_3, p_4 = int(n_iter * 0.22), int(n_iter * 0.44), int(n_iter * 0.66), int(n_iter * 0.88)

#         for i in range(n_iter):
#             x_adv.requires_grad = True
#             logits = model(x_adv)
#             loss_indiv = nn.CrossEntropyLoss(reduction='none')(logits, labels)
#             loss = loss_indiv.sum()
#             model.zero_grad()
#             loss.backward()
#             grad = x_adv.grad.data
#             if i == p_1: step_size /= 2.0
#             elif i == p_2: step_size /= 2.0
#             elif i == p_3: step_size /= 2.0
#             elif i == p_4: step_size /= 2.0
#             x_adv = x_adv.detach() + step_size * grad.sign()
#             delta = torch.clamp(x_adv - images, min=-eps, max=eps)
#             x_adv = torch.clamp(images + delta, min=0, max=1).detach()

#         final_loss = nn.CrossEntropyLoss(reduction='none')(model(x_adv), labels)
#         is_better = final_loss > max_loss
#         max_loss = torch.where(is_better, final_loss, max_loss)
#         adv_images = torch.where(is_better.view(-1, 1, 1, 1), x_adv, adv_images)

#     return adv_images

# def parse_args():
#     p = argparse.ArgumentParser(description="Task 2: Evaluate robustness under manual APGD attack (fractional).")
#     p.add_argument("--data_root", type=str, required=True)
#     p.add_argument("--input_model_path", type=str, required=True)
#     p.add_argument("--device", type=str, default="cuda:5")
#     p.add_argument("--batch_size", type=int, default=32)
#     p.add_argument("--num_workers", type=int, default=8)
#     p.add_argument("--attack_eps", type=float, default=0.02, help="Epsilon for APGD attack.")
#     p.add_argument("--attack_fraction", type=float, default=0.1, help="Fraction of test set to attack (0 < f <= 1)")
#     p.add_argument("--random_seed", type=int, default=42, help="Random seed for reproducibility.")
#     return p.parse_args()

# def main():
#     args = parse_args()
#     device = torch.device(args.device if torch.cuda.is_available() else "cpu")
#     print(f"→ Using device: {device}")
#     print(f"→ Attack epsilon: {args.attack_eps}")
#     print(f"→ Attack fraction: {args.attack_fraction}")

#     # Seed everything for reproducibility
#     random.seed(args.random_seed)
#     np.random.seed(args.random_seed)
#     torch.manual_seed(args.random_seed)

#     tf_test = transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
#     ])
#     test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_test)
#     test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

#     num_classes = len(test_dataset.classes)
#     class_names = test_dataset.classes

#     n_total = len(test_dataset)
#     n_attack = int(args.attack_fraction * n_total)
#     indices = list(range(n_total))
#     random.shuffle(indices)
#     attack_indices = set(indices[:n_attack])
#     clean_indices  = set(indices[n_attack:])

#     print(f"→ Test images: {n_total}, Attacked: {len(attack_indices)}, Clean: {len(clean_indices)}")

#     model = models.resnet50(weights=None)
#     model.fc = nn.Linear(model.fc.in_features, num_classes)
#     model.load_state_dict(torch.load(args.input_model_path, map_location=device))
#     model.to(device)
#     model.eval()

#     clean_correct = 0
#     attack_correct = 0
#     clean_total = 0
#     attack_total = 0
#     overall_correct = 0
#     all_total = 0

#     img_idx = 0
#     pbar = tqdm(enumerate(test_loader), total=len(test_loader), desc="Evaluating")
#     for batch_idx, (images, labels) in pbar:
#         images, labels = images.to(device), labels.to(device)
#         batch_size = images.shape[0]
#         for i in range(batch_size):
#             global_idx = img_idx + i
#             img = images[i].unsqueeze(0)
#             lbl = labels[i].unsqueeze(0)
#             if global_idx in attack_indices:
#                 # APGD attack
#                 img_adv = apgd_attack(model, img, lbl, eps=args.attack_eps, steps=1)
#                 with torch.no_grad():
#                     pred = model(img_adv).argmax(dim=1)
#                 attack_correct += (pred == lbl).sum().item()
#                 attack_total += 1
#             else:
#                 with torch.no_grad():
#                     pred = model(img).argmax(dim=1)
#                 clean_correct += (pred == lbl).sum().item()
#                 clean_total += 1
#             overall_correct += (pred == lbl).sum().item()
#             all_total += 1
#         img_idx += batch_size

#     print("\n" + "="*60)
#     if clean_total > 0:
#         print(f"Clean sample accuracy   ({clean_total} images):  {100.0 * clean_correct/clean_total:.2f}%")
#     else:
#         print("Clean sample accuracy: N/A")
#     if attack_total > 0:
#         print(f"Attacked sample accuracy({attack_total} images): {100.0 * attack_correct/attack_total:.2f}%")
#     else:
#         print("Attacked sample accuracy: N/A")
#     print(f"Overall test accuracy   ({all_total} images):    {100.0 * overall_correct/all_total:.2f}%")
#     print("="*60)

# if __name__ == "__main__":
#     main()



import os
import argparse
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
import random
import numpy as np
from collections import defaultdict

def apgd_attack(model, images, labels, eps=0.02, steps=1, n_restarts=1):
    model.eval()
    max_loss = torch.zeros(images.shape[0]).to(images.device)
    adv_images = images.clone().detach()
    for _ in range(n_restarts):
        x_adv = images.detach() + torch.empty_like(images).uniform_(-eps, eps)
        x_adv = torch.clamp(x_adv, min=0, max=1).detach()
        n_iter = steps
        step_size = eps * 2.0
        p_1, p_2, p_3, p_4 = int(n_iter * 0.22), int(n_iter * 0.44), int(n_iter * 0.66), int(n_iter * 0.88)
        for i in range(n_iter):
            x_adv.requires_grad = True
            logits = model(x_adv)
            loss_indiv = nn.CrossEntropyLoss(reduction='none')(logits, labels)
            loss = loss_indiv.sum()
            model.zero_grad()
            loss.backward()
            grad = x_adv.grad.data
            if i == p_1: step_size /= 2.0
            elif i == p_2: step_size /= 2.0
            elif i == p_3: step_size /= 2.0
            elif i == p_4: step_size /= 2.0
            x_adv = x_adv.detach() + step_size * grad.sign()
            delta = torch.clamp(x_adv - images, min=-eps, max=eps)
            x_adv = torch.clamp(images + delta, min=0, max=1).detach()
        final_loss = nn.CrossEntropyLoss(reduction='none')(model(x_adv), labels)
        is_better = final_loss > max_loss
        max_loss = torch.where(is_better, final_loss, max_loss)
        adv_images = torch.where(is_better.view(-1, 1, 1, 1), x_adv, adv_images)
    return adv_images

def parse_args():
    p = argparse.ArgumentParser(description="Task 2: Evaluate robustness under APGD attack with diverse classes.")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--input_model_path", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--attack_eps", type=float, default=0.02, help="Epsilon for APGD attack.")
    p.add_argument("--attack_fraction", type=float, default=0.1, help="Fraction of test set to attack (0 < f <= 1)")
    p.add_argument("--random_seed", type=int, default=42, help="Random seed for reproducibility.")
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"→ Using device: {device}")
    print(f"→ Attack epsilon: {args.attack_eps}")
    print(f"→ Attack fraction: {args.attack_fraction}")

    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    tf_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_test)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    num_classes = len(test_dataset.classes)
    class_names = test_dataset.classes
    n_total = len(test_dataset)
    n_attack = int(args.attack_fraction * n_total)

    # Group indices by class for diverse sampling
    class_to_indices = defaultdict(list)
    for idx, (img_path, target) in enumerate(test_dataset.samples):
        class_to_indices[target].append(idx)

    attack_indices = []
    per_class = max(1, n_attack // num_classes)
    remaining = n_attack

    # First pass: sample up to per_class from each class
    for cls in range(num_classes):
        idxs = class_to_indices[cls]
        n_this_class = min(len(idxs), per_class)
        attack_samples = random.sample(idxs, n_this_class)
        attack_indices.extend(attack_samples)
        remaining -= n_this_class

    # Second pass: if n_attack not met, fill remaining randomly from all classes
    if remaining > 0:
        all_other_indices = []
        for cls in range(num_classes):
            idxs = [i for i in class_to_indices[cls] if i not in attack_indices]
            all_other_indices.extend(idxs)
        if remaining > len(all_other_indices):
            remaining = len(all_other_indices)
        attack_indices.extend(random.sample(all_other_indices, remaining))

    attack_indices = set(attack_indices)
    clean_indices = set(range(n_total)) - attack_indices

    print(f"→ Test images: {n_total}, Attacked (diverse): {len(attack_indices)}, Clean: {len(clean_indices)}")

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(args.input_model_path, map_location=device))
    model.to(device)
    model.eval()

    clean_correct = 0
    attack_correct = 0
    clean_total = 0
    attack_total = 0
    overall_correct = 0
    all_total = 0

    img_idx = 0
    pbar = tqdm(enumerate(test_loader), total=len(test_loader), desc="Evaluating")
    for batch_idx, (images, labels) in pbar:
        images, labels = images.to(device), labels.to(device)
        batch_size = images.shape[0]
        for i in range(batch_size):
            global_idx = img_idx + i
            img = images[i].unsqueeze(0)
            lbl = labels[i].unsqueeze(0)
            if global_idx in attack_indices:
                img_adv = apgd_attack(model, img, lbl, eps=args.attack_eps, steps=1)
                with torch.no_grad():
                    pred = model(img_adv).argmax(dim=1)
                attack_correct += (pred == lbl).sum().item()
                attack_total += 1
            else:
                with torch.no_grad():
                    pred = model(img).argmax(dim=1)
                clean_correct += (pred == lbl).sum().item()
                clean_total += 1
            overall_correct += (pred == lbl).sum().item()
            all_total += 1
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
    print(f"Overall test accuracy   ({all_total} images):    {100.0 * overall_correct/all_total:.2f}%")
    print("="*60)

if __name__ == "__main__":
    main()
