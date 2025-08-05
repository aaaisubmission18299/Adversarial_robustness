# # FILE: task2_tafim_evaluation.py (Final Corrected Version)

# import os, argparse, torch, torch.nn as nn, copy
# from torch.utils.data import DataLoader
# import torchvision.transforms as transforms, torchvision.datasets as datasets, torchvision.models as models
# from tqdm import tqdm
# from attacks import tafim_attack

# def parse_args():
#     p = argparse.ArgumentParser(description="Task 2: Evaluate a model's robustness under TAFIM attack.")
#     p.add_argument("--data_root", type=str, required=True); p.add_argument("--input_model_path", type=str, required=True)
#     p.add_argument("--device", type=str, default="cuda:0"); p.add_argument("--batch_size", type=int, default=32)
#     p.add_argument("--num_workers", type=int, default=8)
#     p.add_argument("--tafim_eps", type=float, default=0.004) # Start with a very weak attack (1/255)
#     p.add_argument("--tafim_steps", type=int, default=5)   # Use fewer steps to start
#     return p.parse_args()

# def main():
#     args = parse_args()
#     device = torch.device(args.device if torch.cuda.is_available() else "cpu")
#     print(f"→ Using device: {device}")

#     tf_test = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
#     test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_test)
#     test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
#     num_classes = len(test_dataset.classes)
#     class_names = test_dataset.classes

#     # Load the model and set to eval mode
#     model = models.resnet50(weights=None)
#     model.fc = nn.Linear(model.fc.in_features, num_classes)
#     model.load_state_dict(torch.load(args.input_model_path, map_location=device))
#     model.to(device)
#     model.eval()

#     normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

#     print("\n" + "#"*60); print("### Evaluating Model Performance Under TAFIM Attack ###"); print("#"*60 + "\n")
#     correct_predictions, class_correct, class_total = 0, [0]*num_classes, [0]*num_classes
    
#     for images, labels in tqdm(test_loader, desc="Attacking test set"):
#         images, labels = images.to(device), labels.to(device)
        
#         # ================== THIS IS THE CORE FIX ==================
#         # 1. Create a pristine copy of the model for the attack function
#         model_for_attack = copy.deepcopy(model)
        
#         # 2. Pass this isolated copy to the attack function
#         attacked_images = tafim_attack(
#             model_for_attack, images, labels, normalize, 
#             eps=args.tafim_eps, steps=args.tafim_steps
#         )
#         # =========================================================

#         with torch.no_grad():
#             # 3. Use the original, untouched model for the final evaluation
#             outputs = model(normalize(attacked_images))
#             preds = outputs.argmax(dim=1)
            
#             for i in range(len(labels)):
#                 label, pred = labels[i], preds[i]
#                 if label == pred:
#                     correct_predictions += 1
#                     class_correct[label] += 1
#                 class_total[label] += 1

#     # Reporting
#     overall_accuracy = 100 * correct_predictions / len(test_dataset)
#     print("\n" + "="*50); print(f"Overall Test Accuracy (under TAFIM attack): {overall_accuracy:.2f}%"); print("="*50 + "\n")
#     print("-" * 55); print(f"{'Class ID':<10} | {'Class Name':<15} | {'Attacked Accuracy':<25}"); print("-" * 55)
#     for i in range(num_classes):
#         if class_total[i] > 0:
#             accuracy = 100 * class_correct[i] / class_total[i]
#             print(f"{i:<10} | {class_names[i]:<15} | {accuracy:.2f}%")
#     print("-" * 55)

# if __name__ == "__main__":
#     main()


import os, argparse, torch, torch.nn as nn, copy, random, numpy as np
from torch.utils.data import DataLoader
import torchvision.transforms as transforms, torchvision.datasets as datasets, torchvision.models as models
from tqdm import tqdm
from attacks import tafim_attack

def parse_args():
    p = argparse.ArgumentParser(description="Task 2: Evaluate a model's robustness under TAFIM attack (fractional).")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--input_model_path", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--tafim_eps", type=float, default=0.004)
    p.add_argument("--tafim_steps", type=int, default=5)
    p.add_argument("--attack_fraction", type=float, default=0.1, help="Fraction of test set to attack (0 < f < 1)")
    p.add_argument("--random_seed", type=int, default=42, help="Random seed for reproducibility")
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"→ Using device: {device}")
    print(f"→ TAFIM attack epsilon: {args.tafim_eps}")
    print(f"→ Attack fraction: {args.attack_fraction:.2f}")

    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    tf_test = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_test)
    num_classes = len(test_dataset.classes)
    class_names = test_dataset.classes

    n_total = len(test_dataset)
    n_attack = int(args.attack_fraction * n_total)
    indices = list(range(n_total))
    random.shuffle(indices)
    attack_indices = set(indices[:n_attack])
    clean_indices  = set(indices[n_attack:])

    print(f"→ Test images: {n_total}, Attacked: {len(attack_indices)}, Clean: {len(clean_indices)}")

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # Load model
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(args.input_model_path, map_location=device))
    model.to(device)
    model.eval()
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    # Accuracy stats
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
                # ATTACKED SAMPLE (TAFIM)
                img_adv = tafim_attack(
                    copy.deepcopy(model), img, lbl, normalize,
                    eps=args.tafim_eps, steps=args.tafim_steps
                )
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
    #print(f"Clean sample accuracy   ({clean_total} images):  {100.0 * clean_correct/clean_total:.2f}%" if clean_total > 0 else "Clean sample accuracy: N/A")
    print(f"Attacked sample accuracy({attack_total} images): {100.0 * attack_correct/attack_total:.2f}%" if attack_total > 0 else "Attacked sample accuracy: N/A")
    print(f"Overall test accuracy   ({all_total} images):    {100.0 * overall_correct/all_total:.2f}%")
    print("="*60)

if __name__ == "__main__":
    main()
