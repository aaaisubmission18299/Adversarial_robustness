# FILE: task1_finetune_and_evaluate.py (Final Version for Per-Class Accuracy)

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
from tqdm import tqdm

def parse_args():
    p = argparse.ArgumentParser(description="Task 1: Fine-tune ResNet50 and evaluate per-class accuracy.")
    p.add_argument("--data_root", type=str, required=True, help="Path to CASIA-100 data with train/ and test/ folders.")
    p.add_argument("--output_model_path", type=str, required=True, help="Path to save the final fine-tuned .pth model.")
    p.add_argument("--device", type=str, default="cuda:0", help="Computation device (e.g., 'cuda:0' or 'cpu').")
    p.add_argument("--batch_size", type=int, default=128, help="Batch size for training.")
    p.add_argument("--num_workers", type=int, default=8, help="Number of dataloader workers.")
    p.add_argument("--epochs", type=int, default=30, help="Number of epochs for fine-tuning.")
    p.add_argument("--lr", type=float, default=1e-2, help="Peak learning rate for OneCycleLR.")
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"→ Using device: {device}")

    # --- 1. Dataset and Dataloader Setup ---
    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(os.path.join(args.data_root, "train"), transform=tf_train)
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_test)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    num_classes = len(train_dataset.classes)
    class_names = train_dataset.classes
    print(f"→ Found {num_classes} classes. Training on {len(train_dataset)} images.")

    # --- 2. Model Build ---
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.to(device)

    # --- 3. Fine-Tuning Phase ---
    print("\n" + "#"*60); print("### Fine-Tuning the Model ###"); print("#"*60 + "\n")
    
    for name, param in model.named_parameters():
        if name.startswith(("layer3", "layer4", "fc")):
            param.requires_grad = True
        else:
            param.requires_grad = False
            
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"→ Number of trainable parameters: {trainable_params:,}")

    optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader))
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Fine-Tuning Epoch {epoch}/{args.epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            pbar.set_postfix(loss=loss.item(), lr=scheduler.get_last_lr()[0])

    print("\n→ Fine-tuning complete.")
    
    # --- 4. Evaluation Phase ---
    print("\n" + "#"*60); print("### Evaluating the Fine-Tuned Model ###"); print("#"*60 + "\n")

    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Running inference on test set"):
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # --- 5. Reporting ---
    correct_predictions = 0
    class_correct = [0] * num_classes
    class_total = [0] * num_classes

    for i in range(len(all_labels)):
        label = all_labels[i]
        pred = all_preds[i]
        if label == pred:
            correct_predictions += 1
            class_correct[label] += 1
        class_total[label] += 1
        
    overall_accuracy = 100 * correct_predictions / len(all_labels)
    print("\n" + "="*40)
    print(f"Overall Test Accuracy: {overall_accuracy:.2f}%")
    print("="*40 + "\n")

    print("-" * 45)
    print(f"{'Class ID':<10} | {'Class Name':<15} | {'Accuracy':<15}")
    print("-" * 45)
    for i in range(num_classes):
        if class_total[i] > 0:
            accuracy = 100 * class_correct[i] / class_total[i]
            print(f"{i:<10} | {class_names[i]:<15} | {accuracy:.2f}%")
        else:
            print(f"{i:<10} | {class_names[i]:<15} | No samples in test set")
    print("-" * 45)
    
    # --- 6. Save the final model ---
    os.makedirs(os.path.dirname(args.output_model_path), exist_ok=True)
    torch.save(model.state_dict(), args.output_model_path)
    print(f"\n✅ Fine-tuned model saved to: {args.output_model_path}")

if __name__ == "__main__":
    main()