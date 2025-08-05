# FILE: task4_visualize_tsne.py (Corrected for Missing Arguments)

import os, argparse, torch, torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms, torchvision.datasets as datasets
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from cka import cka, gram_linear
from vit_pytorch_face.vits_face import ViTs_face
import loralib as lora

# --- Feature Extraction Logic ---
features = {}
def get_features(name):
    def hook(model, input, output):
        features[name] = output[:, 0, :].detach().cpu().numpy()
    return hook

def register_hooks(model, layer_names):
    model_to_hook = model.module if isinstance(model, nn.DataParallel) else model
    for name, layer in model_to_hook.named_modules():
        if name in layer_names:
            layer.register_forward_hook(get_features(name))

def parse_args():
    p = argparse.ArgumentParser(description="Task 4: CKA Analysis of ViT Model Representations.")
    p.add_argument("--data_root", required=True); p.add_argument("--device", default="cuda:0")
    p.add_argument("--expert_model_path", required=True)
    p.add_argument("--unlearned_model_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--head", default="Softmax", type=str); p.add_argument("--depth", type=int, default=6)
    p.add_argument("--lora_rank", type=int, default=8); p.add_argument("--dim", type=int, default=512)
    p.add_argument("--heads", type=int, default=8); p.add_argument("--mlp_dim", type=int, default=2048)
    
    # --- THIS IS THE FIX: Add the missing model arguments ---
    p.add_argument("--image_size", type=int, default=112)
    p.add_argument("--patch_size", type=int, default=8)
    p.add_argument("--ac_patch_size", type=int, default=12)
    p.add_argument("--pad", type=int, default=4)
    # --- END OF FIX ---
    
    return p.parse_args()

def get_model_activations(model, dataloader, layer_names, device):
    model.eval(); model.to(device)
    register_hooks(model, layer_names)
    activations = {name: [] for name in layer_names}
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f"Extracting activations"):
            _ = model(images.float().to(device), labels.to(device))
            for name in layer_names:
                activations[name].append(features[name])
    for name in layer_names:
        activations[name] = np.concatenate(activations[name], axis=0)
    return activations

def main():
    args = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    # --- Data and Model Setup ---
    tf_test = transforms.Compose([transforms.Resize((112, 112)), transforms.ToTensor()])
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), transform=tf_test)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    num_classes = len(test_dataset.classes)
    gpu_ids = [int(args.device.split(':')[-1])]

    print("→ Loading models...")
    # --- THIS IS THE FIX: Pass the new arguments to the model constructor ---
    model_args = {
        'loss_type': args.head, 'GPU_ID': gpu_ids, 'num_class': num_classes, 
        'depth': args.depth, 'dim': args.dim, 'heads': args.heads, 'mlp_dim': args.mlp_dim,
        'image_size': args.image_size, 'patch_size': args.patch_size, 
        'ac_patch_size': args.ac_patch_size, 'pad': args.pad
    }
    
    expert_model = ViTs_face(**model_args, lora_rank=0)
    expert_model.load_state_dict(torch.load(args.expert_model_path, map_location="cpu"), strict=False)

    unlearned_model = ViTs_face(**model_args, lora_rank=args.lora_rank)
    unlearned_model.load_state_dict(torch.load(args.unlearned_model_path, map_location="cpu"), strict=False)
    # --- END OF FIX ---
    
    layer_names = [f"transformer.layers.{i}.1" for i in range(args.depth)]

    print("→ Performing CKA analysis on ViT blocks...")
    expert_activations = get_model_activations(expert_model, test_loader, layer_names, device)
    unlearned_activations = get_model_activations(unlearned_model, test_loader, layer_names, device)

    cka_scores = []
    for name in layer_names:
        print(f"  Calculating CKA for {name}...")
        gram_x = gram_linear(expert_activations[name])
        gram_y = gram_linear(unlearned_activations[name])
        cka_score = cka(gram_x, gram_y)
        cka_scores.append(cka_score)
        print(f"    -> CKA Similarity: {cka_score:.4f}")

    # Plotting the Results
    print("→ Generating CKA similarity plot...")
    plt.figure(figsize=(10, 6))
    plot_layer_names = [f"Block {i+1}" for i in range(args.depth)]
    sns.barplot(x=plot_layer_names, y=cka_scores, palette="mako")
    plt.title("CKA Similarity between Expert and Unlearned ViT Layers")
    plt.xlabel("Transformer Block")
    plt.ylabel("CKA Similarity Score")
    plt.ylim(0, 1.05)
    for i, score in enumerate(cka_scores):
        plt.text(i, score + 0.01, f"{score:.3f}", ha='center', fontweight='bold')
    
    # Correct the output path logic to save inside the directory
    plot_path = os.path.join(args.output_dir, "vit_cka_similarity_report.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ CKA analysis complete. Plot saved to: {plot_path}")

if __name__ == "__main__":
    main()