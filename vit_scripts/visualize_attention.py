# FILE: visualize_attention.py (Corrected)

import os, argparse, copy, types
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from tqdm import tqdm

from vit_pytorch_face.vits_face import ViTs_face
from einops import rearrange # Required by the Attention module's source

# =============================================================================
# --- Visualization and Attack Functions ---

def fgsm_attack(model, image_tensor, label_tensor, eps):
    """Generates a single FGSM attacked image."""
    model.eval()
    image_adv = image_tensor.clone().detach().requires_grad_(True)
    
    # --- THIS IS THE FIX ---
    # Use the correct variable name `label_tensor`
    logits, _ = model(image_adv.float(), label_tensor)
    loss = F.cross_entropy(logits, label_tensor)
    # --- END OF FIX ---
    
    model.zero_grad(); loss.backward()
    if image_adv.grad is None: return image_tensor.detach()
    grad_sign = image_adv.grad.data.sign()
    return torch.clamp(image_adv + eps * grad_sign, 0, 1).detach()

def get_attention_map(model, image_tensor, label_tensor):
    """Gets the averaged attention map by temporarily replacing the Attention.forward method."""
    model.eval()
    attention_maps = []
    
    def new_attention_forward(self, x, mask=None):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), qkv)
        dots = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale
        attn = dots.softmax(dim=-1)
        attention_maps.append(attn) # Capture the attention map
        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)

    original_forwards = []
    for block in model.transformer.layers:
        attn_module = block[0].fn.fn
        original_forwards.append(attn_module.forward)
        attn_module.forward = types.MethodType(new_attention_forward, attn_module)

    with torch.no_grad():
        model(image_tensor.float(), label_tensor)
        
    for i, block in enumerate(model.transformer.layers):
        block[0].fn.fn.forward = original_forwards[i] # Restore original method
        
    if not attention_maps: raise ValueError("Could not capture any attention maps.")

    attention_map_stack = torch.stack(attention_maps).squeeze(1)
    attention_map = torch.mean(attention_map_stack, dim=1) # Average across heads
    
    residual_att = torch.eye(attention_map.size(2), device=image_tensor.device)
    aug_att_mat = attention_map + residual_att
    aug_att_mat = aug_att_mat / aug_att_mat.sum(axis=-1).unsqueeze(-1)
    joint_attentions = torch.zeros_like(aug_att_mat)
    joint_attentions[0] = aug_att_mat[0]
    for i in range(1, len(aug_att_mat)):
        joint_attentions[i] = torch.matmul(aug_att_mat[i], joint_attentions[i-1])
    v = joint_attentions[-1, 0, 1:]
    grid_size = int(np.sqrt(v.size(0)))
    mask = v.reshape(grid_size, grid_size).detach().cpu().numpy()
    return mask

def plot_visualizations(original_img, attacked_img, clean_mask, expert_attacked_mask, unlearned_mask, output_path):
    fig, axs = plt.subplots(1, 5, figsize=(25, 5)); plt.tight_layout()
    axs[0].imshow(original_img); axs[0].set_title("1. Original Clean Image"); axs[0].axis('off')
    axs[1].imshow(original_img); axs[1].imshow(clean_mask, cmap='jet', alpha=0.5); axs[1].set_title("2. Expert's Attention (Clean)"); axs[1].axis('off')
    axs[2].imshow(attacked_img); axs[2].set_title("3. Attacked Image (FGSM)"); axs[2].axis('off')
    axs[3].imshow(attacked_img); axs[3].imshow(expert_attacked_mask, cmap='jet', alpha=0.5); axs[3].set_title("4. Expert's Attention (Attacked)"); axs[3].axis('off')
    axs[4].imshow(attacked_img); axs[4].imshow(unlearned_mask, cmap='jet', alpha=0.5); axs[4].set_title("5. Unlearned Model's Attention"); axs[4].axis('off')
    fig.savefig(output_path, bbox_inches='tight'); plt.close()
    print(f"✅ Visualization saved to {output_path}")

def parse_args():
    p = argparse.ArgumentParser(description="Visualize ViT model attention.")
    p.add_argument("--image_path", required=True); p.add_argument("--true_label", required=True, type=int)
    p.add_argument("--expert_model_path", required=True); p.add_argument("--unlearned_model_path", required=True)
    p.add_argument("--output_path", default="./attention_visualization.png"); p.add_argument("--device", default="cuda:0")
    p.add_argument("--fgsm_eps", default=0.03, type=float); p.add_argument("--num_classes", default=540, type=int)
    p.add_argument("--head", default="ArcFace", type=str); p.add_argument("--depth", default=6, type=int)
    return p.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"→ Using device: {device}")

    def load_model(path, num_classes, lora_rank):
        # We need these imports for the model class definition
        from vit_pytorch_face.vit_face import Attention, FeedForward, PreNorm, Residual, Transformer
        
        model = ViTs_face(loss_type=args.head, GPU_ID=[int(device.index)], num_class=num_classes, depth=args.depth, 
                          image_size=112, patch_size=8, ac_patch_size=12, pad=4, dim=512, heads=8, mlp_dim=2048,
                          lora_rank=lora_rank)
        model.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
        return model.to(device)

    print("→ Loading models...")
    expert_model = load_model(args.expert_model_path, args.num_classes, lora_rank=0)
    unlearned_model = load_model(args.unlearned_model_path, args.num_classes, lora_rank=8)
    print("→ Models loaded successfully.")
    
    tf = transforms.Compose([transforms.Resize((112, 112)), transforms.ToTensor()])
    original_pil_img = Image.open(args.image_path).convert("RGB")
    image_tensor = tf(original_pil_img).unsqueeze(0).to(device)
    label_tensor = torch.tensor([args.true_label]).to(device)

    attacked_tensor = fgsm_attack(expert_model, image_tensor, label_tensor, args.fgsm_eps)
    
    print("→ Generating attention maps...")
    clean_mask = get_attention_map(expert_model, image_tensor, label_tensor)
    expert_attacked_mask = get_attention_map(expert_model, attacked_tensor, label_tensor)
    unlearned_attacked_mask = get_attention_map(unlearned_model, attacked_tensor, label_tensor)
    
    attacked_pil_img = transforms.ToPILImage()(attacked_tensor.squeeze(0).cpu())
    plot_visualizations(
        original_pil_img, attacked_pil_img, 
        clean_mask, expert_attacked_mask, unlearned_attacked_mask,
        args.output_path
    )

if __name__ == "__main__":
    main()