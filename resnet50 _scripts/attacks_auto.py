# FILE: attacks.py

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from autoattack import AutoAttack

def auto_attack(model, images, labels, eps=8/255):
    """
    Performs AutoAttack on a batch of images using a self-normalizing wrapper.
    This is the most robust way to ensure correctness.
    
    Args:
        model: The base model (e.g., ResNet) that expects NORMALIZED inputs.
        images: Input images in the [0, 1] range.
        labels: True labels for the images.
        eps: The L-infinity perturbation budget.
    
    Returns:
        Adversarial images in the [0, 1] range.
    """
    device = images.device
    model.eval()

    # Define the wrapper class INSIDE the function.
    # This wrapper bakes the normalization into the model.
    class NormalizedModel(nn.Module):
        def __init__(self, model_to_wrap):
            super().__init__()
            self.model = model_to_wrap
            self.normalize = transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )

        def forward(self, x):
            # The attack library gives us [0,1] images. We normalize them first.
            return self.model(self.normalize(x))

    # Create an instance of the wrapped model and move it to the correct device.
    adversary_model = NormalizedModel(model).to(device)

    # Initialize the AutoAttack adversary with the wrapped model.
    adversary = AutoAttack(
        adversary_model,
        norm='Linf',
        eps=eps,
        version='standard',
        verbose=False,
        device=device
    )
    
    # Run the attack. The library gets [0,1] images and handles everything.
    x_adv = adversary.run_standard_evaluation(images, labels)
    
    return x_adv