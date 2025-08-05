import torch
import torch.nn as nn
import sys
sys.path.append('/storage/pk_mridul/GS-LoRA-master')
from vit_pytorch_face import ViT_face
from vit_pytorch_face import ViTs_face
from util.utils import get_val_data, perform_val
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import argparse
import os
import numpy as np

def parse_arguments(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to the pretrained model")
    parser.add_argument("--network", default="VIT", help="Network type")
    parser.add_argument("--batch_size", type=int, default=20, help="Batch size")
    parser.add_argument("--lora_rank", type=int, default=0, help="LoRA rank")
    parser.add_argument("--lora_pos", type=str, default="FFN", help="LoRA position")
    parser.add_argument("--depth", type=int, default=6, help="Depth of the model")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers")
    parser.add_argument("-w", "--workers_id", default="cpu", type=str, help="GPU IDs or CPU")
    return parser.parse_args(argv)

def auto_attack(images, model, labels, epsilon=0.03):
    images = images.clone().detach().requires_grad_(True)
    outputs, _ = model(images, labels)
    loss = nn.CrossEntropyLoss()(outputs, labels)
    model.zero_grad()
    loss.backward()
    perturbed_images = images + epsilon * images.grad.sign()
    return torch.clamp(perturbed_images, 0, 1)

def tafim_attack(images, model, labels, epsilon=0.03):
    images = images.clone().detach().requires_grad_(True)
    target_labels = (labels + 1) % 100  # Change the label to a different target
    outputs, _ = model(images, target_labels)
    loss = -nn.CrossEntropyLoss()(outputs, target_labels)  # Minimize target loss
    model.zero_grad()
    loss.backward()
    perturbed_images = images + epsilon * images.grad.sign()
    return torch.clamp(perturbed_images, 0, 1)

def one_pixel_attack(images, model, labels, pixels=1):
    images = images.clone().detach()
    for i in range(images.shape[0]):
        for _ in range(pixels):
            x = np.random.randint(0, images.shape[2])
            y = np.random.randint(0, images.shape[3])
            images[i, :, x, y] = torch.rand(3).to(images.device)
    return images

def main(args):
    print(args)
    GPU_ID = [int(i) for i in args.workers_id.split(",")]
    DEVICE = torch.device("cuda:%d" % GPU_ID[0])
    NUM_CLASS = 100

    if args.network == "VIT":
        model = ViT_face(
            image_size=112,
            patch_size=8,
            loss_type="CosFace",
            GPU_ID=GPU_ID,
            num_class=NUM_CLASS,
            dim=512,
            depth=args.depth,
            heads=8,
            mlp_dim=2048,
            dropout=0.1,
            emb_dropout=0.1,
            lora_rank=args.lora_rank,
            lora_pos=args.lora_pos,
        )
    elif args.network == "VITs":
        model = ViTs_face(
            loss_type="CosFace",
            GPU_ID=GPU_ID,
            num_class=NUM_CLASS,
            image_size=112,
            patch_size=8,
            ac_patch_size=12,
            pad=4,
            dim=512,
            depth=args.depth,
            heads=8,
            mlp_dim=2048,
            dropout=0.1,
            emb_dropout=0.1,
            lora_rank=args.lora_rank,
        )

    model_root = args.model
    print(os.path.join(os.getcwd(), model_root))
    model.load_state_dict(torch.load(os.path.join(os.getcwd(), model_root)), strict=False)
    model.to(DEVICE)
    model.eval()

    data_transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    test_dataset = datasets.ImageFolder(
        root="/storage/pk_mridul/GS-LoRA-master/casia_webface/faces_webface_112x112_sub100_train_test/test",
        transform=data_transform,
    )
    testloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    attack_methods = {'AutoAttack': auto_attack, 'TAFIM': tafim_attack, 'OnePixel': one_pixel_attack}
    for attack_name, attack_function in attack_methods.items():
        print(f"Applying {attack_name}...")
        correct = 0
        total = 0
        class_correct = [0] * NUM_CLASS
        class_total = [0] * NUM_CLASS
        
        for images, labels in testloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE).long()
            adv_images = attack_function(images, model, labels)
            
            outputs, _ = model(adv_images, labels)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            for i in range(labels.size(0)):
                label = labels[i].item()
                class_correct[label] += (predicted[i] == label).item()
                class_total[label] += 1

        accuracy = 100 * correct / total
        print(f"{attack_name} Test Accuracy: {accuracy:.4f}%")

        for i in range(NUM_CLASS):
            if class_total[i] > 0:
                print(f"Accuracy of class {i}: {100 * class_correct[i] / class_total[i]:.4f}%")
            else:
                print(f"Accuracy of class {i}: No samples available")

if __name__ == "__main__":
    main(parse_arguments(sys.argv[1:]))
