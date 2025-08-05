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

def fgsm_attack(image, epsilon, data_grad):
    """Generates an adversarial example using FGSM."""
    sign_data_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_data_grad
    perturbed_image = torch.clamp(perturbed_image, 0, 1)  # Keep pixel values valid
    return perturbed_image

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

    w = torch.load(model_root)
    for x in w.keys():
        print(x, w[x].shape)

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

    epsilon = 0.02  # Attack strength
    correct = 0
    total = 0
    class_correct = [0] * NUM_CLASS
    class_total = [0] * NUM_CLASS
    for images, labels in testloader:
        images, labels = images.to(DEVICE), labels.to(DEVICE).long()
        images.requires_grad = True  # Enable gradients for attack

        outputs, _ = model(images, labels)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        model.zero_grad()
        loss.backward()

        data_grad = images.grad.data
        perturbed_images = fgsm_attack(images, epsilon, data_grad)  # Generate adversarial examples

        adv_outputs, _ = model(perturbed_images, labels)
        _, predicted = torch.max(adv_outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        for i in range(labels.size(0)):
            label = labels[i].item()
            class_correct[label] += (predicted[i] == label).item()
            class_total[label] += 1

    accuracy = 100 * correct / total
    print("Adversarial Test Accuracy: {:.4f}%".format(accuracy))
 
    for i in range(NUM_CLASS):
        if class_total[i] > 0:
            print("Accuracy of class {}: {:.4f}%".format(i, 100 * class_correct[i] / class_total[i]))
        else:
            print("Accuracy of class {}: No samples available".format(i))

if __name__ == "__main__":
    main(parse_arguments(sys.argv[1:]))
