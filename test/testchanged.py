import torch
import torch.nn as nn
import sys
from vit_pytorch_face import ViT_face
from vit_pytorch_face import ViTs_face
from util.utils import get_val_data, perform_val
from IPython import embed
import sklearn
import cv2
import numpy as np
from image_iter import FaceDataset
import torch.utils.data as data
import argparse
import os

import torchvision.transforms as transforms
import torchvision.datasets as datasets
import wandb


def main(args):
    print(args)
    MULTI_GPU = False
    # set device
    GPU_ID = [int(i) for i in args.workers_id.split(",")]
    DEVICE = torch.device("cuda:%d" % GPU_ID[0])
    # DATA_ROOT = '/raid/Data/ms1m-retinaface-t1/'
    # with open(os.path.join(DATA_ROOT, 'property'), 'r') as f:
    #     NUM_CLASS, h, w = [int(i) for i in f.read().split(',')]
    NUM_CLASS = 4281  # CASIA-WebFace-sub100
    if args.network == "VIT":
        model = ViT_face(
            image_size=112,
            patch_size=8,
            loss_type="Softmax",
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
            loss_type="Softmax",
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
    # find current path
    print(os.path.join(os.getcwd(), model_root))
    checkpoint = torch.load(args.model, map_location="cuda")
    checkpoint_filtered = {k: v for k, v in checkpoint.items() if "loss.weight" not in k}

    if "pos_embedding" in checkpoint and hasattr(model, "resize_pos_embedding"):
        #device = model.pos_embedding.device
        print(f"Resizing `pos_embedding` from {checkpoint['pos_embedding'].shape} to {model.pos_embedding.shape}")
        checkpoint["pos_embedding"] = model.resize_pos_embedding(checkpoint["pos_embedding"])
    if "pos_embedding" in checkpoint_filtered:
        print(" Removing `pos_embedding` from checkpoint to avoid size mismatch.")
        del checkpoint_filtered["pos_embedding"]
    model.load_state_dict(checkpoint_filtered, strict=False)
    print(" Model loaded successfully with resized `pos_embedding`.")


    w = torch.load(model_root)
    for x in w.keys():
        print(x, w[x].shape)

    data_transform = transforms.Compose(
        [
            transforms.ToTensor(),
        ]
    )

    test_dataset = datasets.ImageFolder(
        root="/storage/pk_mridul/casia_webface/faces_webface_112x112_sub100_train_test/test",
        transform=data_transform,
    )
    testloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    print(f"Test dataset size: {len(testloader.dataset)} samples")
    model.to(DEVICE)
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE).long()

            outputs, _ = model(images, labels)
            _, predicted = torch.max(outputs.data, 1)
            #print(f"Predicted: {predicted.tolist()}, Actual: {labels.tolist()}")  # Print predictions
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print("\n")
    print("{:.4f}%".format(accuracy))
    print("\n")
    # wandb.log({"Test Accuracy": accuracy})

    # each class accuracy
    class_correct = list(0.0 for i in range(NUM_CLASS))
    class_total = list(0.0 for i in range(NUM_CLASS))
    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE).long()
            outputs, _ = model(images, labels)
            _, predicted = torch.max(outputs, 1)
            c = (predicted == labels).squeeze()
            labels = labels.view(-1)  # Ensure labels is always a 1D tensor
            for i in range(labels.shape[0]):  #  Loop over correct number of labels
                label = labels[i].item()  # Extract the label safely
                #print(f"Processing label: {label}, Total classes: {len(class_total)}")
                
            #for i in range(args.batch_size):
                #label = labels[i]
                #if c.dim() == 0:  #  If `c` is a single scalar (0-dim), just add it directly
                    #class_correct[label] += c.item()
                #else:  #  If `c` has dimensions, index normally
                    #class_correct[label] += c[i].item()

                #class_correct[label] += c[i].item()
                #class_total[label] += 1
    # print each class accuracy
    for i in range(NUM_CLASS):
        if class_total[i] == 0:  # Prevent division by zero
            print(f" Accuracy of {i} : No samples available")
        else:
            print("Accuracy of %5s : %4.4f %%" % (i, 100 * class_correct[i] / class_total[i]))
    print("\n")

    # save each class accuracy
    with open("class_accuracy40.txt", "w") as f:
        for i in range(NUM_CLASS):
            #f.write("%4.4f %%" % (100 * class_correct[i] / class_total[i]))
            if class_total[i] == 0:  # ✅ Prevent division by zero
                f.write("No samples available for class %d\n" % i)
            else:
                f.write("%4.4f %%\n" % (100 * class_correct[i] / class_total[i]))

            f.write("\n")
    # wandb.save('class_accuracy.txt')


def parse_arguments(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="/results_newdataset/ViT-P8S8_talfw_softmax-50-150de-depth12new-bs480/",
        help="pretrained model",
    )
    parser.add_argument("--network", default="VIT", help="training set directory")
    parser.add_argument("--batch_size", type=int, help="", default=20)
    parser.add_argument("--lora_rank", type=int, help="", default=0)
    # lora pos (FFN and attention) on Transformer blocks
    parser.add_argument(
        "--lora_pos",
        type=str,
        default="FFN",
        help="lora pos (FFN and attention) on Transformer blocks (default: FFN)",
    )
    parser.add_argument("--depth", type=int, help="", default=6)
    parser.add_argument("--num_workers", type=int, help="", default=4)
    parser.add_argument(
        "-w", "--workers_id", help="gpu ids or cpu", default="cpu", type=str
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_arguments(sys.argv[1:]))
