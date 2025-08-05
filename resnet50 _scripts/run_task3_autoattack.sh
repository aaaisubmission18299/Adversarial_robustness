#!/bin/bash
# Performs selective unlearning using AutoAttack.
#DATA_ROOT='/storage/pk_mridul/GS-LoRA-master/casia_webface/faces_webface_112x112_sub100_train_test'
DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"
#INPUT_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/resnet50 _scripts/checkpoints/task1_finetuned_resnet.pth"
INPUT_MODEL_PATH="./checkpoints/task1_finetuned_resnet_1000epochs_vggfacedata.pth"
OUTPUT_DIR="./results/task3_autoattack_unlearned_vgg/"
DEVICE="cuda:3"

python3 ./task3_aa.py \
    --data_root "$DATA_ROOT" \
    --input_model_path "$INPUT_MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --autoattack_eps 0.09 # Use the same epsilon as your evaluation