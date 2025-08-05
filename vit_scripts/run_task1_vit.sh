#!/bin/bash
# FILE: run_task1_vit.sh
# PURPOSE: Runs the fine-tuning process for the ViT model on VGGFace2.

echo "--- Starting Task 1: Fine-Tuning ViT Expert Model ---"

# --- Configuration ---
# !! IMPORTANT !!
# Set this path to the root of your VGGFace2 dataset.
# This directory should contain the `train` and `test` subfolders.
DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"

# Set the desired output path for the final trained model.
OUTPUT_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/vggvitresults/checkpoints/vggface2_finetuned_vit_1000epochs.pth"

# Set which GPU to use.
DEVICE="cuda:3"
NETWORK_TYPE="ViT"
# --- Execute the Python Script ---
# This command passes all the required arguments to your python file.
python3 task1_finetune_vit.py \
    --data_root "$DATA_ROOT" \
    --output_model_path "$OUTPUT_MODEL_PATH" \
    --device "$DEVICE" \
    --epochs 2 \
    --lr 5e-4 \
    --batch_size 128 \
    --net "$NETWORK_TYPE" \
    --head "Softmax" \
    --lora_rank 0
