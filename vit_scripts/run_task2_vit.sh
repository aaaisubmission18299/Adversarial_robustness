#!/bin/bash
# FILE: run_task2_vit.sh
# PURPOSE: Loads the fine-tuned ViT from Task 1 and evaluates its


# --- Configuration ---
# Path to your VGGFace2 dataset
DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"

# This MUST point to the model created by your task1_finetune_vit.py script
INPUT_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/vggvitresults/checkpoints/vggface2_finetuned_vit_100epochs.pth"

# Which GPU to use
DEVICE="cuda:2"

# --- Execute the Python Script ---
python3 task2_vit_attackfgsm_evaluation.py \
    --data_root "$DATA_ROOT" \
    --input_model_path "$INPUT_MODEL_PATH" \
    --device "$DEVICE" \
    --attack_eps 0.002 \
    --attack_alpha 0.001 \
    --attack_steps 5

