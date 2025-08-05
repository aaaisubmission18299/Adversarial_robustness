#!/bin/bash
# FILE: run_task3_unlearn_tafim.sh
# PURPOSE: Performs the main unlearning experiment using LoRA and the TAFIM attack.

echo "--- Starting Task 3: Selective Unlearning using TAFIM ---"

# --- Configuration ---
#DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"
DATA_ROOT='/storage/pk_mridul/GS-LoRA-master/casia_webface/faces_webface_112x112_sub100_train_test'
# This also MUST point to the model created in Task 1
#INPUT_MODEL_PATH="./checkpoints/task1_finetuned_resnet_1000epochs_vggfacedata.pth"
INPUT_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/resnet50 _scripts/checkpoints/task1_finetuned_resnet.pth"
# Where to save the final unlearned model and any reports
OUTPUT_DIR="./checkpoints/task3_tafim_unlearned_vggface2/"
DEVICE="cuda:7"
USE_TAFIM_FLAG="--use_tafim" # Add this flag to enable the attack
TAFIM_EPS=0.04
TAFIM_STEPS=3
# --- Execute ---
python ./task3_tafim_unlearning.py \
    --data_root "$DATA_ROOT" \
    --input_model_path "$INPUT_MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --forget_epochs 5 \
    --forget_lr 1e-5 \
    --forget_ratio 0.1 \
    --beta 3.0 \
    --BND 5.0 \
    --lora_rank 8 \
    "$USE_TAFIM_FLAG" \
    --tafim_eps "$TAFIM_EPS" \
    --tafim_steps "$TAFIM_STEPS"

