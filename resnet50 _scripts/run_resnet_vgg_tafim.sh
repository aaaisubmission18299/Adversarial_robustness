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
USE_TAFIM_FLAG="--use_tafim" # Add this flag to enable the attack
TAFIM_EPS=0.02
TAFIM_STEPS=1
# --- Execute ---
python ./resnet_vgg_tafim.py \
    --data_root "$DATA_ROOT" \
    --input_model_path "$INPUT_MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --forget_epochs 10 \
    --forget_lr 1e-5 \
    --forget_ratio 0.1 \
    --beta 18.0 \
    --BND 12.0 \
    --tafim_eps "$TAFIM_EPS" \
    --tafim_steps "$TAFIM_STEPS"\
    


