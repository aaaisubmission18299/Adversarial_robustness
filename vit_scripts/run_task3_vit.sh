#!/bin/bash
# FILE: run_task3_vit_unlearning.sh

echo "--- Starting Task 3: Selective Unlearning on ViT with TAFIM ---"

DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"
# This MUST point to the compatible model from Task 1
INPUT_MODEL_PATH="./storage/pk_mridul/GS-LoRA-master/vggvitresults/checkpoints/vggface2_finetuned_vit_100epochs.pth"
OUTPUT_DIR="./results/task3_vit_unlearned_tafim/"
DEVICE="cuda:7"

python3 ./task3_vit_fgsm_unlearning.py \
    --data_root "$DATA_ROOT" \
    --input_model_path "$INPUT_MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --workers_id "$DEVICE" \
    --forget_epochs 10 \
    --batch_size 32 \
    --use_tafim \
    --tafim_epsilon 0.03 \
    --tafim_alpha 0.007 \
    --beta 0.7 \
    --lora_rank 8