#!/bin/bash
# FILE: run_task2_fgsm.sh

# Path to the model you trained with "--head Softmax"
INPUT_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/vggvitresults/checkpoints/vggface2_finetuned_vits__lora_100epochs.pth"
DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"
WORKERS_ID="5" 

echo "Starting evaluation with FGSM..."

python3 ./task2_vit_lora.py \
    --input_model_path "$INPUT_MODEL_PATH" \
    --data_root "$DATA_ROOT" \
    --workers_id "$WORKERS_ID" \
    --batch_size 64 \
    --net "VITs" \
    --attack_fraction 1.0 \
    --head "Softmax"  
    
