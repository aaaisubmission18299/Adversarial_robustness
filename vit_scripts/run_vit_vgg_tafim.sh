#!/bin/bash

DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"
INPUT_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/vggvitresults/checkpoints/vggface2_finetuned_vits__lora_100epochs.pth"
OUTPUT_DIR="/storage/pk_mridul/GS-LoRA-master/vit_scripts/results/unlearned_models_tafim_lora"
WORKERS_ID="5"
FORGET_EPOCHS=10
FORGET_LR=1e-3      # Learning rate for the LoRA adapters
FORGET_RATIO=0.9    # Use 10% of the data as the forget set
TAFIM_EPS=0.02    # Epsilon for the TAFIM attack (adjust as needed)
TAFIM_STEPS=1       # Number of attack steps
BETA=4.0            # Weight for your custom forget loss
BND=8.0            # Boundary for your custom forget loss
LAMBDA_TAFIM=0.01   # Mix factor for robust-vs-forget
NET_TYPE="VITs"
HEAD_TYPE="Softmax"
VIT_DEPTH=6
LORA_RANK=8

python3 vit_vgg_tafim.py \
    --data_root "$DATA_ROOT" \
    --input_model_path "$INPUT_MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --workers_id "$WORKERS_ID" \
    --batch_size 64 \
    --forget_epochs $FORGET_EPOCHS \
    --forget_lr $FORGET_LR \
    --forget_ratio $FORGET_RATIO \
    --tafim_eps $TAFIM_EPS \
    --tafim_steps $TAFIM_STEPS \
    --beta $BETA \
    --BND $BND \
    --lambda_tafim $LAMBDA_TAFIM \
    --net "$NET_TYPE" \
    --head "$HEAD_TYPE" \
    --vit_depth $VIT_DEPTH \
    --lora_rank $LORA_RANK
