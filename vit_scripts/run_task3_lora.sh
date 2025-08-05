DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"
INPUT_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/vggvitresults/checkpoints/vggface2_finetuned_vits__lora_100epochs.pth"
OUTPUT_DIR="/storage/pk_mridul/GS-LoRA-master/vit_scripts/results/unlearned_models_fgsm_lora"
WORKERS_ID="7"
FORGET_EPOCHS=5
FORGET_LR=1e-3      # Learning rate for the LoRA adapters
FORGET_RATIO=0.1    # Use 10% of the data as the forget set
USE_FGSM="--use_fgsm" # Add this flag to enable the attack, remove it to disable
FGSM_EPS=0.9       # Epsilon for the FGSM attack
BETA=6.0           # Weight for your custom forget loss
BND=11.0            # Boundary for your custom forget loss
NET_TYPE="VITs"
HEAD_TYPE="Softmax"
VIT_DEPTH=6
LORA_RANK=8
python3 task3_vit_fgsm_unlearning_lora.py \
    --data_root "$DATA_ROOT" \
    --input_model_path "$INPUT_MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --workers_id "$WORKERS_ID" \
    --batch_size 64 \
    --forget_epochs $FORGET_EPOCHS \
    --forget_lr $FORGET_LR \
    --forget_ratio $FORGET_RATIO \
    $USE_FGSM \
    --fgsm_eps $FGSM_EPS \
    --beta $BETA \
    --BND $BND \
    --net "$NET_TYPE" \
    --head "$HEAD_TYPE" \
    --vit_depth $VIT_DEPTH \
    --lora_rank $LORA_RANK
