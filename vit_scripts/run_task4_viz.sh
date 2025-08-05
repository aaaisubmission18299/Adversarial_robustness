

DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"

# Path to the model from Task 1
EXPERT_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/vggvitresults/checkpoints/vggface2_finetuned_vits__lora_100epochs.pth"

# Path to the model from Task 3
UNLEARNED_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/vit_scripts/unlearned_models/unlearned_vit_lora.pth"
OUTPUT_DIR="/storage/pk_mridul/GS-LoRA-master/output_images/cka_analysis"
DEVICE="cuda:0"
HEAD_TYPE="Softmax"
VIT_DEPTH=6
LORA_RANK=8
# --- Execute ---
python3 ./task4_visualize_tsne.py \
    --data_root "$DATA_ROOT" \
    --expert_model_path "$EXPERT_MODEL_PATH" \
    --unlearned_model_path "$UNLEARNED_MODEL_PATH"\
    --output_dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --head "$HEAD_TYPE" \
    --depth $VIT_DEPTH \
    --lora_rank $LORA_RANK
   
