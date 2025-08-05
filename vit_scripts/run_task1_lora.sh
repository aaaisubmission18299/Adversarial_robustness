# #!/bin/bash
# # FILE: run_task1_lora.sh (Corrected)

# DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"
# OUTPUT_MODEL_PATH="./checkpoints/vggface2_finetuned_vits__lora_100epochs.pth"
# # Use the -w flag for workers_id, as defined in the Python script
# WORKERS_ID="2" 

# python3 ./task1_finetune_lora.py \
#     --data_root "$DATA_ROOT" \
#     --output_model_path "$OUTPUT_MODEL_PATH" \
#     --workers_id "$WORKERS_ID" \
#     --epochs 500 \
#     --batch_size 128 \
#     --data_mode "vggface2" \
#     --net "VITs" \
#     --head "Softmax"

# #!/bin/bash
# # FILE: run_task1.sh

# --- IMPORTANT: EDIT THESE PATHS ---
DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2" 
# --- Save the NEW model to a NEW path to avoid confusion ---
OUTPUT_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/vit_scripts/checkpoints/500epochskeliye.pth"
# -----------------------------------

# --- These parameters MUST match what you use in the evaluation script ---
NET_TYPE="VITs"
VIT_DEPTH=6
LORA_RANK=8
EPOCHS=10 # Or however many you want
# -------------------------------------------------------------------------

echo "Starting fine-tuning for a LoRA-compatible model..."

python task1_finetune_lora.py \
    --data_root "$DATA_ROOT" \
    --output_model_path "$OUTPUT_MODEL_PATH" \
    --workers_id "0" \
    --batch_size 128 \
    --epochs $EPOCHS \
    --net "$NET_TYPE" \
    --vit_depth $VIT_DEPTH \
    --lora_rank $LORA_RANK

echo "Training complete. New model saved to $OUTPUT_MODEL_PATH"