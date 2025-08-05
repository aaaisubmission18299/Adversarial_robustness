#!/bin/bash
# FILE: run_visualization.sh

DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"

# Path to the model from Task 1
EXPERT_MODEL="/storage/pk_mridul/GS-LoRA-master/vggvitresults/checkpoints/vggface2_finetuned_vits__lora_100epochs.pth"

# Path to the model from Task 3
UNLEARNED_MODEL="/storage/pk_mridul/GS-LoRA-master/vit_scripts/unlearned_models/unlearned_vit_lora.pth"

OUTPUT_IMAGE="/storage/pk_mridul/GS-LoRA-master/output_images/robustness_visualization.png"
DEVICE="cuda:0"

python ./visualize_robustness.py \
    --data_root "$DATA_ROOT" \
    --expert_model_path "$EXPERT_MODEL" \
    --unlearned_model_path "$UNLEARNED_MODEL" \
    --output_image_path "$OUTPUT_IMAGE" \
    --device "$DEVICE" \
    --tafim_eps 0.9 