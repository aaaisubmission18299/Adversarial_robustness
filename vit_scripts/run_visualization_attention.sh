#!/bin/bash

# Path to a single test image
IMAGE_TO_TEST="/storage/pk_mridul/GS-LoRA-master/casia_webface/faces_webface_112x112_sub100_train_test/test/3/346.jpg"
# The integer label for the class 'n000123'
IMAGE_LABEL=49 

# Path to the model from Task 1
EXPERT_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/vggvitresults/checkpoints/vggface2_finetuned_vits__lora_100epochs.pth"
# Path to the final model from Task 3
UNLEARNED_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/vit_scripts/results/unlearned_models_fgsm_lora/unlearned_vit_lora.pth" # Make sure this path is correct

# Where to save the output visualization
OUTPUT_IMAGE="/storage/pk_mridul/GS-LoRA-master/output_images/attention_comparison.png"
DEVICE="cuda:7"
NUM_CLASSES=540 # Make sure this matches your dataset

python3 ./visualize_attention.py \
    --image_path "$IMAGE_TO_TEST" \
    --true_label "$IMAGE_LABEL" \
    --expert_model_path "$EXPERT_MODEL_PATH" \
    --unlearned_model_path "$UNLEARNED_MODEL_PATH" \
    --output_path "$OUTPUT_IMAGE" \
    --device "$DEVICE" \
    --num_classes "$NUM_CLASSES" \
    --fgsm_eps 0.002