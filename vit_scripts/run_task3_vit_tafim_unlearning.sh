
DATA_ROOT="/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2"
INPUT_MODEL_PATH="/storage/pk_mridul/GS-LoRA-master/vggvitresults/checkpoints/vggface2_finetuned_vits__lora_100epochs.pth"
WORKERS_ID="5"
FORGET_EPOCHS=5
FORGET_LR=1e-4
FORGET_RATIO=0.1
USE_TAFIM="--use_tafim" # Enable the TAFIM attack
TAFIM_EPSILON=0.05      # Max perturbation
TAFIM_ALPHA=0.7       # Step size per iteration
TAFIM_STEPS=10          # Number of iterations
BETA=10.0
BND=8.0
NET_TYPE="VITs"
HEAD_TYPE="Softmax"
VIT_DEPTH=6
LORA_RANK=8
python3 task3_vit_tafim_unlearning.py \
    --data_root "$DATA_ROOT" \
    --input_model_path "$INPUT_MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --workers_id "$WORKERS_ID" \
    --batch_size 32 \
    --forget_epochs $FORGET_EPOCHS \
    --forget_lr $FORGET_LR \
    --forget_ratio $FORGET_RATIO \
    $USE_TAFIM \
    --tafim_epsilon $TAFIM_EPSILON \
    --tafim_alpha $TAFIM_ALPHA \
    --tafim_steps $TAFIM_STEPS \
    --beta $BETA \
    --BND $BND \
    --net "$NET_TYPE" \
    --head "$HEAD_TYPE" \
    --vit_depth $VIT_DEPTH \
    --lora_rank $LORA_RANK
