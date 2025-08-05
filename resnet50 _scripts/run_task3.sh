
# python ./task3_speed_newversion.py \
#     --data_root "/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2" \
#     --input_model_path "./checkpoints/task1_finetuned_resnet_1000epochs_vggfacedata.pth" \
#     --output_dir "/storage/pk_mridul/GS-LoRA-master/vit_scripts/results/task3_resnet50_unlearned_fgsm\20forget.pth" \
#     --device "cuda:3" \
#     --beta 2 \
#     --forget_lr 1e-3 \
#     --BND 3 \
#     --use_fgsm


python ./task3_speed_newversion.py \
    --data_root "/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2" \
    --input_model_path "./checkpoints/task1_finetuned_resnet_1000epochs_vggfacedata.pth" \
    --output_dir "/storage/pk_mridul/GS-LoRA-master/vit_scripts/results/task3_resnet50_unlearned_fgsm20forget.pth" \
    --device "cuda:3" \
    --beta 2 \
    --forget_lr 1e-3 \
    --BND 3 \
    --forget_epochs 10 \
    --fgsm_eps 0.09 \