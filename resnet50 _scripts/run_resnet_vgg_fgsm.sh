
python ./resnet_vgg_fgsm.py \
    --data_root "/storage/pk_mridul/GS-LoRA-master/casia_webface/faces_webface_112x112_sub100_train_test"\
    --input_model_path "/storage/pk_mridul/GS-LoRA-master/resnet50 _scripts/checkpoints/task1_finetuned_resnet.pth" \
    --output_dir "/storage/pk_mridul/GS-LoRA-master/vit_scripts/results/task3_resnet50_unlearned_fgsm\20forget.pth" \
    --device "cuda:7" \
    --beta 2 \
    --forget_lr 1e-3 \
    --BND 3 \
    --forget_epochs 10 \
    --fgsm_eps 0.02 \

# #FOR VGGFACE DATASET---RESNET50---CHECKPOINT
# python ./resnet_vgg_fgsm.py \
#     --data_root "/storage/pk_mridul/GS-LoRA-master/Face_forget_vggfacedata/VGGFace2" \
#     --input_model_path "./checkpoints/task1_finetuned_resnet_1000epochs_vggfacedata.pth" \
#     --output_dir "/storage/pk_mridul/GS-LoRA-master/vit_scripts/results/task3_resnet50_unlearned_fgsm20forget.pth" \
#     --device "cuda:5" \
#     --beta 2 \
#     --forget_lr 1e-3 \
#     --BND 3 \
#     --forget_epochs 10 \
#     --fgsm_eps 0.02 \