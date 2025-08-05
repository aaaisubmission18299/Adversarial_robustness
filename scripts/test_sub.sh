#export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH='/storage/pk_mridul/GS-LoRA-master:$PYTHONPATH'
#pretrain='/storage/pk_mridul/GS-LoRA-master/scripts/results_newdataset/ViT-P8S8_talfw_softmax-50-150de-depth12new-#bs480/Backbone_VIT_Epoch_1185_Batch_45020_Time_2024-09-26-03-26_checkpoint.pth'

#python /storage/pk_mridul/GS-LoRA-master/test/test_own.py -w 0 \
 #--batch_size 2 --lora_rank 0 \
 #--model ${pretrain}
 
export CUDA_VISIBLE_DEVICES=0
pretrain='results_newdataset/ViT-P8S8_talfw_softmax-50-150de-depth12new-bs480/Backbone_VIT_Epoch_1185_Batch_45020_Time_2024-09-26-03-26_checkpoint_(Copy).pth'
python /storage/pk_mridul/GS-LoRA-master/test/test2_own.py -w 0 \
 --batch_size 2 --lora_rank 1 \
 --model ${pretrain}
 
#
