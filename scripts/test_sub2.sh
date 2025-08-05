export CUDA_VISIBLE_DEVICES=0,1,2
export PYTHONPATH='/storage/pk_mridul/GS-LoRA-master:$PYTHONPATH'
pretrain='/storage/pk_mridul/GS-LoRA-master/scripts/results_newdataset/ViT-P8S8_talfw_softmax-50-150de-depth12new-bs480/72'

python /storage/pk_mridul/GS-LoRA-master/test/test_own.py -w 0 \
 --batch_size 2 --lora_rank 0 \
 --model ${pretrain}
