export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH=/storage/pk_mridul/GS-LoRA-master:$PYTHONPATH
#python3 -u /storage/pk_mridul/GS-LoRA-master/train/train_own.py -b 20 -w 0 -d TALFW -n VIT -e 500\
 #   -head Softmax --outdir ./results_newdataset/ViT-P8S8_talfw_softmax-50-150de-depth12new-bs480\
   # --warmup-epochs 10 --lr 1e-4 --num_workers 8  --lora_rank 0 --decay-epochs 150 \
    #--vit_depth 12  

#python3 -u /storage/pk_mridul/GS-LoRA-master/train/train_own2.py -b 16 -w 0,1,2,3 -d TALFW -n VIT -e 200 \
  #   -head Softmax --outdir ./results_newdataset2/ViT-P8S8_talfw_softmax-50-150de-depth12new-bs480 \
   #  --warmup-epochs 10 --lr 5e-5 --num_workers 2  --lora_rank 0 --decay-epochs 150 \
    # --vit_depth 6 --min-lr 1e-6

 python3 -u /storage/pk_mridul/GS-LoRA-master/train/train_own2.py -b 10 -w 0,1,2,3 -d TALFW -n VIT -e 50\
     -head Softmax --outdir ./results_newdataset2/ViT-P8S8_talfw_softmax-50-150de-depth12new-bs480 \
     --warmup-epochs 10 --lr 0.01 --num_workers 4  --lora_rank 0 --decay-epochs 150 \
     --vit_depth 18 #--min-lr 2e-5 
