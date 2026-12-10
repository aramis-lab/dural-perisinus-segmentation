source bash/export_nnunet.sh data

pixi run nnUNetv2_plan_and_preprocess -d 1 --verify_dataset_integrity -c 3d_fullres

pixi run nnUNetv2_extract_fingerprint -d 3

pixi run nnUNetv2_move_plans_between_datasets -s 1 -t 3 -sp $nnUNet_preprocessed/Dataset001_dante_yale/nnUNetPlans -tp $nnUNet_preprocessed/Dataset003_dante_icm_finetuning/nnUNetPlans

pixi run nnUNetv2_preprocess -d 3 -plans_name $nnUNet_preprocessed/Dataset003_dante_icm_finetuning/nnUNetPlans -c 3d_fullres

pixi run -e training nnUNetv2_train 3 3d_fullres FOLD --val_best -tr nnUNetTrainer_100epochs -device cuda

mkdir $nnUNet_preprocessed/Dataset004_dante_yale_finetuning && ln -s ../Dataset001_dante_yale/gt_segmentations $nnUNet_preprocessed/Dataset004_dante_yale_finetuning/gt_segmentations && ln -s ../Dataset001_dante_yale/nnUNetPlans_3d_fullres $nnUNet_preprocessed/Dataset004_dante_yale_finetuning/nnUNetPlans_3d_fullres && ln -s ../Dataset001_dante_yale/dataset_fingerprint.json $nnUNet_preprocessed/Dataset004_dante_yale_finetuning/dataset_fingerprint.json && ln -s ../Dataset001_dante_yale/dataset.json $nnUNet_preprocessed/Dataset004_dante_yale_finetuning/dataset.json && cp $nnUNet_preprocessed/Dataset001_dante_yale/nnUNetPlans.json $nnUNet_preprocessed/Dataset004_dante_yale_finetuning/nnUNetPlans.json && jq '.dataset_name = "Dataset004_dante_yale_finetuning"' data/nnUNet_preprocessed/Dataset004_dante_yale_finetuning/nnUNetPlans.json > /tmp/nnUNetPlans.json.tmp && mv /tmp/nnUNetPlans.json.tmp data/nnUNet_preprocessed/Dataset004_dante_yale_finetuning/nnUNetPlans.json

pixi run -e training nnUNetv2_train 4 3d_fullres FOLD --val_best -tr nnUNetTrainer_100epochs -device cuda -pretrained_weights $nnUNet_results/Dataset003_dante_icm_finetuning/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/fold_FOLD/checkpoint_best.pth
(or pixi run -e training nnUNetv2_train 4 3d_fullres FOLD --val_best -tr nnUNetTrainer_50epochs_Lr1e_3 -device cuda -pretrained_weights $nnUNet_results/Dataset003_dante_icm_finetuning/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/fold_FOLD/checkpoint_best.pth)

pixi run -e training nnUNetv2_predict -i $nnUNet_raw/Dataset004_dante_yale_finetuning/imagesTs -o $nnUNet_results/Dataset004_dante_yale_finetuning/TRAINER__nnUNetPlans__3d_fullres/predictionsTs/Dataset004_dante_yale_finetuning -d 4 -c 3d_fullres -chk checkpoint_best.pth -tr TRAINER -device cuda

ln -s Dataset001_dante_yale $nnUNet_raw/Dataset004_dante_yale_finetuning

pixi run dural-perisinus-seg nnunet-outputs-to-bids $nnUNet_results/Dataset004_dante_yale_finetuning/TRAINER__nnUNetPlans__3d_fullres/predictionsTs/Dataset004_dante_yale_finetuning 4