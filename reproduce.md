pixi run nnUNetv2_plan_and_preprocess -d 1 --verify_dataset_integrity -c 3d_fullres

pixi run nnUNetv2_extract_fingerprint -d 3

pixi run nnUNetv2_move_plans_between_datasets -s 1 -t 3 -sp /Users/thibault.devarax/Desktop/code/dural-perisinus-segmentation/data/nnUNet_preprocessed/Dataset001_dante_yale/nnUNetPlans -tp /Users/thibault.devarax/Desktop/code/dural-perisinus-segmentation/data/nnUNet_preprocessed/Dataset003_dante_icm_finetuning/nnUNetPlans

pixi run nnUNetv2_preprocess -d 3 -plans_name /Users/thibault.devarax/Desktop/code/dural-perisinus-segmentation/data/nnUNet_preprocessed/Dataset003_dante_icm_finetuning/nnUNetPlans -c 3d_fullres

pixi run -e training nnUNetv2_train 3 3d_fullres FOLD --val_best -tr nnUNetTrainer_100epochs -device cuda
