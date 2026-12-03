# To reproduce the experiment

This experiment has been run with the package manager Pixi to ensure a reproducible Python environment.

To reproduce the experiment, follow these steps:

1. [Install Pixi](https://pixi.prefix.dev/latest/installation/)
2. Clone this repo:
```bash
git clone https://github.com/aramis-lab/dural-perisinus-segmentation.git && cd dural-perisinus-segmentation
git switch yale_training
```

3. Install the Python environment:
```bash
pixi install
```

4. Organise your data:

Your data should be organised following the [BIDS](https://bids.neuroimaging.io/index.html) standard.
Besides, a TSV file with the ids of the participants is required, e.g.:
```text
participant_id  session_id  age sex medical_condition
sub-XXX         ses-M000    35  F   control
sub-YYY         ses-M000    25  F   IIH
...
```
> [!IMPORTANT]
> - Even if it is useless here, the column "session_id" is **required**. You can put "ses-M000" everywhere.
> - Columns "age", "sex" and "medical_condition" may be useful to stratify your splits.

> [!WARNING]
> The original experiment was performed on images with **RAS orientation**. The chosen orientation is probably not a determining factor, but make sure it **stays consistent across images in your training and test sets, and between the two sets**.

5. Split your data into training and test sets using this TSV file and the command `dural-perisinus-seg split`. E.g.:
```bash 
pixi run dural-perisinus-seg split data/bids/metadata.tsv --seed 2 --output_dir data/split_yale
```
> [!NOTE]
Currently the split is done manually in order to have a diversified test set, with one rater out (LM) and all the images with multiple raters in order to assess inter-rater agreement.

6. Export the environment variables required by nnUNet (`nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results`):
```bash
source bash/export_nnunet.sh data
```

7. Convert the BIDS to a format accepted by nnUNet using `dural-perisinus-seg bids-to-nnunet`. E.g.:
```bash
pixi run dural-perisinus-seg bids-to-nnunet data/bids_yale 1 '{"suffix": "dante", "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "DD", "label": "lymph"}, "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "FL", "label": "lymph"}, "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "LM", "label": "lymph"}, "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "SR", "label": "lymph"}, "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "LB", "label": "lymph"}, "data_type": "anat"}' --dataset_name dante_yale --nnunet_datasets_dir $nnUNet_raw --split_dir data/split_yale
```

8. Run the nnUNet command `nnUNetv2_plan_and_preprocess` to prepare training:
```bash
pixi run nnUNetv2_plan_and_preprocess -d 1 --verify_dataset_integrity -c 3d_fullres
```

9. Train the model on the 5 folds (0 to 4) with `nnUNetv2_train` (**requires a machine with a GPU**):
```bash
pixi run -e training nnUNetv2_train 1 3d_fullres FOLD --val_best -tr nnUNetTrainer_100epochs -device cuda
```

10. Run inference on the test images with `nnUNetv2_predict`:
```bash
pixi run -e training nnUNetv2_predict -i $nnUNet_raw/Dataset001_dante_yale/imagesTs -o $nnUNet_results/Dataset001_dante_yale/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs -d 1 -c 3d_fullres -chk checkpoint_best.pth -tr nnUNetTrainer_100epochs -device cuda
```

11. Convert nnUNet's predictions to a BIDS with `dural-perisinus-seg nnunet-outputs-to-bids`:
```bash
pixi run dural-perisinus-seg nnunet-outputs-to-bids $nnUNet_results/Dataset001_dante_yale/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs 1
pixi run dural-perisinus-seg nnunet-outputs-to-bids $nnUNet_results/Dataset000_dante/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs/Dataset001_dante_yale 1 --bids_output_name bids_pred_yale
```

12. Compute the evaluation metrics with `dural-perisinus-seg evaluate`. E.g.:
```bash
pixi run dural-perisinus-seg evaluate $nnUNet_results/Dataset001_dante_yale/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/bids_pred data/bids_yale '{"suffix": "mask", "with_entities": {"desc": "DD", "label": "lymph"}, "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "FL", "label": "lymph"}, "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "LM", "label": "lymph"}, "data_type": "anat"}'
```

13. Compute the inter-rater agreement with `dural-perisinus-seg compute-inter-rater`. E.g.:
```bash
pixi run dural-perisinus-seg compute-inter-rater data/bids_yale '{"suffix": "mask", "with_entities": {"desc": "FL", "label": "lymph"}, "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "DD", "label": "lymph"}, "data_type": "anat"}' --rater1_name FL --rater2_name DD
pixi run dural-perisinus-seg compute-inter-rater data/bids_yale '{"suffix": "mask", "with_entities": {"desc": "LM", "label": "lymph"}, "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "DD", "label": "lymph"}, "data_type": "anat"}' --rater1_name LM --rater2_name DD
pixi run dural-perisinus-seg compute-inter-rater data/bids_yale '{"suffix": "mask", "with_entities": {"desc": "FL", "label": "lymph"}, "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "LM", "label": "lymph"}, "data_type": "anat"}' --rater1_name FL --rater2_name LM
```

14. Plot the results using `plot/segmentation.py` (Figure 5), `plot/volumes_scatter.py` (6a), `plot/volumes_blandaltman.py` (6b) and `plot/per_region.py` (S4).