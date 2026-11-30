from __future__ import annotations

import json
import random
from collections import ChainMap, defaultdict
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import click
import numpy as np
import torchio as tio
from clinicadl.data.datasets import BidsDataset, PairedDataset
from clinicadl.io.bids import Bids, BidsFileType
from clinicadl.split import SingleSplit
from clinicadl.transforms import TransformsHandler
from clinicadl.transforms.config import ToCanonicalConfig
from joblib import Parallel, delayed
from tqdm import tqdm

from ..utils import SequenceBidsFileTypesParam

if TYPE_CHECKING:
    from clinicadl.data.structures import DataPoint

NNUNET_RAW = "nnUNet_raw"
NNUNET_RESULTS = "nnUNet_results"


@click.command(no_args_is_help=True)
@click.argument(
    "bids_path",
    type=Path,
)
@click.argument(
    "dataset_id",
    type=click.IntRange(min=0),
)
@click.argument(
    "img_file_type",
    type=SequenceBidsFileTypesParam(),
)
@click.argument(
    "mask_file_type",
    type=SequenceBidsFileTypesParam(),
    nargs=-1,
)
@click.option(
    "--dataset_name",
    type=str,
    default="noname",
    show_default=True,
    help="Name to give to the dataset.",
)
@click.option(
    "--channel_name",
    type=str,
    default=None,
    show_default=True,
    multiple=True,
    help="The name of the channel(s) in the image. Pass multiple arguments if multiple channels.",
)
@click.option(
    "--mask_name",
    type=str,
    default=None,
    show_default=True,
    multiple=True,
    help="The name of the channel(s) in the mask. Pass multiple arguments if multiple masks.",
)
@click.option(
    "--split_dir",
    type=Path,
    default=Path("data") / "split",
    show_default=True,
    help="The directory where to find the training/test split (produced with the 'split' command).",
)
@click.option(
    "--nnunet_datasets_dir",
    type=Path,
    default=Path("data") / NNUNET_RAW,
    show_default=True,
    help="The directory where to save the dataset in the nnUNet format.",
)
def bids_to_nnunet(
    bids_path: Path,
    dataset_id: int,
    img_file_type: Sequence[BidsFileType],
    mask_file_type: Sequence[Sequence[BidsFileType]],
    dataset_name: str,
    channel_name: Sequence[str] | None,
    mask_name: Sequence[str] | None,
    split_dir: Path,
    nnunet_datasets_dir: Path,
) -> None:
    """
    Convert a BIDS to the dataset format accepted by nnUNet.

    The dataset will be saved in <nnunet_datasets_dir>/Dataset<dataset_id>_<dataset_name>.

    If a mask channel is missing for one rater, the channel from another rater will be randomly chosen as a substitution.

    Args:\n
        bids_path (Path) : Path to the BIDS directory.\n
        dataset_id (int) : The id to give to the dataset.\n
        img_file_type (str) : A dictionary describing the images to get in the BIDS directory. It must be parameters accepted by clinicadl.io.BidsFileType. If multiple input channels, separate the dictionaries with a semicolon.\n
        mask_file_type (str) : Dictionaries describing the segmentation masks to get in the BIDS directory. It must be parameters accepted by clinicadl.io.BidsFileType. If multiple mask channels, separate the dictionaries with a semicolon. If multiple raters, pass multiple arguments (keep the same channel order).

    Example:\n
        dural-perisinus-seg bids-to-nnunet data/my_bids 2 '{"suffix": "dante", "data_type": "anat"};{"suffix": "angio", "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "rater_1", "label": "lymph"}, "data_type": "anat"};{"suffix": "mask", "with_entities": {"desc": "rater_1", "label": "vein"}, "data_type": "anat"}' '{"suffix": "mask", "with_entities": {"desc": "rater_2", "label": "lymph"}, "data_type": "anat"};{"suffix": "mask", "with_entities": {"desc": "rater_2", "label": "vein"}, "data_type": "anat"}'
    """
    assert all(
        len(fts_rater) == len(mask_file_type[0]) for fts_rater in mask_file_type
    ), "You must pass the same number of mask channels for each rater."

    n_images_channels = len(img_file_type)
    n_mask_channels = len(mask_file_type[0])

    if not channel_name:
        channel_name= [f"channel_{idx}" for idx in range(n_images_channels)]
    if not mask_name:
        mask_name= [f"mask_{idx}" for idx in range(n_mask_channels)]

    assert n_images_channels == len(channel_name), f"You passed {n_images_channels} image channels but only {len(channel_name)} image channel names."
    assert n_mask_channels == len(mask_name), f"You passed {n_mask_channels} mask channels but only {len(mask_name)} mask channel names."

    subjects_ids = {}
    n_raters = len(mask_file_type)

    dataset_path = Path(nnunet_datasets_dir) / f"Dataset{dataset_id:03}_{dataset_name}"
    (dataset_path / "imagesTr").mkdir(exist_ok=True, parents=True)
    (dataset_path / "imagesTs").mkdir(exist_ok=True, parents=True)
    (dataset_path / "labelsTr").mkdir(exist_ok=True, parents=True)

    images_data = PairedDataset(
        [
            BidsDataset(
                bids_path,
                file_type=file_type,
                transforms=TransformsHandler(
                    image_transforms=[
                        ToCanonicalConfig(),
                        ID(key="input_channel_idx", value=i),
                    ]
                ),
            )
            for i, file_type in enumerate(img_file_type)
        ]
    )
    participants = images_data.get_participant_session_couples()

    with TemporaryDirectory() as tmp_dir:
        masks_data = _get_data_for_each_rater(
            bids_path,
            file_types=mask_file_type,
            expected_participants=participants,
            tmp_dir=Path(tmp_dir),
        )

        full_dataset = PairedDataset([images_data, masks_data])

        split = SingleSplit(split_dir).get_split(full_dataset)

        n_training_images = len(split.train_dataset)
        train_image_indices = Parallel(n_jobs=-1, prefer="threads")(
            delayed(_save_train_data)(
                k,
                images,
                masks,
                dataset_path,
                n_training_images,
            )
            for k, (images, masks) in tqdm(
                enumerate(split.train_dataset),
                total=n_training_images,
                desc="Exporting training images",
            )
        )

        subjects_ids.update(dict(ChainMap(*train_image_indices)))

    # test data
    split = SingleSplit(split_dir).get_split(images_data)

    test_image_indices = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_save_test_sample)(
            n_training_images * n_raters + k,
            images,
            dataset_path,
        )
        for k, images in tqdm(
            enumerate(split.val_dataset),
            total=len(split.val_dataset),
            desc="Exporting test images",
        )
    )
    subjects_ids.update(dict(test_image_indices))

    dataset_description = {
        "channel_names": {str(idx): name for idx, name in enumerate(channel_name)},
        "labels": {"background": 0, 
            **{str(idx): name for idx, name in enumerate(mask_name)}
        },
        "numTraining": n_training_images * n_raters,
        "file_ending": ".nii.gz",
    }

    (dataset_path / "dataset.json").write_text(
        json.dumps(dataset_description, indent=4), encoding="utf-8"
    )
    (dataset_path / "subject_ids.json").write_text(
        json.dumps(dict(sorted(subjects_ids.items())), indent=4), encoding="utf-8"
    )


def _get_data_for_each_rater(
    bids_path: Path,
    file_types: Sequence[Sequence[BidsFileType]],
    expected_participants: set[tuple[str, str]],
    tmp_dir: Path,
    seed: int = 0,
) -> PairedDataset[PairedDataset[BidsDataset]]:
    """
    Get the masks in BidsDataset and fills the missing ones with the other raters.
    """
    bids = Bids(bids_path)
    (tmp_dir / "bids").symlink_to(bids_path.resolve(), target_is_directory=True)
    tmp_bids = Bids(tmp_dir / "bids")
    random.seed(seed)

    missing_participants = np.array(
        [
            [
                expected_participants.difference(
                    bids.get_participants_sessions_with(file_type)
                )
                for file_type in rater_file_types
            ]
            for rater_file_types in file_types
        ]
    )
    file_types_array = np.array(file_types)
    raters_with_participant = {
        participant: defaultdict(list) for participant in expected_participants
    }

    for i in range(missing_participants.shape[0]):
        for j in range(missing_participants.shape[1]):
            missing = missing_participants[i, j]
            for participant in expected_participants.difference(missing):
                raters_with_participant[participant][j].append(i)

    for i in range(missing_participants.shape[0]):
        for j in range(missing_participants.shape[1]):
            missing = missing_participants[i, j]
            for participant, session in missing:
                candidates = raters_with_participant[(participant, session)][j]
                random.shuffle(candidates)
                substitute = candidates[0]

                file_path = tmp_bids.build_path(
                    file_type=file_types_array[i, j],
                    participant_id=participant,
                    session_id=session,
                )
                symlink = bids.get_path(
                    file_type=file_types_array[substitute, j],
                    participant_id=participant,
                    session_id=session,
                )

                file_path.symlink_to(symlink)

    return PairedDataset(
        [
            PairedDataset(
                [
                    BidsDataset(
                        bids=tmp_bids.path,
                        file_type=file_type,
                        transforms=TransformsHandler(
                            image_transforms=[
                                ToCanonicalConfig(),
                                ID(key="rater", value=i),
                                ID(key="output_channel_idx", value=j + 1),
                            ]
                        ),
                    )
                    for j, file_type in enumerate(rater_filetypes)
                ]
            )
            for i, rater_filetypes in enumerate(file_types)
        ]
    )


class ID:
    def __init__(self, key: str, value: int):
        self.value = value
        self.key = key

    def __call__(self, datapoint: DataPoint) -> DataPoint:
        datapoint[self.key] = self.value
        return datapoint


def _save_train_data(
    i: int,
    images: Sequence[DataPoint],
    masks: Sequence[Sequence[DataPoint]],
    dataset_path: Path,
    n_training_images: int,
) -> dict[str, str]:
    indices = {}
    for rater_idx, rater_data in enumerate(masks):
        idx = i + rater_idx * n_training_images
        _save_train_images(idx, images, dataset_path)
        _save_train_masks(idx, rater_data, dataset_path)
        indices[f"{idx:03}"] = {"participant_id": images[0].participant_id, "rater": rater_data[0]["rater"]}

    return indices


def _save_train_images(i: int, data: Sequence[DataPoint], dataset_path: Path) -> None:
    for datapoint in data:
        img_dest_path = (
            dataset_path
            / "imagesTr"
            / f"sub_{i:03}_{datapoint['input_channel_idx']:03}.nii.gz"
        )
        datapoint.image.save(img_dest_path)


def _save_train_masks(i: int, data: Sequence[DataPoint], dataset_path: Path) -> None:
    try:
        _check_affine([datapoint.image for datapoint in data])
    except RuntimeError as e:
        e.add_note(f"Error for: {data[0].participant_id}")
        raise
            
    mask = np.zeros_like(data[0].image.data)
    for datapoint in data[::-1]:
        mask[datapoint.image.data.bool()] = int(datapoint["output_channel_idx"])

    img_dest_path = dataset_path / "labelsTr" / f"sub_{i:03}.nii.gz"

    tio.LabelMap(tensor=mask, affine=data[0].affine).save(img_dest_path)


def _check_affine(images: Sequence[tio.Image]) -> None:
    """
    Check if affine matrix is consistent before concatenating.
    """
    ref_affine = images[0].affine
    for image in images[1:]:
        if not np.isclose(ref_affine, image.affine, rtol=1e-3).all():
            raise RuntimeError(
                "Trying to concatenate images with different affine matrices!"
            )


def _save_test_sample(
    j: int, data: Sequence[DataPoint], dataset_path: Path
) -> tuple[str, str]:
    for datapoint in data:
        img_dest_path = (
            dataset_path
            / "imagesTs"
            / f"sub_{j:03}_{datapoint['input_channel_idx']:03}.nii.gz"
        )
        datapoint.image.save(img_dest_path)

    return f"{j:03}", datapoint.participant_id


def _handle_empty_split(splitter: SingleSplit, dataset: BidsDataset) -> Split:
    """
    Get the split and handle the exception if the training or test set is empty.
    """
    try:
        return splitter.get_split(dataset)
    except RuntimeError:
        empty_dataset = MagicMock(spec=BidsDataset)
        empty_dataset.__len__.return_value = 0
        empty_dataset.__getitem__.side_effect = IndexError
        if (
            len(
                splitter.subjects_sessions_split[0].training.merge(
                    dataset.df, on="participant_id"
                )
            )
            == 0
        ):
            return Split(
                index=0,
                train_dataset=empty_dataset,
                val_dataset=dataset.subset(
                    splitter.subjects_sessions_split[0].validation
                ),
            )
        else:
            return Split(
                index=0,
                train_dataset=dataset.subset(
                    splitter.subjects_sessions_split[0].training
                ),
                val_dataset=empty_dataset,
            )


@click.command(no_args_is_help=True)
@click.argument(
    "output_dir",
    type=Path,
)
@click.argument(
    "dataset_id",
    type=int,
)
@click.option(
    "--bids_output_name",
    type=str,
    default="bids_pred",
    show_default=True,
    help="The name to give to the output BIDS.",
)
@click.option(
    "--nnunet_raw_data_dir",
    type=Path,
    default=Path("data") / NNUNET_RAW,
    show_default=True,
    help="The nnUNet_raw directory.",
)
def nnunet_outputs_to_bids(
    output_dir: Path,
    dataset_id: int,
    bids_output_name: str,
    nnunet_raw_data_dir: Path,
) -> None:
    """
    Convert the outputs of 'nnUNetv2_predict' to a BIDS directory.

    Args:\n
        output_dir (Path) : The path to the predictions of nnUNet.
        dataset_id (int) : The id given to the dataset (in nnUNet_raw).

    Example:\n
        dural-perisinus-seg nnunet-outputs-to-bids data/nnUNet_results/Dataset000_dante/nnUNetTrainer_1epoch__nnUNetPlans__3d_fullres/predictionsTs 0
    """
    bids_output = output_dir / bids_output_name

    for dataset in nnunet_raw_data_dir.glob("Dataset*"):
        id_ = int(dataset.name.split("_")[0].replace("Dataset", ""))
        if id_ == dataset_id:
            break

    with open(dataset / "subject_ids.json", "r") as f:
        ids = json.load(f)

    for pred in output_dir.glob("*.nii.gz"):
        id_ = pred.stem.replace("sub_", "").split(".")[0]
        participant = ids[id_]
        dest_dir = bids_output / f"{participant}" / "ses-M000" / "anat"
        dest_dir.mkdir(exist_ok=True, parents=True)
        (dest_dir / f"{participant}_ses-M000_dseg.nii.gz").symlink_to(pred)

    with open(bids_output / "dataset_description.json", "w") as f:
        json.dump(
            {
                "Name": "Predictions from nnUNet",
                "BIDSVersion": "1.11.0",
                "DatasetType": "derivative",
            },
            f,
        )
