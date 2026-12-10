# To plot the segmentation metrics (DSC and clDice). Figure 5.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from dural_perisinus_segmentation.plot.utils import _boxplot

EVALUATIONS = [
    [
        "../../../data/nnUNet_results/Dataset001_dante_yale/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs/Dataset001_dante_yale/bids_pred/desc-FL_label-lymph_evaluationDetails.tsv",
        "../../../data/nnUNet_results/Dataset001_dante_yale/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs/Dataset001_dante_yale/bids_pred/desc-DD_label-lymph_evaluationDetails.tsv",
        "../../../data/nnUNet_results/Dataset001_dante_yale/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs/Dataset001_dante_yale/bids_pred/desc-LM_label-lymph_evaluationDetails.tsv",
    ],
    [
        "../../../data/nnUNet_results/Dataset004_dante_yale_finetuning/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs/Dataset001_dante_yale/bids_pred/desc-FL_label-lymph_evaluationDetails.tsv",
        "../../../data/nnUNet_results/Dataset004_dante_yale_finetuning/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs/Dataset001_dante_yale/bids_pred/desc-DD_label-lymph_evaluationDetails.tsv",
        "../../../data/nnUNet_results/Dataset004_dante_yale_finetuning/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs/Dataset001_dante_yale/bids_pred/desc-LM_label-lymph_evaluationDetails.tsv",
    ],
]
INTER_RATER_COMPARISON = [
    "../../../data/bids_yale/rater1-FL_rater2-DD_interraterDetails.tsv",
    "../../../data/bids_yale/rater1-LM_rater2-DD_interraterDetails.tsv",
    "../../../data/bids_yale/rater1-FL_rater2-LM_interraterDetails.tsv",
]
METADATA = "../../../data/bids_yale/metadata.tsv"

rater_keys = [
    "test on FL",
    "test on DD",
    "test on LM",
]
center_keys = ["Yale model", "Yale finetuned model"]


def read_tsv(path: Path) -> pd.DataFrame:
    return (
        pd.read_csv(
            path,
            sep="\t",
        )
        .drop(columns=["session_id"])
        .set_index("participant_id")
    )


# %%
if "inter-rater" not in center_keys:
    center_keys.append("inter-rater")

evaluations = [
    pd.concat(
        [
            read_tsv(rater_eval).rename_axis("metric", axis=1)
            for rater_eval in center_eval
        ],
        keys=rater_keys,
        names=["rater"],
        axis=1,
    )
    for center_eval in EVALUATIONS
]

inter_raters = [read_tsv(interater_path) for interater_path in INTER_RATER_COMPARISON]
inter_rater = pd.concat(inter_raters)
inter_rater.columns = pd.MultiIndex.from_product(
    [["inter-rater"], inter_rater.columns.to_list()], names=["rater", "metric"]
)
print("Duplicated inter-rater participants: ", any(inter_rater.index.duplicated()))


df = pd.concat(
    evaluations + [inter_rater],
    join="outer",
    keys=center_keys,
    names=["center"],
    axis=1,
    ignore_index=False,
)

metadata = (
    pd.read_csv(
        METADATA,
        sep="\t",
    )
)[["participant_id", "medical_condition"]]
df = df.melt(ignore_index=False, value_name="score")

# %%
import seaborn as sns

plt.style.use("ggplot")

Y_LABEL = "score ↑ ∈ [0, 1]"
df["metric"] = df["metric"].apply(
    lambda x: x.replace("cldice", "clDice").replace("dice", "DSC")
)
df = df.rename(columns={"score": Y_LABEL})
df = df.dropna(subset=[Y_LABEL])

center_order = ["Yale model", "inter-rater", "Yale finetuned model"]
rater_order = ["test on FL", "test on DD", "test on LM"]
metrics = ["DSC", "clDice"]

fig, axes = plt.subplots(1, len(metrics), figsize=(12, 5), sharey=True)

for ax, metric in zip(axes, metrics):
    d = df[df["metric"] == metric]
    models = d[d["rater"] != "inter-rater"]
    inter = d[d["rater"] == "inter-rater"]

    _boxplot(
        models,
        x="center",
        y=Y_LABEL,
        hue="rater",
        order=center_order,
        hue_order=rater_order,
        ax=ax,
        figsize=None,
        legend_loc=None,
        bbox_to_anchor=None,
        point_size=5,
    )
    sns.swarmplot(
        ax=ax,
        data=models,
        x="center",
        y=Y_LABEL,
        hue="rater",
        order=center_order,
        hue_order=rater_order,
        alpha=0.8,
        size=5,
        palette=sns.color_palette("colorblind"),
        legend=False,
        dodge=True,
    )
    _boxplot(
        inter,
        x="center",
        y=Y_LABEL,
        order=center_order,
        ax=ax,
        hue=None,
        hue_order=None,
        figsize=None,
        legend_loc=None,
        bbox_to_anchor=None,
        point_size=5,
        width=0.3,
        palette=sns.color_palette("colorblind")[4:],
    )
    sns.swarmplot(
        ax=ax,
        data=inter,
        x="center",
        y=Y_LABEL,
        order=center_order,
        palette=sns.color_palette("colorblind")[4:],
        alpha=0.8,
        dodge=False,
        size=5,
        legend=False,
    )

    ax.set_title(metric)
    ax.set_xlabel("")

# Keep a single legend
for ax in axes[1:]:
    if ax.get_legend():
        ax.get_legend().remove()

plt.tight_layout()
plt.show()
# %%
