# To plot the segmentation metrics (DSC and clDice). Figure 5.

# %%
import matplotlib.pyplot as plt
import pandas as pd
from itertools import combinations

from dural_perisinus_segmentation.plot.utils import boxplot

EVALUATIONS = [
    "../../../data/nnUNet_results/Dataset001_dante_yale/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs/Dataset001_dante_yale/bids_pred/desc-FL_label-lymph_evaluationDetails.tsv",
    "../../../data/nnUNet_results/Dataset001_dante_yale/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs/Dataset001_dante_yale/bids_pred/desc-DD_label-lymph_evaluationDetails.tsv",
    "../../../data/nnUNet_results/Dataset001_dante_yale/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/predictionsTs/Dataset001_dante_yale/bids_pred/desc-LM_label-lymph_evaluationDetails.tsv",
]
INTER_RATER_COMPARISON = [
    "../../../data/bids_yale/rater1-FL_rater2-DD_interraterDetails.tsv",
    "../../../data/bids_yale/rater1-LM_rater2-DD_interraterDetails.tsv",
    "../../../data/bids_yale/rater1-FL_rater2-LM_interraterDetails.tsv",
]
METADATA = "../../../data/bids_yale/metadata.tsv"

keys = [
    "test on FL",
    "test on DD",
    "test on LM",
]

# %%
if "inter-rater" not in keys:
    keys.append("inter-rater")

evaluations = []
for evaluation_path in EVALUATIONS:
    evaluations.append(
        pd.read_csv(
            evaluation_path,
            sep="\t",
        )
        .set_index("participant_id")
        .drop(columns=["session_id"])
    )

inter_raters = []
for interater_path in INTER_RATER_COMPARISON:
    inter_raters.append(
        pd.read_csv(
            interater_path,
            sep="\t",
        )
        .set_index("participant_id")
        .drop(columns=["session_id"])
    )
inter_rater = pd.concat(inter_raters)
print("Duplicated inter-rater participants: ", any(inter_rater.index.duplicated()))

df = pd.concat(
    evaluations + [inter_rater],
    join="outer",
    keys=keys,
    names=["rater"],
    axis=1,
)

metadata = (
    pd.read_csv(
        METADATA,
        sep="\t",
    )
)[["participant_id", "medical_condition"]]
df = df.stack(0, future_stack=True).reset_index()
df = df.melt(id_vars=["participant_id", "rater"], value_name="score", var_name="metric")
df = df.sort_values(["participant_id", "metric", "rater"])
df = df.merge(metadata, how="left")

# %%
Y_LABEL = "score ↑ ∈ [0, 1]"

df["metric"] = df["metric"].apply(
    lambda x: x.replace("cldice", "clDice").replace("dice", "DSC")
)
df = df.rename(columns={"score": Y_LABEL})
pairs_hue = list(combinations(range(len(keys)), 2))

boxplot(
    df=df,
    x="metric",
    y=Y_LABEL,
    hue="rater",
    order=["DSC", "clDice"],
    hue_order=keys,
    legend_loc="lower left",
    test_mode="independent",
    pairs_test=pairs_hue,
    y_space_above_last_value=0.02,
    y_space_between_bars=0.05,
)
plt.tight_layout()
plt.show()

# %%
