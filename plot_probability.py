from argparse import ArgumentParser, RawTextHelpFormatter
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FONTSIZE_TICK = 15
FONTSIZE_LEGEND = 15
FONTSIZE_LABEL = 20


def parse_args():
    parser = ArgumentParser(
        description="Plot kNN-LM stats by count.",
        formatter_class=RawTextHelpFormatter,
    )
    # fmt: off
    parser.add_argument("--base-model-name", "-m", metavar="MODEL", required=True)
    parser.add_argument("--plot-type", "-t", choices=["prob"], required=True)
    # fmt: on
    return parser.parse_args()


def get_knnlm_stats_path(args, knnlm_stats_dir, num_neighbors=16, temperature=1):
    return (
        knnlm_stats_dir
        / f"knnlm_stats_by_count_k{num_neighbors}_temp{temperature}.pkl"
    )


def plot_each_line(
    knnlm_stats_path,
    bin_base=2,
    column_name="knn_prob_mean",
    marker="o",
    label="kNN",
    linestyle="solid",
    color="black",
):
    knnlm_stats_df = pd.read_pickle(knnlm_stats_path)
    max_freq = knnlm_stats_df["count"].max()
    bins = bin_base ** np.arange(np.ceil(np.emath.logn(bin_base, max_freq)) + 1)
    knnlm_stats_df["count_bin"] = pd.cut(knnlm_stats_df["count"], bins, right=False)
    bin_df = (
        knnlm_stats_df.groupby("count_bin", observed=False)[column_name]
        .mean()
        .reset_index()
    ).dropna(how="any")
    bin_centers = [np.sqrt(bin.left * bin.right) for bin in bin_df["count_bin"]]
    plt.plot(
        bin_centers,
        bin_df[column_name],
        label=label,
        marker=marker,
        linestyle=linestyle,
        color=color,
    )


def plot_fig(
    xlabel,
    ylabel,
    fig_path,
    legend=True,
    legend_loc="upper left",
    legend_ncol=2,
    xscale_log=True,
    ylim=None,
):
    if legend:
        plt.legend(loc=legend_loc, ncol=legend_ncol, fontsize=FONTSIZE_LEGEND)
    plt.xlabel(xlabel, fontsize=FONTSIZE_LABEL)
    plt.ylabel(ylabel, fontsize=FONTSIZE_LABEL)
    plt.xticks(fontsize=FONTSIZE_TICK)
    plt.yticks(fontsize=FONTSIZE_TICK)
    plt.grid(which="major", color="lightgrey")
    plt.tick_params(axis="x", which="major", length=7)
    plt.tick_params(axis="x", which="minor", length=5)

    if xscale_log:
        plt.xscale("log")
    if ylim is not None:
        ylim()
    plt.savefig(fig_path, bbox_inches="tight")
    plt.show()
    plt.close()
    print("Figure saved:", fig_path)



def main(args):
    knnlm_stats_dir = Path(f"stats/{args.base_model_name}/")
    fig_dir = "figures" / args.base_model_name
    fig_dir.mkdir(exist_ok=True)
    if args.plot_type == "prob":
        plt.figure(figsize=plt.figaspect(6 / 10))
        knn_params = [(16, 1), (16, 10), (1024, 1), (1024, 10)]
        markers = ["o", "^", "s", "x", "d"]
        colors = ["tab:blue", "tab:orange", "tab:red", "tab:green", "tab:purple"]
        linestyles = ["solid", "dashed", "dashed", "dotted", "dotted"]
        plot_each_line(
            bin_base=2,
            knnlm_stats_path=get_knnlm_stats_path(args, knnlm_stats_dir),
            column_name="lm_prob_mean",
            label="Base LM",
            marker=markers[0],
            linestyle=linestyles[0],
            color=colors[0],
        )
        for (k, temp), marker, color, linestyle in zip(
            knn_params, markers[1:], colors[1:], linestyles[1:]
        ):
            knnlm_stats_path = get_knnlm_stats_path(
                args,
                knnlm_stats_dir,
                num_neighbors=k,
                temperature=temp,
            )
            plot_each_line(
                knnlm_stats_path,
                column_name="knn_prob_mean",
                marker=marker,
                label=rf"kNN (k={k},$\tau$={temp})",
                linestyle=linestyle,
                color=color,
                bin_base=2,
            )
        plot_fig(
            xlabel="Datastore frequency",
            ylabel="Probability",
            fig_path=(
                fig_dir
                / f"knn_prob_by_count_bin.pdf"
            ),
            ylim=lambda: plt.ylim(top=1.02),
        )
    else:
        raise NotImplementedError


if __name__ == "__main__":
    args = parse_args()
    main(args)
