import pickle
from argparse import ArgumentParser, RawTextHelpFormatter
from collections import Counter, defaultdict
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def parse_args():
    parser = ArgumentParser(
        description="Convert kNN-LM stats to dataframe.",
        formatter_class=RawTextHelpFormatter,
    )
    # fmt: off
    parser.add_argument("--base-model-name", "-m", metavar="MODEL", required=True)
    parser.add_argument("--num-neighbors", "-k", type=int, required=True)
    parser.add_argument("--temp", "-t", type=str, required=True)
    # fmt: on
    return parser.parse_args()


class KNNProbStats(object):
    def __init__(self, num_neighbors):
        self.df = None
        self.num_neighbors = num_neighbors
        self.knn_probs_by_count = defaultdict(list)
        self.knn_hit_ratio_by_count = defaultdict(list)
        self.lm_probs_by_count = defaultdict(list)

    def append(
        self,
        count: int,
        label: int,
        knn_prob: np.float64,
        knns: List[int],
        lm_prob: np.float64,
    ):
        self.knn_probs_by_count[count].append(knn_prob)
        self.knn_hit_ratio_by_count[count].append(label in knns)
        self.lm_probs_by_count[count].append(lm_prob)

    def to_dataframe(self):
        dataframe = []
        for count in self.knn_probs_by_count.keys():
            knn_hit_ratio = np.array(self.knn_hit_ratio_by_count[count], dtype=int)
            knn_probs = np.array(self.knn_probs_by_count[count])
            lm_probs = np.array(self.lm_probs_by_count[count])

            dataframe.append(
                {
                    "count": count,
                    "test_count": len(knn_probs),
                    "knn_hit_ratio": knn_hit_ratio.mean(),
                    "knn_prob_mean": knn_probs.mean(),
                    "knn_prob_std": knn_probs.std(),
                    "lm_prob_mean": lm_probs.mean(),
                    "lm_prob_std": lm_probs.std(),
                }
            )
        return pd.DataFrame(dataframe)


def main(args):
    # load datastore
    dstore_dir = Path(f"dstores/{args.base_model_name}")
    vals_path = list(dstore_dir.glob("dstore_*_*_*_vals.npy"))[0]
    dim_size = int(vals_path.name.split("_")[3])
    dstore_size = int(vals_path.name.split("_")[2])

    vals = np.memmap(vals_path, dtype=np.int32, mode="r", shape=(dstore_size, 1))
    vals = np.array(vals).squeeze(-1)
    vals_count = Counter(vals)
    dstore_vocab = vals_count.keys()
    print("datastore loaded")

    # load knn probs
    knnlm_stats_dir = Path(f"stats/{args.base_model_name}/")
    knnlm_stats_path = knnlm_stats_dir / f"knnlm_stats_k{args.num_neighbors}_temp{args.temp}.pt"
    knnlm_stats = torch.load(knnlm_stats_path)
    print("knn stats tensor loaded")

    # collect knn stats
    labels = knnlm_stats["labels"].tolist()
    knn_probs = knnlm_stats["knn_log_probs"].exp().numpy()
    vals_at_knns = knnlm_stats["vals_at_knns"].tolist()
    lm_probs = knnlm_stats["lm_log_probs"].exp().numpy()

    knn_prob_stats_by_count = KNNProbStats(args.num_neighbors)

    for label, knn_prob, knns, lm_prob in tqdm(
        list(zip(labels, knn_probs, vals_at_knns, lm_probs)),
        desc="collect probs",
    ):
        knn_prob_stats_by_count.append(
            count=(
                openwebtext_count[label]
                if args.use_openwebtext_count
                else vals_count[label]
            ),
            label=label,
            knns=knns,
            knn_prob=knn_prob,
            lm_prob=lm_prob,
        )

    pkl_path = knnlm_stats_dir / f"knnlm_stats_by_count_k{args.num_neighbors}_temp{args.temp}.pkl"
    knn_prob_df = knn_prob_stats_by_count.to_dataframe()
    knn_prob_df.to_pickle(pkl_path)

    pd.set_option("display.float_format", "{:.1%}".format)
    print(knn_prob_df.sort_values("count"))


if __name__ == "__main__":
    args = parse_args()
    main(args)
