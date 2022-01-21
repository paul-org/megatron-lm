import json
import argparse
import numpy as np
import pandas as pd

from scipy import stats

cat_idx_map = {
    "coherent": "01",
    "errorsrecovery": "02",
    "consistent": "03",
    "diversity": "04",
    "depth": "05",
    "likable": "06",
    "understand": "07",  # "flexible": "08",
    "informative": "09",
    "inquisitive": "10",
    "overall": "11",
}


def read_jsonl(fn):
    ret = []

    with open(fn, "r") as f:
        for line in f.readlines():
            if line.strip() != "":
                ret += [json.loads(line.strip())]

    return ret


def read_json(fn):
    with open(fn, "r") as f:
        js = json.load(f)

    return js


def define_argparser():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--hyp_files",
        default="./tasks_kogpt/result/full/semi_auto_eval/dev.predict.fu.brian.jsonl",
    )
    p.add_argument(
        "--fu_files", default="./tasks_kogpt/semi_auto_eval/data/fu_candidates.json"
    )
    p.add_argument(
        "--ref_files", default="./tasks_kogpt/semi_auto_eval/data/meta.dev.jsonl"
    )
    p.add_argument("--output_dir", default="./tasks_kogpt/semi_auto_eval")
    p.add_argument("--top_k", default=10)

    config = p.parse_args()

    return config


def get_hyp_score(pos_scores, neg_scores, reduce_fn):
    return -reduce_fn(pos_scores) / (reduce_fn(neg_scores) + reduce_fn(pos_scores))


if __name__ == "__main__":
    config = define_argparser()
    sorted_results = read_json("./tasks_kogpt/semi_auto_eval/sorted_result.json")
    ref_data = read_jsonl(config.ref_files)
    ordered_fu = read_json("./tasks_kogpt/semi_auto_eval/data/ki_fu_candidate.json")
    # ordered_fu = read_json("./tasks_kogpt/semi_auto_eval/ordered_fu.json")
    top = config.top_k

    FED_scores1 = {k: [] for k in cat_idx_map.keys()}
    FED_scores2 = {k: [] for k in cat_idx_map.keys()}
    human_eval = {k: [] for k in cat_idx_map.keys()}

    for data, meta in zip(sorted_results["Result"], ref_data):

        category = data["category"]
        avg_score = meta["avg_score"]

        # load ordered fu
        pos_FU = ordered_fu[category]["positive"][:top]
        neg_FU = ordered_fu[category]["negative"][:top]

        pos_FU_loss_dict = data["pos_fu_loss_rank"]
        neg_FU_loss_dict = data["neg_fu_loss_rank"]

        positve_loss_list = [
            pos_FU_loss_dict[fu][0] for fu in pos_FU
        ]  # fu[0]: original loss, fu[1]: scaled loss (min-max)
        netagive_loss_list = [neg_FU_loss_dict[fu][0] for fu in neg_FU]
        assert category == meta["category"]
        assert (
            top
            == len(pos_FU)
            == len(neg_FU)
            == len(positve_loss_list)
            == len(netagive_loss_list)
        )

        # calculate FED scores
        FED_score_orig = np.mean(netagive_loss_list) - np.mean(positve_loss_list)
        FED_score_adjusted = get_hyp_score(
            pos_scores=positve_loss_list,
            neg_scores=netagive_loss_list,
            reduce_fn=lambda x: sum([np.exp(x_i) for x_i in x]),
        )
        FED_scores1[category].append(FED_score_orig)
        FED_scores2[category].append(FED_score_adjusted)
        human_eval[category].append(avg_score)

    # FED_scores
    for type_of_metric, FED_score in zip(
        ("Orinal Fed Metric", "Adjusted Fed Metric"), (FED_scores1, FED_scores2)
    ):
        print("\n" + "=" * 50)
        print(f" {type_of_metric}")
        print("=" * 50 + "\n")

        df = pd.DataFrame(
            columns=["Quality", f"Pearson-Corr(top {top})", f"Spearman-Corr(top {top})"]
        )
        idx = 0
        for _category in FED_scores1.keys():
            p_corr, p_corr_p = stats.pearsonr(
                FED_score[_category], human_eval[_category]
            )
            s_corr, s_corr_p = stats.spearmanr(
                FED_score[_category], human_eval[_category]
            )
            df.loc[idx] = [_category, p_corr, s_corr]
            idx += 1
        print(df)
