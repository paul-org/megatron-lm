import os
import glob
import argparse

import pandas as pd

kobest_tasks = ["kobest_boolq", "kobest_nsmc"]
koglue_tasks = ["cola", "kornli", "korsts", "nsmc", "paws", "qpairs"]


def pick_best(
    df: pd.DataFrame, epoch_col="epoch/fewshot-k", score_col="score"
) -> pd.DataFrame:
    out_df = pd.DataFrame()

    models = df.model.unique()
    tasks = df.task.unique()
    for task_type in ["fewshot", "finetune"]:
        for model in models:
            for task in tasks:
                sub_df = df[
                    (df.model == model)
                    & (df.task == task)
                    & (df.task_type == task_type)
                ]
                if task_type == "fewshot":
                    sub_df = sub_df.drop("epoch", axis=1)

                if len(sub_df):
                    sub_df = sub_df.dropna(axis=1, how="all")
                    for old_column in ["fewshot-k", "epoch"]:
                        sub_df = sub_df.rename(columns={old_column: epoch_col})
                    for old_column in ["accuracy", "pearson"]:
                        sub_df = sub_df.rename(columns={old_column: score_col})

                    best_epoch_df = sub_df.sort_values(
                        by=score_col, ascending=False
                    ).head(1)
                    out_df = out_df.append(best_epoch_df, ignore_index=True)
    return out_df.sort_values(by=["model", "task_type", "task"])


def group_by_model(df: pd.DataFrame, score_col="score") -> pd.DataFrame:
    rows = []

    models = df.model.unique()
    for model in models:
        sub_df = df[df.model == model].set_index("task")

        row = {"model": model}
        row.update(sub_df[score_col].to_dict())
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    dir = os.path.dirname(__file__)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--job_group",
        help="a sub-directory name in 'result/' directory. default is the date of submitting jobs to slurm. e.g '2021-06-18' ",
    )
    args = parser.parse_args()
    if not args.job_group:
        parser.print_help()
        job_groups = [
            job_group
            for job_group in os.listdir(f"{dir}/result/")
            if os.path.isdir(os.path.join(f"{dir}/result/", job_group))
        ]
        print("[Examples]")
        for job_group in job_groups:
            print(f"python ./tasks_kogpt/collect_metrics.py --job_group {job_group}")
        exit()

    in_filepaths = glob.glob(f"{dir}/result/{args.job_group}/*/*.tsv")
    print("in_filepaths:", [os.path.basename(path) for path in in_filepaths])
    assert len(in_filepaths) > 0, "result tsv files doen't exist."

    df = pd.DataFrame()
    for in_filepath in in_filepaths:
        df = df.append(pd.read_csv(in_filepath, sep="\t"), ignore_index=True)

    df = df[
        ["model", "task", "task_type"]
        + ["epoch", "fewshot-k"]
        + ["accuracy", "pearson"]
    ]
    df = pick_best(df)

    for task_group, tasks in [
        ("kobest", kobest_tasks),
        ("koglue", koglue_tasks),
    ]:
        for task_type in ["finetune", "fewshot"]:
            out_filepath = os.path.join(
                dir, "result", f"{args.job_group}.{task_group}.{task_type}.tsv"
            )
            sub_df = df[(df.task.isin(tasks)) & (df.task_type == task_type)]
            sub_df = sub_df.drop("task_type", axis=1)

            model2metrics = group_by_model(sub_df)
            if len(model2metrics) > 0:
                model2metrics.to_csv(
                    out_filepath,
                    sep="\t",
                    float_format="%.2f",
                    index=False,
                    na_rep="",
                )
                print()
                print(out_filepath)
                print(model2metrics)
