import datetime
import os
import glob
import argparse
import pandas as pd
from typing import Tuple

from tasks_kogpt.common import MODEL_SIZE_LIST, DATSET2TASKS, CATEGORY2TASKS


def task2metric(task: str, task_type: str = "finetune") -> Tuple[str, str]:
    if task_type in "finetune":
        for category, column, display_name in [
            ("multiple_choice", "accuracy", "Acc."),
            ("text_classification", "accuracy", "Acc."),
            ("text_generation", "f1", "F1"),
            ("text_similarity", "pearson", "Pearon's r"),
        ]:
            if task in CATEGORY2TASKS[category]:
                return column, display_name
    elif task_type in ["fewshot", "fewshot_gen"]:
        for category, column, display_name in [
            ("fewshot", "accuracy", "Acc."),
            ("fewshot_gen", "accuracy", "Acc."),
        ]:
            if task in CATEGORY2TASKS[category]:
                return column, display_name

    raise Exception(f"metric for task '{task}' isn't defined.")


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

                if len(sub_df) > 0:
                    sub_df = sub_df.dropna(axis=1, how="all")
                    for column in ["fewshot-k", "epoch"]:
                        sub_df = sub_df.rename(columns={column: epoch_col})

                    column, _ = task2metric(task, task_type)
                    sub_df = sub_df.rename(columns={column: score_col})

                    best_epoch_df = sub_df.sort_values(
                        by=score_col, ascending=False
                    ).head(1)
                    out_df = pd.concat([out_df, best_epoch_df], ignore_index=True)
    return out_df.sort_values(by=["model", "task_type", "task"])


def group_by_model(
    df: pd.DataFrame, score_col="score", model_list=MODEL_SIZE_LIST
) -> pd.DataFrame:
    def sorter(column):
        mapper = {name: order for order, name in enumerate(model_list)}
        return column.map(mapper)

    if len(df) == 0:
        return pd.DataFrame()

    rows = []
    models = df.model.unique()
    tasks = df.task.unique()
    for model in models:
        sub_df = df[df.model == model].set_index("task")
        model_size, pretrain_data_version = model.split(".", maxsplit=1)

        row = {
            "model size": model_size,
            "pretrain data": pretrain_data_version,
        }
        row.update(sub_df[score_col].to_dict())
        rows.append(row)
    data_df = pd.DataFrame(rows)
    data_df = data_df.sort_values(by="model size", key=sorter)

    common_columns = list(data_df.columns)[: len(data_df.columns) - len(tasks)]
    row = {col: "" for col in common_columns}
    for task in tasks:  # show metrics on first row
        _, display_name = task2metric(task)
        row[task] = display_name
    metric_df = pd.DataFrame([row])
    return pd.concat([metric_df, data_df], ignore_index=True)


def df2leaderboard(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    for dataset, tasks in DATSET2TASKS.items():
        for task_type in ["finetune", "fewshot"]:
            out_filepath = os.path.join(
                dir, "result", f"{prefix}.{dataset}.{task_type}.tsv"
            )
            sub_df = df[(df.task.isin(tasks)) & (df.task_type == task_type)]
            sub_df = sub_df.drop("task_type", axis=1)

            pd.options.display.float_format = "{:,.2f}".format
            model2metrics = group_by_model(sub_df)
            if len(model2metrics) > 0:
                model2metrics.to_csv(
                    out_filepath,
                    sep="\t",
                    float_format="%.2f",
                    index=False,
                    na_rep="",
                )
                print(f"output file: {out_filepath}")
                print(model2metrics)


if __name__ == "__main__":
    dir = os.path.dirname(__file__)

    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--epochs", default=10, help="total epochs")
    parser.add_argument(
        "-j",
        "--job-groups",
        nargs="+",
        help="A sub-directory name in 'result/' directory. "
        "Default is the date of submitting jobs to slurm. e.g. '2021-06-18'",
    )
    parser.add_argument(
        "--merge-result",
        action="store_true",
        help="Merge or not merge sub-directoires in 'result/' directory.",
    )
    args = parser.parse_args()

    if not args.job_groups:
        parent_dirs = [
            os.path.join(f"{dir}/result/", job_group)
            for job_group in os.listdir(f"{dir}/result/")
            if not job_group.startswith("_")
            and os.path.isdir(os.path.join(f"{dir}/result/", job_group))
        ]
    else:
        parent_dirs = [
            os.path.join(f"{dir}/result/", job_group) for job_group in args.job_groups
        ]
    parent_dirs = sorted(parent_dirs)

    columns = (
        ["model", "task", "task_type"]
        + ["epoch", "fewshot-k"]
        + ["accuracy", "pearson", "f1"]
    )
    if args.merge_result:  # merge dataframes
        merged_df = pd.DataFrame()
        for parent_dir in parent_dirs:
            job_group = os.path.basename(parent_dir)
            in_filepaths = glob.glob(f"{parent_dir}/*/*.tsv")
            if len(in_filepaths) == 0:
                print(f"result tsv files doen't exist in {parent_dir}")
                continue

            print("*" * 50)
            print("job_group:", job_group)
            print("*" * 50)
            print("input files:", [os.path.basename(path) for path in in_filepaths])

            df = pd.DataFrame()
            for in_filepath in in_filepaths:
                _df = pd.read_csv(in_filepath, sep="\t")
                if _df["epoch"].max() == args.epochs:
                    df = pd.concat([df, _df], ignore_index=True)

            if df["epoch"].max() == args.epochs:
                df = pick_best(df[columns])
                merged_df = pd.concat([merged_df, df], ignore_index=True)

        if args.job_groups and len(args.job_groups) == 1:
            job_group = args.job_groups[0]
        else:
            job_group = datetime.datetime.now().strftime("%Y-%m-%d")

        if len(merged_df) > 1:
            df2leaderboard(merged_df, prefix=job_group)
    else:  # split result (default)
        for parent_dir in parent_dirs:
            job_group = os.path.basename(parent_dir)
            in_filepaths = glob.glob(f"{parent_dir}/*/*.tsv")
            if len(in_filepaths) == 0:
                print(f"result tsv files doen't exist in {parent_dir}")
                continue
            print()
            print("*" * 50)
            print("job_group:", job_group)
            print("*" * 50)
            print("input files:", [os.path.basename(path) for path in in_filepaths])

            df = pd.DataFrame()
            for in_filepath in in_filepaths:
                _df = pd.read_csv(in_filepath, sep="\t")
                if _df["epoch"].max() == args.epochs:
                    _df = pick_best(_df[columns])
                    df = pd.concat([df, _df], ignore_index=True)

            if len(df) > 1:
                print(df)  # w/ best epoch
                df = df.sort_values("score").drop_duplicates("task", keep="last")
                df2leaderboard(df, prefix=job_group)
