import argparse
import os
from mlflow.tracking import MlflowClient
from mlflow.entities import ViewType
import pandas as pd

client = MlflowClient(
    tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://10.40.21.234:32910")
)

megatron_tasks = ["GLM finetune"]


def get_ex_list(date):
    return megatron_tasks


def dataset2metric_key(dataset, task_type="finetune"):
    if task_type == "finetune":
        if dataset in ["klue_mrc"]:
            return "val_rouge_l_f1"
        elif dataset in ["korsts", "klue_sts"]:
            return "val_pearson"
        else:
            return "val_weighted_f1"
    elif task_type == "fewshot":
        return "val_accuracy"
    elif task_type == "fewshot_gen":
        return "val_accuracy"
    else:
        raise Exception(f"invliad task_type: '{task_type}'")


def main(date, output_file, task_type):
    task2experiment_id = {}
    for ex in client.list_experiments(view_type=ViewType.ACTIVE_ONLY):
        if ex.name in get_ex_list(date):
            task2experiment_id[ex.name] = ex.experiment_id

    df = None
    for task, experiment_id in task2experiment_id.items():
        if date:
            filter_string = f'tags.date="{date}"'
        else:
            filter_string = ""

        rows = []
        for run in client.search_runs(experiment_id, filter_string=filter_string):
            if run.info.status == "FINISHED":
                params = run.data.params
                tags = run.data.tags

                metric_key = dataset2metric_key(tags["task"], task_type)
                metric_history = client.get_metric_history(
                    run.info.run_id, key=metric_key
                )

                try:
                    # best_metric = max([m.value for m in metric_history])  # pick best
                    last_metric = metric_history[-1].value
                    row = {
                        "pretrained_checkpoint": tags["pretrained_checkpoint"],
                        "task": tags["task"],
                        "score": last_metric,
                    }
                    rows.append(row)
                except:
                    print(tags["task"], metric_key, metric_history)

        if len(rows) > 0:
            new_df = pd.DataFrame(rows)
            print(new_df.to_string())

            new_df = new_df.groupby(["pretrained_checkpoint", "task"]).mean("score")
            print()
            print(new_df.to_string())
            if df is None:
                df = new_df
            else:
                df = pd.merge(df, new_df, on="pretrained_checkpoint", how="outer")

    if df is None or len(df) == 0:
        raise Exception(f"no data is found. date={date}")

    df = df.sort_values(by=["pretrained_checkpoint", "task"])
    df = df.reset_index()
    df = df.pivot("pretrained_checkpoint", "task", "score")

    header_df = pd.DataFrame([{c: c for c in df.columns}])
    header_df.index = ['task'] * len(header_df)
    df = pd.concat([header_df, df])  # add header to copy & paste easily

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=True)
    print()
    print(df.to_string())
    print(f"writed into '{output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2022-06-20")
    parser.add_argument(
        "--output_file", default="tasks_kogpt/repors/metrics_finetune.csv"
    )
    parser.add_argument(
        "--task_type",
        default="finetune",
        choices=["finetune", "fewshot", "fewshot_gen"],
    )
    args = parser.parse_args()

    if args.date:
        args.output_file = args.output_file.replace(".csv", f".{args.date}.csv")
    print(args)
    main(date=args.date, output_file=args.output_file, task_type=args.task_type)
