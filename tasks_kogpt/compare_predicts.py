from tasks_kogpt.utils.dataframe_util import DataframeUtil
import os


def compare_two_predicts(old_jsonl_file, new_jsonl_file):
    old_df = DataframeUtil.load_from_jsonl_file(old_jsonl_file)
    new_df = DataframeUtil.load_from_jsonl_file(new_jsonl_file)

    _old_df = old_df.drop(columns=["label", "correct", "softmax"])
    _new_df = new_df.drop(columns=["label", "correct", "softmax"])
    diff_df = _old_df.compare(_new_df)
    diff_df = diff_df.join(new_df.drop(columns=["id"]), how="left")
    print()
    print(os.path.dirname(new_jsonl_file))
    print(f"worse predicts in {os.path.basename(new_jsonl_file)}")
    worse_df = diff_df[diff_df.correct == False].drop(
        columns=[("predict", "self"), ("predict", "other")]
    )
    print(len(worse_df))
    print(worse_df.to_string())
    print()
    print(os.path.dirname(new_jsonl_file))
    print(f"better predicts in {os.path.basename(new_jsonl_file)}")
    better_df = diff_df[diff_df.correct == True].drop(
        columns=[("predict", "self"), ("predict", "other")]
    )
    print(len(better_df))
    print(better_df.to_string())


if __name__ == "__main__":
    old_jsonl_file = "tasks_kogpt/result/2021-07-19_18B/kobest_copa/1931.18B.2021.6.23.finetune.e10.predict.jsonl"
    new_jsonl_file = "tasks_kogpt/result/2021-08-11/kobest_copa/2051.18B.2021.7.23.finetune.e10.predict.jsonl"
    compare_two_predicts(old_jsonl_file, new_jsonl_file)
