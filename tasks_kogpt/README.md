# Tasks for KoGPT3

## Install

- Install `Megatron-LM` repository

  ```bash
  git clone git@github.com:SKT-LSL/Megatron-LM.git
  ```

- Download pretrained checkpoint files from `AWS S3`

  ```bash
  # e.g. download 125M, 1B, 8B models into 'checkpoints' directory
  aws s3 cp s3://skt-lsl-apne2/model/gpt3_125M_0.1.6/ ~/Megatron-LM/checkpoints/gpt3_125M_0.1.6 --recursive
  aws s3 cp s3://skt-lsl-apne2/model/gpt3_1B_0.1.6/ ~/Megatron-LM/checkpoints/gpt3_1B_0.1.6 --recursive
  aws s3 cp s3://skt-lsl-apne2/model/gpt3_8B_0.1.6/ ~/Megatron-LM/checkpoints/gpt3_8B_0.1.6 --recursive
  ```

- Download subtask datasets from `subtask-dataset` repository

  - see [README](https://github.com/SKT-LSL/subtask-dataset/blob/main/README.md)

- Run a docker container in `kogpt3-docker-containers` repository

  - see [README](https://github.com/SKT-LSL/kogpt3-docker-containers/blob/main/README.md)

### Run

- Run a task

  ```bash
  ./tasks_kogpt/scripts/finetune.sh 125M kobest_boolq
  ./tasks_kogpt/scripts/fewshot.sh 125M kobest_boolq
  ```

- Run all tasks

  ```bash
  ./tasks_kogpt/scripts/finetune.sh 125M
  ./tasks_kogpt/scripts/fewshot.sh 125M
  ```

- Print the Usage

  ```bash
  ./tasks_kogpt/scripts/finetune.sh
  ./tasks_kogpt/scripts/fewshot.sh
  ```

### Debug

- Debug a task w/ sample data

  ```bash
  ./tasks_kogpt/scripts_sample/finetune.sh 125M kobest_boolq
  ./tasks_kogpt/scripts_sample/fewshot.sh 125M kobest_boolq
  ```

## Structure

- `'a task'/`
  - `data.py`: A dataset class has `template_func` function for this task
  - `fewshot.py`: Zeroshot or fewshot evaluation for this task
  - `finetune.py`: Finetuning and evaluation for this task
- `eval_utils/`: The substitute of `tasks/eval_utils.py`
  - `fewshot.py`: A common code of zeroshot or fewshot evaluation
  - `question_answering.py`: A common code of 'QA', 'NLI' tasks
  - `text_classification.py`: A common code of 'classification' tasks
  - `text_similarity.py`: A common code of 'regression' tasks
- `scripts/`: Run tasks w/ full dataset
- `scripts_sample/`: Run tasks w/ sample dataset to debug codes
- `scripts_slurm/`: Run tasks on the `slurm` cluster
- `utils/`
  - `dataframe_util.py`: Read/Write `jsonl` files as a `pandas.Dataframe`
  - `metric_file.py`: Save metric files into the `result/` directory during finetuning or zeroshot/fewshot evaluation
  - `tokenizer_util.py`: An utility class of the tokenzer
- `collect_metrics.py`: Collect metrics from multiple metric files and convert them to a 'leaderboard' format
- `finetune_utils.py`: The substitute of `tasks/finetune_utils.py`
- `main.py`: Define the `main()` function and arguments
