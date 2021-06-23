# Tasks for KoGPT3

## Install

- Install `Megatron-LM` repository

  ```bash
  git clone git@github.com:SKT-LSL/Megatron-LM.git
  pip install -r requirements.txt
  pip install -r tasks_kogpt/requirements.txt
  ```

- Download pretrained checkpoint files from `AWS S3`

  ```bash
  # e.g. download 125M, 1B, 8B models into 'checkpoints' directory
  aws s3 cp s3://skt-lsl-apne2/model/gpt3_125M_0.1.6/ ~/Megatron-LM/checkpoints/gpt3_125M_0.1.6 --recursive
  aws s3 cp s3://skt-lsl-apne2/model/gpt3_1B_0.1.6/ ~/Megatron-LM/checkpoints/gpt3_1B_0.1.6 --recursive
  aws s3 cp s3://skt-lsl-apne2/model/gpt3_8B_0.1.6/ ~/Megatron-LM/checkpoints/gpt3_8B_0.1.6 --recursive
  ```

- Download subtask datasets from `subtask-dataset` repository by `git clone`

  - See [README](https://github.com/SKT-LSL/subtask-dataset/blob/main/README.md)
  - Locate `Megatron-LM` and `subtask-dataset` directories in your `$HOME` directory

    ```bash
    $HOME/Megatron-LM
    $HOME/subtask-dataset
    ```

- Run a docker container in `kogpt3-docker-containers` repository

  - See [README](https://github.com/SKT-LSL/kogpt3-docker-containers/blob/main/README.md)
  - Use `megatron:xxx` or `megatron-dev:xxx` container

## Run

:warning: Run all commmands on a docker container

### Run scripts on a machine

- Print the usage

  ```bash
  # run a script w/ no arguments
  ./tasks_kogpt/scripts/finetune.sh
  ./tasks_kogpt/scripts/fewshot.sh
  ```

- Run a task

  ```bash
  # run a script w/ model size and task name
  ./tasks_kogpt/scripts/finetune.sh 125M kobest_boolq
  ./tasks_kogpt/scripts/fewshot.sh 125M kobest_boolq
  ```

- Run all tasks

  ```bash
  # run a script w/ model size only
  ./tasks_kogpt/scripts/finetune.sh 125M
  ./tasks_kogpt/scripts/fewshot.sh 125M
  ```

### Run scripts on the `slurm` cluster

- Run all tasks

  ```bash
  # run a script w/ model size only
  ./tasks_kogpt/scripts_slurm/finetune.sh 125M
  ./tasks_kogpt/scripts_slurm/fewshot.sh 125M
  ```

### Debug codes and scripts on a machine

- Run a task w/ a sample dataset

  ```bash
  # run a script w/ model size and task name
  ./tasks_kogpt/scripts_sample/finetune.sh 125M kobest_boolq
  ./tasks_kogpt/scripts_sample/fewshot.sh 125M kobest_boolq
  ```

## Development

### Add a new task

1. Add a new dataset into `subtask-dataset` repository

1. Append the task name to task list in `collect_metrics.py` and `_args_gpt3.sh`

1. Make the task directory and code `data.py`, `fewshot.py`, `finetune.py`

### Add a new model checkpoint

1. Create a new `args_gpt3_${MODEL_SIZE}.sh` file and define variables

1. Download the checkpoints into `/checkpoints/gpt3_${MODEL_SIZE}_${DATA_VERSION}`

### Structure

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
- `_args_gpt3_${MODEL_SIZE}.sh`: specific configurations
- `_args_gpt3.sh`: Check shell script arguments and Set common configurations like `${DATA_VERSION}`, `${TASK_LIST}`
- `_args_pretrain_data_${DATA_VERSION}.sh`: Set pretraining and PPL datasets for `pretrain` and `ppl` evaluation
- `finetune_utils.py`: The substitute of `tasks/finetune_utils.py`
- `main.py`: Define the `main()` function and arguments
