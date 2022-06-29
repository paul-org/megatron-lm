# Tasks for KoGPT3

## Install

- Setup python environment

  ```bash
  # assuming your current working directory is your home
  pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
  git clone https://github.com/NVIDIA/apex.git
  cd apex
  pip install -v --disable-pip-version-check --no-cache-dir --global-option="--cpp_ext" --global-option="--cuda_ext" ./
  cd ..
  ```

- Install `Megatron-LM` repository

  ```bash
  git clone git@github.com:SKT-LSL/Megatron-LM.git
  cd Megatron-LM
  pip install -r tasks_kogpt/requirements.txt
  ```

- Download pretrained checkpoint files from `AWS S3`

  ```bash
  # e.g. download Megatron-LM models into 'checkpoints' directory
  aws s3 cp s3://skt-lsl-apne2/model/gpt3_125M_0.1.6/ ~/Megatron-LM/checkpoints/gpt3_125M_0.1.6 --recursive
  aws s3 cp s3://skt-lsl-apne2/model/gpt3_1B_0.1.6/ ~/Megatron-LM/checkpoints/gpt3_1B_0.1.6 --recursive
  aws s3 cp s3://skt-lsl-apne2/model/gpt3_8B_0.1.6/ ~/Megatron-LM/checkpoints/gpt3_8B_0.1.6 --recursive
  aws s3 cp s3://skt-lsl-apne2/model/gpt3_18B_2021.7.23 ~/Megatron-LM/checkpoints/gpt3_18B_2021.7.23 --recursive
  ```

- Download subtask datasets from `subtask-dataset` repository by `git clone`

  - See [README](https://github.com/SKT-LSL/subtask-dataset/blob/main/README.md)
  - Locate `Megatron-LM` and `subtask-dataset` directories in your `$HOME` directory

    ```bash
    $HOME/Megatron-LM
    $HOME/subtask-dataset
    ```

  - build datasets and cahe them

    ```bash
    python tasks_kogpt/ko_datasets.py
    ```

## Run

### Run scripts on the `slurm` cluster

- build a docker image and convert it into a enroot image

  ```bash
  cd docker
  ./docker.build.sh
  ```

- Run all tasks

  ```bash
  # run the scripts w/ model size only
  ./tasks_kogpt/scripts_slurm/ppl_eval.sh 125M
  ./tasks_kogpt/scripts_slurm/fewshot.sh 125M
  ./tasks_kogpt/scripts_slurm/finetune.sh 125M
  ```

- Run a specific task

  ```bash
  # run the scripts script w/ model size, dataset version, and task name
  ./tasks_kogpt/scripts/ppl_eval.sh 125M 2021.6.23 kobest_boolq
  ./tasks_kogpt/scripts/fewshot.sh 125M 2021.6.23 kobest_boolq
  ./tasks_kogpt/scripts/finetune.sh 125M 2021.7.23 kobest_boolq
  ```

- Run a finetune task with different random seeds

  - set `SEED_LIST` in `_args_gpt3.sh`

- Customize parameters

  ```bash
  # the fourth and fifth arguments should be provided
  # Megatron-LM accepts the last if some parameters are the same
  ./tasks_kogpt/scripts_slurm/finetune.sh 18B 2021.6.23 kobest_boolq "" "Y" --lr 1e-7
  ```

### Debug codes and run scripts on a machine

- Run a docker container in `kogpt3-docker-containers` repository
  - See [README](https://github.com/SKT-LSL/kogpt3-docker-containers/blob/main/README.md)

- Run a task w/ a sample dataset
  :warning: Run all commmands on a docker container (`megatron:xxx` or `megatron-dev:xxx`)

  ```bash
  # run a script w/ model size, dataset version, and task name
  ./tasks_kogpt/scripts_example/finetune.sh 125M 2021.6.23 kobest_boolq
  ./tasks_kogpt/scripts_example/fewshot.sh 125M 2021.7.23 kobest_boolq
  ```

## Development

### Add a new task

1. Add a new dataset into `subtask-dataset` repository

1. Append the task name to task list in `common.py` and `_args_gpt3.sh` :exclamation:

1. Make the task directory and code `data.py`, `fewshot.py`, `finetune.py`

### Add a new model checkpoint

1. Create a new `args_gpt3_${MODEL_SIZE}.sh` file and define variables

1. Download the checkpoints into `/checkpoints/gpt3_${MODEL_SIZE}_${DATA_VERSION}`

### Structure

- `'a task'/`
  - `data.py`: A dataset class has `template_func` function for this task
  - `fewshot_gen.py`: Few-shot evaluation based on text generation
  - `fewshot.py`: Few-shot evaluation based on next token prediction
  - `finetune.py`: Finetuning and evaluation for this task
- `datasets/`: `Huggingface datasets` loaders
  - `kobest_datasets.py`: A loader to finetune with `KoBEST` dataset
  - `kobest_fewshot_datasets.py`: A loader to few-shot with `KoBEST` dataset
  - `klue_datasets.py`: A loader to finetune with `KLUE` dataset
  - `klue_fewshot_datasets.py`: A loader to few-shot with `KLUE` dataset
  - `koglue_datasets.py`: A loader to finetune with `KoGLUE` dataset
  - `koglue_fewshot_datasets.py`: A loader to few-shot with `KoGLUE` dataset
- `eval_utils/`: The substitute of `tasks/eval_utils.py`
  - `fewshot_gen.py`: A common class of few-shot evaluation based on text generation
  - `fewshot.py`: A common class of few-shot evaluation based on next token prediction
  - `text_classification.py`: A common class of 'classification' tasks
  - `text_similarity.py`: A common class of 'regression' tasks
- `scripts/`: Run tasks w/ full dataset
- `scripts_example/`: Run tasks w/ sample dataset to debug codes
- `scripts_slurm/`: Run tasks on the `slurm` cluster
- `utils/`
  - `dataframe_util.py`: Read/Write `jsonl` files as a `pandas.Dataframe`
  - `metric_file.py`: Save metric files into the `result/` directory during finetuning or zero-shot/fewshot evaluation
  - `tokenizer_util.py`: An utility class of the tokenzer
- `_args_gpt3_${MODEL_SIZE}.sh`: specific configurations
- `_args_pretrain_data_${DATA_VERSION}.sh`: Set pretraining and PPL datasets for `pretrain` and `ppl` evaluation
- `_args_gpt3.sh`: Check arguments and set common configurations :exclamation:
- `common.py`: Set common configurations :exclamation:
- `collect_metrics.py`: Collect metrics from multiple metric files and convert them to a 'leaderboard' format. Output `tsv` files are located in `result/` directory
- `finetune_utils.py`: The substitute of `tasks/finetune_utils.py`
- `ko_datasets.py`: A utility class to load `KoBEST`, `KLUE` and `KoGLUE` datasets on local and slurm
- `main.py`: Define the `main()` function and arguments
- `summary.py`: Collect metrics from mlflow experiments and convert them to a 'leaderboard' format. Output `tsv` files are located in `result/` directory
