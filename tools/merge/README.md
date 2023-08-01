# HOW TO CONVERT

Note that all execution should be done at root directory (e.g. ~/Megatron-LM/) of the repo.

## Preparation

Download model file from AWS S3:

```sh
aws s3 cp s3://skt-lsl-apne2/model/gpt3_125M_0.1.6/ ~/Megatron-LM/checkpoints/gpt3_125M_0.1.6 --recursive
```

Locate Enroot Image file:

```sh
~/Megatron-LM/enroot_image/megatron+22.11.sqsh
```

## Run

```sh
./tools/merge/run.sh 125M 0.1.6
```

## Run Procedure Step by Step

1. Merge Pipeline Parallel (PP)

    ```sh
    sbatch ./tools/merge/merge_pp.sh 125M 0.1.6
    ```

1. Merge Tensormodel Parallel (TP)

    ```sh
    sbatch ./tools/merge/merge_tp.sh 125M 0.1.6
    ```

1. Convert Megatron Model to Huggingface Model

    ```sh
    sbatch ./tools/merge/convert_megatron_checkpoint.sh {ckpt_path} {tokenizer_path}
    ```

1. Test Integrity

    ```sh
    sbatch ./tools/merge/inference_hf.sh 125M 0.1.6
    ```
