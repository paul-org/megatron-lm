import os
import torch

try:
    import mlflow
    import mlflow.pytorch
except:
    # for no mlflow environment
    pass

from typing import Any, Dict, Optional
from megatron.training import get_args
from megatron.training.utils import is_last_rank


class MLFlowLogger:
    use_last_rank = True

    @classmethod
    def can_log(cls):
        args = get_args()
        return (args.mlflow_is_enabled and cls.use_last_rank and is_last_rank()) or (
            not cls.use_last_rank and torch.distributed.get_rank() == 0
        )

    @classmethod
    def initialize(cls, exp_name, use_last_rank=True):
        cls.use_last_rank = use_last_rank
        if cls.can_log():
            try:
                mlflow.set_tracking_uri(args.mlflow_uri)
                mlflow.set_experiment(exp_name)
                slurm_job_id = os.environ.get("SLURM_JOB_ID", "")
                slurm_job_name = os.environ.get("SLURM_JOB_NAME", "")
                run_name = f"{slurm_job_id} {slurm_job_name}"
                mlflow.start_run(run_name=run_name, run_id=args.mlflow_run_id)
            except mlflow.exceptions.MlflowException as e:
                print("MLflow initialization failed. Please check the server.")
                print(e)

    @classmethod
    def log_artifact(cls, path):
        if cls.can_log() and mlflow.active_run():
            mlflow.log_artifact(path)

    @classmethod
    def log_hparams(cls, hparams):
        if cls.can_log() and mlflow.active_run():
            if not isinstance(hparams, dict):
                hparams = vars(hparams)

            for key, value in hparams.items():
                MLFlowLogger.log_hparam(key, value)

    @classmethod
    def log_metrics(cls, metrics: Dict[str, float], step: Optional[int] = None):
        if cls.can_log() and mlflow.active_run():
            for key, value in metrics.items():
                MLFlowLogger.log_metric(key, value, step)

    @classmethod
    def log_tags(cls, tags: Dict[str, Any]):
        if cls.can_log() and mlflow.active_run():
            for key, value in tags.items():
                MLFlowLogger.log_tag(key, value)

    @classmethod
    def log_hparam(cls, key: str, value: Any):
        if cls.can_log() and mlflow.active_run():
            value = str(value)[:500]  # mlflow does not support long strings
            mlflow.log_param(key, value)

    @classmethod
    def log_metric(cls, key: str, value: float, step: Optional[int] = None):
        if cls.can_log() and mlflow.active_run():
            mlflow.log_metric(key, float(value), step)

    @classmethod
    def log_tag(cls, key: str, value: Any):
        if cls.can_log() and mlflow.active_run():
            mlflow.set_tag(key, value)

    @classmethod
    def finalize(cls):
        if cls.can_log() and mlflow.active_run():
            mlflow.end_run()

    @classmethod
    def save_checkpoint(cls, model, artifact_path):
        if cls.can_log() and mlflow.active_run():
            for i, sub_model in enumerate(model):
                mlflow.pytorch.log_model(sub_model.module, artifact_path + "-%d" % i)
