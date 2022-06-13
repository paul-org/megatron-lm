import os

import mlflow
import mlflow.pytorch

from typing import Any, Dict, Optional
from megatron import get_args
from megatron import is_last_rank


class MLFlowLogger:
    @staticmethod
    def initialize(exp_name, uri="http://10.40.21.13:32910"):
        args = get_args()
        if is_last_rank() and not args.disable_mlflow:
            try:
                mlflow.set_tracking_uri(uri)
                mlflow.set_experiment(exp_name)
                slurm_job_id = os.environ.get("SLURM_JOB_ID", None)
                mlflow.start_run(run_name=slurm_job_id, run_id=args.mlflow_run_id)
            except mlflow.exceptions.MlflowException as e:
                print("MLFlow initialization failed. Please check the server.")
                raise e

    @staticmethod
    def log_hparams(hparams):
        if is_last_rank():
            if mlflow.active_run():
                if not isinstance(hparams, dict):
                    hparams = vars(hparams)

                for key, value in hparams.items():
                    MLFlowLogger.log_hparam(key, value)

    @staticmethod
    def log_metrics(metrics: Dict[str, float], step: Optional[int] = None):
        if is_last_rank():
            if mlflow.active_run():
                for key, value in metrics.items():
                    MLFlowLogger.log_metric(key, value, step)

    @staticmethod
    def log_tags(tags: Dict[str, Any]):
        if is_last_rank():
            if mlflow.active_run():
                for key, value in tags.items():
                    MLFlowLogger.log_tag(key, value)

    @staticmethod
    def log_hparam(key: str, value: Any):
        if is_last_rank():
            if mlflow.active_run():
                mlflow.log_param(key, value)

    @staticmethod
    def log_metric(key: str, value: float, step: Optional[int] = None):
        if is_last_rank():
            if mlflow.active_run():
                mlflow.log_metric(key, float(value), step)

    @staticmethod
    def log_tag(key: str, value: Any):
        if is_last_rank():
            if mlflow.active_run():
                mlflow.set_tag(key, value)

    @staticmethod
    def finalize():
        if is_last_rank():
            if mlflow.active_run():
                mlflow.end_run()

    @staticmethod
    def save_checkpoint(model, artifact_path):
        if is_last_rank():
            if mlflow.active_run():
                for i, sub_model in enumerate(model):
                    mlflow.pytorch.log_model(
                        sub_model.module, artifact_path + "-%d" % i
                    )
