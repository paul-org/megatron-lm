import mlflow
import mlflow.pytorch

from megatron import is_last_rank


class MLFlowLogger():

    @staticmethod
    def initialize(exp_name, uri='http://172.30.0.202:5000'):
        if is_last_rank():
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(exp_name)
            mlflow.start_run()


    @staticmethod
    def log_hparams(hparams):
        if is_last_rank():
            if mlflow.active_run() is None:
                raise AssertionError('You need to initialize, first.')

            if not isinstance(hparams, dict):
                hparams = vars(hparams)

            for key, value in hparams.items():
                MLFlowLogger.log_hparam(key, value)


    @staticmethod
    def log_metrics(metrics):
        if is_last_rank():
            if mlflow.active_run() is None:
                raise AssertionError('You need to initialize, first.')

            for key, value in metrics.items():
                MLFlowLogger.log_metric(key, value)


    @staticmethod
    def log_hparam(key, value):
        if is_last_rank():
            if mlflow.active_run() is None:
                raise AssertionError('You need to initialize, first.')

            mlflow.log_param(key, value)


    @staticmethod
    def log_metric(key, value):
        if is_last_rank():
            if mlflow.active_run() is None:
                raise AssertionError('You need to initialize, first.')

            mlflow.log_metric(key, float(value))


    @staticmethod
    def finalize():
        if is_last_rank():
            if mlflow.active_run() is None:
                raise AssertionError('You need to initialize, first.')

            mlflow.end_run()
