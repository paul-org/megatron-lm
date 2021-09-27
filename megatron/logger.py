import mlflow
import mlflow.pytorch


class MLFlowLogger():

    def __init__(self, exp_name, uri):
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(exp_name)
        mlflow.start_run()


    def log_hparams(self, hparams):
        if not isinstance(hparams, dict):
            hparams = vars(hparams)

        for key, value in hparams.items():
            mlflow.log_param(key, value)


    def log_metrics(self, metrics):
        for key, value in metrics.items():
            mlflow.log_param(key, value)


    def log_hparam(self, key, value):
        mlflow.log_param(key, value)


    def log_metric(self, key, value):
        mlflow.log_metric(key, value)


    def finalize(self):
        mlflow.end_run()
