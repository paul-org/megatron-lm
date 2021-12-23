FROM nvcr.io/nvidia/pytorch:21.05-py3

RUN pip install tokenizers kss scipy datasets rouge flask-restful mlflow

COPY MetaLearner_SDK-0.7.0-py3-none-any.whl MetaLearner_SDK-0.7.0-py3-none-any.whl
RUN pip install ./MetaLearner_SDK-0.7.0-py3-none-any.whl
