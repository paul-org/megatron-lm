FROM nvcr.io/nvidia/pytorch:20.12-py3

RUN pip install tokenizers kss -i https://pypi.python.org/simple

COPY MetaLearner_SDK-0.7.0-py3-none-any.whl MetaLearner_SDK-0.7.0-py3-none-any.whl
RUN pip install ./MetaLearner_SDK-0.7.0-py3-none-any.whl
