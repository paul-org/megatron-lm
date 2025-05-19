FROM nvcr.io/nvidia/pytorch:25.04-py3

RUN pip install --upgrade pip
COPY ./requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade-strategy only-if-needed -r requirements.txt
