FROM python:3.11.18-slim

WORKDIR /var/task

COPY deployment/requirements.txt /tmp/requirements.txt

RUN pip install --no-cache-dir \
    -r /tmp/requirements.txt \
    awslambdaric

COPY src /var/task/src

COPY deployment/lambda_handler.py /var/task/lambda_handler.py

COPY deployment/model/ /var/task/model/

ENTRYPOINT ["python", "-m", "awslambdaric"]

CMD ["lambda_handler.lambda_handler"]
