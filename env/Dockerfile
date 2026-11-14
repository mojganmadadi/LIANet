# LIANet environment (pretraining and fine-tuning), as used for the paper.
#   docker build -t lianet -f env/Dockerfile env/
FROM pytorch/pytorch:2.3.0-cuda11.8-cudnn8-devel

RUN apt-get update && apt-get install -y --no-install-recommends git tmux htop nano \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Run as the host user so files written to mounted folders keep your ownership.
ARG HOST_UID=1000
ARG HOST_GID=1000
RUN groupadd -g ${HOST_GID} usergroup && useradd -m -u ${HOST_UID} -g usergroup user
USER user

ENV LIANET_DATA=/home/user/data \
    LIANET_RESULTS=/home/user/results
WORKDIR /home/user/LIANet
CMD ["bash"]
