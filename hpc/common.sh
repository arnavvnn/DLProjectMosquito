# Shared settings for every job. Edit ACCOUNT/QOS once if you have the "courses" account.
ACCOUNT=${ACCOUNT:-courses}
QOS=${QOS:-course}
export MOSQ_ROOT="$HOME/mosquito"
export HF_HOME="$HOME/.cache/huggingface"
export PYTHONUNBUFFERED=1
VENV="$HOME/venvs/mosq"
