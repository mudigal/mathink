# Load with:  source scripts/pod_env.sh   (on the Pod)
cd /workspace/mathink
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME=/workspace/hf_cache                 # model downloads stay on the volume
export MATHINK_CACHE=/workspace/cache              # dataset archives stay on the volume
export UV_PROJECT_ENVIRONMENT=/root/mathink-venv   # Python packages on the fast local disk
export UV_CACHE_DIR=/root/.cache/uv
export UV_LINK_MODE=copy                           # silences a harmless uv warning
export WANDB_PROJECT=mathink                       # W&B project name
[ -f .env ] && { set -a; source .env; set +a; }    # HF_TOKEN, WANDB_API_KEY
mkdir -p /root/mathink-data && ln -sfn /root/mathink-data data   # data -> fast local disk
echo "Pod environment loaded: $(pwd), venv=$UV_PROJECT_ENVIRONMENT"