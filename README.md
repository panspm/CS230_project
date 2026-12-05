# CS230_project
CS230 project - LLM-Based Extraction of Healthcare Policy Rules

## Useful stuff
1. TA instructions for setting up GPUs on AWS
https://docs.google.com/document/d/1VaSA4zlzKftwRTF6uFVVi7tIYKcM5ND72wALlWN-Dsw/edit?tab=t.0

------------

2 An adapted version of above instructions has been used for setting up the AMD GPU.
The adapted version is called : AMD_GPU_Setup_cheatsheet.md

------------

3. To run Jupyter NB on GPU and access from Macbook.

ssh -L 8888:localhost:8888 amduser@172.22.44.57 # On MacBook


On GPU:
cd $CS230_ROOT

source msft_phi4/.venv/bin/activate

uv pip install notebook ipykernel  # Install jupyter

tmux new -s jupyter     # For long running Jupyter notebook

cd $CS230_ROOT

jupyter notebook \
    --no-browser \
    --ip=127.0.0.1 \
    --port=8888 \
    --ServerApp.root_dir="$CS230_ROOT"

To verify env: Env_Setup_Diagnostics.ipynb

Tmux helper commands:
Create session	tmux new -s jupyter
Detach session	Ctrl+B, followed by D
List sessions	tmux ls
Reattach session	tmux attach -t jupyter

Jupyter and its running computations will continue even if your MacBook disconnects. You will need to reestablish the SSH tunnel to access them again.

------------

4. DAILY CHEATSHEET:
Step 1: On MacBook: ssh -L 8888:localhost:8888 amduser@IP_addr

Step 2: On GPU:
cd $CS230_ROOT
source .venv/bin/activate
jupyter notebook --no-browser --ip=127.0.0.1 --port=8888

Step 3: On MacBook:
http://127.0.0.1:8888/tree?token=6a0bf6e7758f3e3505796cef36b5fff6dad6f396ecd899e7


-----------

Debugging GPU

rocm-smi --showmeminfo vram   # to inspect consumed GPU memory

rocm-smi --showpids


