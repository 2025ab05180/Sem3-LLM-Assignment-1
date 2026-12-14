# Setup and execution

Use Python 3.11 (64-bit), an Ampere-or-newer NVIDIA GPU with native bfloat16 support, and a driver compatible with CUDA 12.4. Allow at least 15 GB of free disk space. The first run downloads the archived IRS publications and the pinned pretrained checkpoint; no API key is needed.

Open PowerShell in this directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

Run all commands from the same directory. The last command executes the notebook from start to finish, updates its visible outputs, exports the HTML, and writes the Word report, corpus, JSONL splits, measurements and model checkpoints. Raw PDF and extraction caches are kept under the user's home directory, outside the project. Rerunning replaces the generated outputs. Exact floating-point results can vary across hardware and CUDA library versions; the qualitative commentary describes the supplied run.
