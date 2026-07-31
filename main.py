"""
Main Entry Point -- Desktop UI chalata hai.

IMPORTANT: 'torch' ko yahan sabse pehle import karna zaroori hai, PyQt5
se pehle. Windows par agar PyQt5 pehle load ho jaye, to uski Qt5 DLLs
(jaise OpenMP runtime) torch ki DLL loading ke sath conflict kar sakti
hain aur "DLL initialization routine failed" error deti hain. Torch ko
pehle import karke hum iski DLLs ko "claim" kar lete hain PyQt5 se pehle.

CLI (terminal-only) mode ke liye 'python -m src.orchestrator' seedha use kar
sakte ho -- wo bhi kaam karta rahega testing/debugging ke liye.
"""

import torch  # noqa: F401 -- yahan import karna zaroori hai (DLL load order fix ke liye)

import sys

try:
    from UI.main_window import main as run_ui
except ImportError:
    from UI.main_window import main as run_ui


if __name__ == "__main__":
    run_ui()