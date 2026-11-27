"""Run a script of the ENFOR-SA tree under python -I: the working directory must be its pytorch folder."""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
