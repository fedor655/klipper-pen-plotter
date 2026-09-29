"""Common bootstrap for scripts: put plotter/ on sys.path and chdir there (data files live there)."""
import os, sys
HERE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plotter"))
sys.path.insert(0, HERE)
os.chdir(HERE)
