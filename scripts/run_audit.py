"""Audit a documented event log and saved probabilities, or run the example."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from incidentlens.audit import main

if __name__=='__main__':main()
