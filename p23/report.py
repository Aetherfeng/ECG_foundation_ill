"""Reuse P22 bootstrap draws and evaluation protocol, redirect all output to P23."""
from pilot import O,D,write
import evaluate as ev

if __name__=='__main__':
    ev.O=O
    ev.D=D
    ev.write=write
    ev.models=['B8','B9','B8plus','B9plus','B8R','B9R','MR','N0R']
    ev.comparisons=[('B8R','B8'),('B9R','B9'),('B8R','B8plus'),('B9R','B9plus'),('B9R','B8R')]
    ev.main()
