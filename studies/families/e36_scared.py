"""SCARED jobs use a separate device lock range (142..144)."""
import sys
from e36 import run
if __name__ == '__main__':
    run(int(sys.argv[1])-100,'SCARED')
