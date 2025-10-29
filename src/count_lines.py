# count_lines.py
from pathlib import Path
import sys

def count_lines(p):
    cnt = 0
    with open(p, 'r', encoding='utf-8') as f:
        for _ in f:
            cnt += 1
    return cnt

if __name__ == "__main__":
    p = Path(sys.argv[1])
    print("Counting lines in", p)
    print(count_lines(p))
