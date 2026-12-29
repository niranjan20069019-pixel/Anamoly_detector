"""Create real CPU load so the Live Monitor has something to react to.

    python scripts/cpu_load.py          # 30 seconds
    python scripts/cpu_load.py 60       # up to 120 seconds; Ctrl+C stops early
"""

import multiprocessing as mp
import sys
import time


def burn(until: float) -> None:
    while time.time() < until:
        pass


if __name__ == "__main__":
    seconds = min(int(sys.argv[1]) if len(sys.argv) > 1 else 30, 120)
    until = time.time() + seconds
    workers = [mp.Process(target=burn, args=(until,), daemon=True) for _ in range(mp.cpu_count())]
    print(f"Loading {len(workers)} CPU cores for {seconds}s. Ctrl+C to stop.")
    for w in workers:
        w.start()
    try:
        for w in workers:
            w.join()
    except KeyboardInterrupt:
        print("Stopped.")
