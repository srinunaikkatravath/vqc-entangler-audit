import os, time
from multiprocessing import Pool

def square_task(x):
    t0 = time.time()
    s = sum(i * i for i in range(5_000_000))
    return x, os.getpid(), time.time() - t0

if __name__ == "__main__":
    t_start = time.time()
    with Pool(processes=4) as pool:
        res = pool.map(square_task, range(8))
    print(f"Pool(4) 8 tasks finished in {time.time() - t_start:.2f}s")
    for r in res:
        print(" ", r)
