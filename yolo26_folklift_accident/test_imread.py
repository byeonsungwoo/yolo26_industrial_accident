import time, numpy as np, cv2
from pathlib import Path
from turbojpeg import TurboJPEG, TJPF_BGR

p = Path("/workspace/forklift_dataset/images/train/L-210806_B02_B_UA-01_001_0001.jpg")
buf = p.read_bytes()
jpeg = TurboJPEG()

# warmup
for _ in range(10):
    cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    jpeg.decode(buf, pixel_format=TJPF_BGR)

def bench(fn, n=200):
    ts=[]
    for _ in range(n):
        t0=time.perf_counter()
        fn()
        t1=time.perf_counter()
        ts.append((t1-t0)*1000)
    ts.sort()
    return ts[n//2], ts[int(n*0.95)]

m,p95 = bench(lambda: cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR))
print("cv2.imdecode   median/p95 ms:", m, p95)

m,p95 = bench(lambda: jpeg.decode(buf, pixel_format=TJPF_BGR))
print("turbojpeg      median/p95 ms:", m, p95)