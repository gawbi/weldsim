"""명령을 실행하면서 시스템 전체 RAM·스왑·VRAM 최대 사용량을 잰다 (TASKS.md 메모리 기록용).

    python3 scripts/memlog.py ~/isaacsim62_env/bin/python -m weldsim.isaac.run_isaac ...
"""

import subprocess
import sys
import time


def usage_mib() -> dict:
    m = {k: int(v.split()[0]) // 1024 for k, v in
         (line.split(":") for line in open("/proc/meminfo")) if v.split()}
    vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.split()
    return {"RAM": m["MemTotal"] - m["MemAvailable"], "스왑": m["SwapTotal"] - m["SwapFree"],
            "VRAM": int(vram[0]) if vram else 0}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    start = peak = usage_mib()
    t0 = time.time()
    proc = subprocess.Popen(sys.argv[1:])
    while True:
        try:
            if proc.poll() is not None:
                break
            now = usage_mib()
            peak = {k: max(peak[k], now[k]) for k in peak}
            time.sleep(1)
        except KeyboardInterrupt:      # Ctrl-C 는 자식에게도 간다 — 끝날 때까지 기다렸다 결과를 찍는다
            pass
    print(f"\n[메모리] 종료코드 {proc.returncode}, {time.time() - t0:.0f}초")
    for k in peak:
        print(f"[메모리] {k}: 시작 {start[k]} MiB → 최대 {peak[k]} MiB (증가 {peak[k] - start[k]} MiB)")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
