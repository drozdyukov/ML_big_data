"""Sample aggregate resident memory, including Spark's JVM."""

import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

start = time.monotonic()
peak = 0
with subprocess.Popen([sys.executable, sys.argv[1]]) as job:
    parent = psutil.Process(job.pid)
    while job.poll() is None:
        rss = 0
        for proc in [parent] + parent.children(recursive=True):
            try:
                rss += proc.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        peak = max(peak, rss)
        time.sleep(0.2)
    if job.returncode:
        sys.exit(job.returncode)
Path("reports/" + Path(sys.argv[1]).stem + "_resources.json").write_text(
    json.dumps(
        dict(
            peak_rss_mb=round(peak / 1e6), elapsed_s=round(time.monotonic() - start, 2)
        )
    )
)
