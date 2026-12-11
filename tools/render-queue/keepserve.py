"""Keep `rq.py serve` running whenever a request waits (the renderer thread runs this as a daemon).

2026-12-11: the queue's longest wait of the day, 18.5 min (#410, 2026-12-09), came from the watcher lapsing for
18 min: a Monitor watcher expires every 30 min and is re-armed by hand, and the renderer thread is often inside a
long wait of its own at that moment. Starting serve is not a job for anything that expires, so this process only
does that, and nothing else. Run it once with `nohup python3 -u keepserve.py >> keepserve.log 2>&1 &`; a second
copy exits at once. It starts serve after a request has waited 15 s with no serve running, at most once a minute,
and writes a line when it does.
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, "/mnt/project-files/render-queue")
import rq  # noqa: E402


def running(pattern):
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


def main():
    mine = subprocess.run(["pgrep", "-f", "^python3 .*keepserve\\.py"], capture_output=True, text=True).stdout.split()
    if len([p for p in mine if p != str(os.getpid())]) > 0:
        print("keepserve: already running", flush=True)
        return
    print("keepserve: started", flush=True)
    since, cool = None, 0
    while True:
        try:
            waiting = any(r["state"].split()[0] == "pending" for r in rq.load()["requests"])
            if waiting and not running("rq.py serve"):
                since = since or time.time()
                if time.time() - since > 15 and time.time() > cool:
                    log = open(f"/tmp/rq-work/serve-n{int(time.time())}.log", "w")
                    subprocess.Popen(["python3", "rq.py", "serve"], cwd="/mnt/project-files/render-queue",
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    cool = time.time() + 60
                    print(time.strftime("%FT%TZ", time.gmtime()), "keepserve: started serve for a waiting request",
                          flush=True)
            else:
                since = None
        except Exception as e:  # the mount can stall; try again
            print("keepserve: error", repr(e)[:120], flush=True)
        time.sleep(10)


main()
