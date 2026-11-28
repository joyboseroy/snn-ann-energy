"""Run a list of training jobs on two workers; finished jobs are skipped.
Usage: python runjobs.py jobs.txt workers"""
import os, subprocess, sys, concurrent.futures as cf, time
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
jobs = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]

def run(i_job):
    i, job = i_job
    log = os.path.join(HERE, "logs", f"{os.path.basename(sys.argv[1])}_{i:03d}.log")
    if os.path.exists(log + ".done"):
        return
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "gru4.py")] + job.split(),
                           stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    open(log + (".done" if r.returncode == 0 else ".failed"), "w").write(job)
    print(i, r.returncode, job, flush=True)

with cf.ThreadPoolExecutor(int(sys.argv[2])) as ex:
    list(ex.map(run, enumerate(jobs)))
print("queue finished", flush=True)
