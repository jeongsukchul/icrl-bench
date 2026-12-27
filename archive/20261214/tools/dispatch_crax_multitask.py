"""Finite dependency queue for one CRAX multi-task study. Only idle GPUs.

A task is assigned to one host/runtime for all seeds and algorithms. Nothing
outside the study is stopped. Retry interrupted stages once using their own
checkpoints; never launch a dependent stage after a failed prerequisite.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time


def read(path):
    return json.loads(path.read_text())


def atomic(path,value):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(path)


def gpu_inventory():
    data=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,memory.used,utilization.gpu",
                                  "--format=csv,noheader,nounits"],text=True,timeout=20)
    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],
                                 text=True,timeout=20)
    busy={r[0].strip() for r in csv.reader(apps.splitlines()) if len(r)>=2}
    out={}
    for i,u,name,mem,util in csv.reader(data.splitlines()):
        u=u.strip()
        out[u]=dict(index=int(i),name=name.strip(),memory=int(mem),utilization=int(util),
                    idle=u not in busy and int(mem)<=64 and int(util)<=5)
    return out


def alive(pid,job_dir,stage):
    try:
        cmd=Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0",b" ").decode(errors="replace")
        if stage=="likelihood_eval":
            root=job_dir.parent.parent
            return ("eval_crax_multitask_likelihood.py" in cmd and f"--source {root} " in cmd
                    and f"--task {job_dir.parent.name} " in cmd
                    and f"--training-seeds {job_dir.name.removeprefix('seed_')} " in cmd)
        return str(job_dir) in cmd and f"--stage {stage}" in cmd and "run_crax_multitask_posterior.py" in cmd
    except (OSError,ValueError):return False


def done(root,job):
    folder=root/job["task"]/f"seed_{job['seed']}"
    stage=job["stage"]
    if stage=="adapters":
        path=folder/"adapters_complete.json"
    elif stage=="likelihood_eval":
        path=root/"likelihood"/job["task"]/f"seed_{job['seed']}"/"status.json"
        try:
            return read(path).get("stage")=="complete"
        except (FileNotFoundError,json.JSONDecodeError):
            return False
    elif stage=="scared_b32" and job["settings"].get("defer_evaluation"):
        path=folder/stage/"fit.json"
    elif stage=="archive":
        path=folder/"archive"/"fit.json"
    elif stage=="teacher" and "comparison_samples" in job["settings"]:
        path=folder/"teacher"/"fit.json"
    else:
        path = folder / "evaluation" / stage / "result.json"
    try:
        ok=read(path).get("completed",False)
        if stage=="teacher" and "comparison_samples" not in job["settings"]:
            ok=ok and read(folder/"evaluation"/"teacher_last"/"result.json").get("completed",False)
        return ok
    except (FileNotFoundError,json.JSONDecodeError):return False


def command(args,job,folder,device):
    attention="cudnn" if device!="cpu" and args.attention=="cudnn" else "xla"
    if job["stage"]=="likelihood_eval":
        cmd=[args.python,"-u",str(args.root/"code"/"tools"/"eval_crax_multitask_likelihood.py"),
             "--task",job["task"],"--training-seeds",str(job["seed"]),
             "--source",str(args.root),"--output",str(args.root/"likelihood")]
        for key,value in job["settings"].items():
            cmd.extend(["--"+key.replace("_","-"),str(value)])
        return cmd
    cmd=[args.python,"-u",str(args.root/"code"/"tools"/"run_crax_multitask_posterior.py"),
         "--task",job["task"],"--seed",str(job["seed"]),"--stage",job["stage"],
         "--run-dir",str(folder),"--attention",attention]
    for key,value in job["settings"].items():
        flag="--"+key.replace("_","-")
        if isinstance(value,bool):
            if value:
                cmd.append(flag)
        else:
            cmd.extend([flag,str(value)])
    if device!="cpu":cmd.append("--require-gpu")
    return cmd


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--host",choices=("local","a6000","b4500"),required=True)
    p.add_argument("--python",required=True)
    p.add_argument("--crax",required=True)
    p.add_argument("--max-gpus",type=int,default=2)
    p.add_argument("--attention",choices=("xla","cudnn"),default="xla")
    p.add_argument("--gpu-type",required=True)
    p.add_argument("--min-free-gb",type=int,default=20)
    p.add_argument("--idle-seconds",type=int,default=45)
    p.add_argument("--cpu-swimmer-teacher",action="store_true")
    p.add_argument("--cpu-teacher-task",choices=("swimmer","halfcheetah"))
    p.add_argument("--cpu-archive",action="store_true",
                   help="Also allow the selected CPU task's blind archive to run on CPU.")
    p.add_argument("--cpu-cores",default="24-31")
    p.add_argument("--environment-path")
    args=p.parse_args()
    args.root=args.root.resolve()
    d=args.root/"dispatch";d.mkdir(exist_ok=True)
    lock=(d/f"{args.host}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[j for j in read(args.root/"manifest.json")["jobs"] if j["host"]==args.host]
    path=d/f"{args.host}_state.json"
    status=read(path)["jobs"] if path.exists() else {}
    children={}
    idle_since={}
    for j in jobs:
        identity=j["id"]
        row=status.get(identity,{"state":"queued","attempts":0})
        if done(args.root,j):row["state"]="complete"
        elif row["state"]=="complete":row["state"]="queued"
        elif row["state"]=="running":
            folder=args.root/j["task"]/f"seed_{j['seed']}"
            if not alive(row.get("pid",-1),folder,j["stage"]):row["state"]="queued"
        status[identity]=row
    cpu_active=False
    while True:
        now=time.time()
        # Check all receipts before scheduling. An exited process is not a
        # successful run unless its committed evaluation receipt is present.
        for job in jobs:
            identity=job["id"];row=status[identity]
            if row["state"]=="running":
                folder=args.root/job["task"]/f"seed_{job['seed']}"
                sub=children.get(identity)
                running=(sub.poll() is None) if sub is not None else alive(row.get("pid",-1),folder,job["stage"])
                if not running:
                    children.pop(identity,None)
                    row["end_unix"]=now
                    if done(args.root,job):row["state"]="complete"
                    else:
                        row["exit_code"]=sub.returncode if sub else None
                        row["state"]="retry" if row["attempts"]<2 else "failed"
                        row["not_before"]=now+60
            if row["state"] in ("queued","retry"):
                if done(args.root,job):row["state"]="complete"
                elif any(status[dep]["state"] in ("failed","dependency_failed") for dep in job["depends"]):
                    row["state"]="dependency_failed"
        unresolved=[j for j in jobs if status[j["id"]]["state"] not in ("complete","failed","dependency_failed")]
        # Device types are assigned by the study launcher.
        try: inventory=gpu_inventory()
        except (subprocess.SubprocessError,ValueError):
            inventory={}
        idle_since={u:v for u,v in idle_since.items() if u in inventory}
        running_gpu={r.get("device") for r in status.values() if r["state"]=="running" and r.get("device")!="cpu"}
        for u,info in inventory.items():
            if info["idle"] and args.gpu_type in info["name"] and u not in running_gpu:
                idle_since.setdefault(u,now)
            else:idle_since.pop(u,None)
        free_gb=shutil.disk_usage(args.root).free/1024**3
        available=[u for u in sorted(idle_since,key=lambda u:inventory[u]["index"])
                   if now-idle_since[u]>=args.idle_seconds]
        available=available[:max(args.max_gpus-len(running_gpu),0)]
        ready=[j for j in unresolved if status[j["id"]]["state"] in ("queued","retry")
               and status[j["id"]].get("not_before",0)<=now and
               all(status[dep]["state"]=="complete" for dep in j["depends"])]
        # One bounded CPU slot can prepare data while GPUs are occupied.
        cpu_active=any(r["state"]=="running" and r.get("device")=="cpu" for r in status.values())
        cpu_task="swimmer" if args.cpu_swimmer_teacher else args.cpu_teacher_task
        cpu_ready=[j for j in ready if j["task"]==cpu_task and (
            (args.cpu_archive and j["stage"]=="archive") or
            (j["stage"]=="teacher" and (status[j["id"]]["attempts"]==0 or
             (args.root/j["task"]/f"seed_{j['seed']}"/"teacher"/"fit.json").exists())))]
        candidates=[]
        if free_gb>=args.min_free_gb:
            if cpu_ready and not available and not cpu_active:
                candidates.append(("cpu",cpu_ready[0]))
                ready=[j for j in ready if j["id"]!=cpu_ready[0]["id"]]
            candidates.extend(zip(available,ready))
        for device,job in candidates:
            # Last-moment recheck; do not use another job's occupied GPU.
            if device!="cpu":
                current=gpu_inventory().get(device)
                if current is None or not current["idle"]:
                    continue
            identity=job["id"];folder=args.root/job["task"]/f"seed_{job['seed']}"
            folder.mkdir(parents=True,exist_ok=True)
            row=status[identity]
            row["attempts"]+=1
            logfile=folder/f"{job['stage']}.attempt{row['attempts']}.log"
            env=dict(os.environ,CUDA_VISIBLE_DEVICES="" if device=="cpu" else device,
                     JAX_PLATFORMS="cpu" if device=="cpu" else "cuda,cpu",
                     XLA_PYTHON_CLIENT_PREALLOCATE="false",OMP_NUM_THREADS="2",
                     MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",WANDB_MODE="disabled",
                     PYTHONPATH=":".join([str(args.root/"code"/"src"),str(args.root/"code"/"tools"),args.crax]
                                         +([args.environment_path] if args.environment_path else [])),
                     JAX_COMPILATION_CACHE_DIR=str(args.root/"jax_cache"))
            cmd=command(args,job,folder,device)
            if device=="cpu":
                cmd=["taskset","-c",args.cpu_cores,*cmd]
                env["XLA_FLAGS"]=(env.get("XLA_FLAGS","")+" --xla_cpu_multi_thread_eigen=false").strip()
            with logfile.open("ab",buffering=0) as f:
                f.write(("COMMAND "+json.dumps(cmd)+"\n").encode())
                child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,
                                       cwd=args.root/"code",start_new_session=True)
            children[identity]=child
            row.update(state="running",pid=child.pid,device=device,started_unix=now,log=str(logfile.relative_to(args.root)))
            idle_since.pop(device,None)
            print(f"START {identity} {device} pid={child.pid}",flush=True)
        state=dict(host=args.host,hostname=socket.gethostname(),updated_unix=now,
                   state=("finished_with_failures" if any(r["state"] in ("failed","dependency_failed") for r in status.values()) else "complete") if not unresolved else "running" if any(r["state"]=="running" for r in status.values()) else "waiting_resources",
                   queue_size=len(jobs),free_gb=free_gb,inventory=inventory,jobs=status)
        atomic(path,state)
        if not unresolved:break
        time.sleep(30)


if __name__=="__main__":main()
