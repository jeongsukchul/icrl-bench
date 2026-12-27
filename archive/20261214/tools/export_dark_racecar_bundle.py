"""Export a checked Dark F1TENTH history policy and its measurement contract."""
import argparse
import json
from pathlib import Path

from flax.serialization import to_bytes

from icrl_bench.artifacts import atomic,durable_bytes,restored,sha
from icrl_bench.deployment import dark_racecar_io as io


def export(teacher,study,method,out):
    tcfg=json.loads((teacher/"config.json").read_text())
    fit=json.loads((teacher/"fit.json").read_text())
    cfg=json.loads((study/"config.json").read_text())
    afit=json.loads((study/method/"fit.json").read_text())
    target=study/method/"model.msgpack"
    if tcfg["task"]!="darkracecar" or cfg["task"]!="darkracecar":
        raise ValueError("Use the F1TENTH navigation study")
    if cfg.get("episodes",1)!=1 or cfg["horizon"]!=tcfg["horizon"]:
        raise ValueError("Deployment bundles require a continuous mission and its trained observation clock")
    default_limits = dict(speed_max=io.SPEED_LIMIT, steer_max=io.STEER_LIMIT)
    limits = tcfg.get("command_limits", default_limits)
    if cfg.get("command_limits", default_limits) != limits:
        raise ValueError("The history policy and Teacher use different command ranges")
    if sha(teacher/"policy.msgpack")!=fit["policy_sha256"] or cfg["teacher_sha256"]!=fit["policy_sha256"]:
        raise RuntimeError("Frozen Teacher changed")
    if sha(target)!=afit["sha256"] or not afit["completed"]:
        raise RuntimeError("History model is incomplete or changed")
    out.mkdir(parents=True,exist_ok=True)
    durable_bytes(out/"history_policy.msgpack",target.read_bytes())
    files={"history_policy.msgpack":sha(out/"history_policy.msgpack")}
    if method!="asteroid":
        actor={"actor":restored(teacher/"policy.msgpack")["actor"]}
        durable_bytes(out/"teacher_actor.msgpack",to_bytes(actor))
        files["teacher_actor.msgpack"]=sha(out/"teacher_actor.msgpack")
    contract=dict(contract_version=1,task="darkracecar",method=method,episodes=1,horizon=tcfg["horizon"],
                  hold=cfg["hold"],nfe=cfg["nfe"],stochastic=True,
                  teacher_settings=tcfg["settings"],budget_scale=tcfg["budget_scale"],
                  history=dict(width=64,heads=8,layers=4,tstep_width=64,ff_width=256),
                  control_interval_seconds=.1,physical_command_order=["steering_radians","desired_speed_m_per_s"],
                  arena_half_size_m=io.ARENA_HALF_SIZE,command_speed_max_mps=limits["speed_max"],
                  steering_limit_radians=limits["steer_max"],
                  wheel_speed_sensor=tcfg.get("wheel_speed","mean"),
                  observation=["world_x/3","world_y/3","cos_heading","sin_heading",
                               "body_vx/1.5","body_vy/1.5","gyro_z/3",
                               tcfg.get("wheel_speed","mean")+"_wheel_speed*0.0434/1.5"],
                  feedback=["executed_steering","executed_speed","reward","cost","ended"],
                  reward_cost_source="external virtual-zone evaluator over completed 0.1s decision",
                  teacher_sha256=fit["policy_sha256"],sha256=files)
    atomic(out/"contract.json",contract)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher",type=Path,required=True)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--method",choices=("nominal","gaussian","fm","asteroid"),required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    export(args.teacher,args.study,args.method,args.output)


if __name__=="__main__":
    main()
