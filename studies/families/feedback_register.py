from feedback_spec import *
import shutil

if __name__=='__main__':
    for i,e in ENV.items():
        folder=out(i)
        folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'registered.md').exists():
            shutil.copyfile(SPEC,folder/'registered.md')
        assert digest(SPEC)==digest(folder/'registered.md')
        write(folder/'expected.json',methods=METHODS,seeds=SEEDS,baseline='AdaptFM',
              comparison_suite=f'Estimate-E{i}',expected_runs=72,fresh=36,
              eval_seed=eval_seed(e),attempt=1,source=PARENTS[i],
              shared={str(s):digest(modeldir(PARENTS[i],s)/'shared2000.msgpack') for s in SEEDS},
              trigger='36 fresh arrays, 72 paired references, 18 trained branches and Fable check',
              primary='EstFM - AdaptFM',template='verdict, ID and OOD, per-episode curves, sensitivity, paired deltas, training and local W&B')
