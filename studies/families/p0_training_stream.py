"""Publish completed training curves locally, separately from the evaluation."""
import time
from p0_spec import REPEAT,guard
from p0_report import entry
from p0_sensitivity import training
from e40_stream import main
if __name__=='__main__':
    assert REPEAT
    done=set()
    for _ in range(140):
        jobs=[]
        for i in (145,146):
            guard(i)
            try:
                for meta,rows in training(i,entry):
                    if meta['id'] not in done:jobs.append((meta,rows))
            except FileNotFoundError:
                continue
        if jobs:
            main(lambda:jobs)
            done.update(meta['id'] for meta,_ in jobs)
        if len(done)==66:break
        time.sleep(10)
    assert len(done)==66
