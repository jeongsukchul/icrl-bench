import sys,time
from matched_report import *
from e40_stream import main
for s in map(int,sys.argv[1:]):
    for _ in range(120):
        guard()
        if all(raw(E,s,'Fork',sp).with_suffix('.sha').exists() for sp in SPLITS):break
        time.sleep(5)
    d=D/f's{s}/entries.json'
    jobs=json.loads(d.read_text()) if d.exists() else seed_data(s)
    main(lambda:jobs)
