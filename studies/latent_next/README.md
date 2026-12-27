# E19·E20 · How public history is used in DarkPoint

Approved research design · Detailed pre-run registration · Result index

E19 recovers the goal from the Student's episode-start representation. E20 compares which estimator the frozen Goal Teacher's one code per episode is drawn from. The policies of the two experiments differ. The Teacher, Student and estimator weights were all frozen.

## Environment and preservation scope

The models, environments and data as of the runs are in the existing local repository. The Python path that connects to the original evaluator is set up in device.sh. In a checkout that copied only the source, raw data and checkpoints must be linked separately. The original environment has NumPy, JAX, MJX and CRAX, and NumPy is used when only redoing the analysis.

- config_next.py holds the two evaluation seeds, the per-split streams and the artifact locations. worlds.py checks the original layouts on CPU and then saves layouts and initial keys. Re-verification preserves and uses the existing checks/worlds.json and files.
- overlap.py excludes hazard zones and compares only goal coordinates. It also checks the saved training tasks of the DP Teacher. It is not to be interpreted as an exhaustive check of all online transitions of all past Students.
- representation.py returns the 20 episode-start tensors on the original path of the existing E10. The correct answer is computed after policy execution completes. It confirms an exact match with the reward, cost and length of the E10 development rollouts.
- discovery.py replays the development tasks of E18 and computes the three paths of frozen G, F and the variance control. It compares the actual actions and public history of each branch up to episode 5 and checks that the first two candidates of episode 6 match. Not-found status and sample variance are computed without future observations or the correct answer.
- start.sh starts the specified job. device.sh checks the processes and usage of the V100 and the project's two device locks and job lock. pending.py assigns E20 43–46 individually to free devices only once the replay check has finished. It does not run in order to overwrite completion files. Job logs and exit codes are saved in logs of the result directory.

## Re-verification on CPU

Run in the order below from the project root. The original rollouts are not rerun. Each analysis is a command that rebuilds the local CSV of that experiment. Use f1 as the environment's Python.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B studies/latent_next/test_next.py
python -B studies/latent_next/probe.py
python -B studies/latent_next/verify_probe.py
python -B studies/latent_next/recheck_z.py
python -B studies/latent_next/gate_eval.py
python -B studies/latent_next/verify_gate.py
~~~

verify_probe.py re-solves the weighted least squares with an augmented matrix and confirms the 72 goal errors. Direct z error only reads the same recorded rows after the fact. verify_gate.py confirms all episodes and cumulative metrics by per-task late-path indexing, and reconstructs the same-seed·task bootstrap with explicit sample indices. test_next.py checks the per-episode independent budget, regression weights, time ordering, treatment interaction and verdict rules with synthetic inputs.

## Reporting and communication

report_next.py reads the verified data and updates the result documents and ready.json. local_runs.py logs only to local W&B with the project's publish client. Return and Cost in E19 W&B are the original rollouts shared by the six probes. RandomRate of E20 is the expectation of a same-rate conditional assignment. W&B usage

finish.py does not assign evaluation/training. After completion, it chains statistics computation, verification, Fable review, document generation, local W&B logging and result notification to the existing chat. notify_once.py checks the user-specified current thread against the existing ledger and processes only reports marked Verification complete. When only re-verifying, use just the CPU commands above.
