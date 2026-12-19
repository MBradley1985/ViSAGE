# Testing each mode

ViSAGE is used in three modes, fed by one pipeline:

- **Normal mode:** ViSAGE on one machine, in a browser.
- **HPC mode:** ViSAGE inside a Slurm job, or opened on a cluster, where its HPC start page comes first.
- **Script mode:** `visage-hpc.sh` on a login node, which writes and submits Slurm jobs without a display.
- **The pipeline:** merger trees → SAGE26 → LightSAGE → photometry → ViSAGE.

Each mode has an automated end-to-end test and a short checklist to run by hand.
The automated tests are opt-in, because they start ViSAGE, a browser, SAGE26 or a Python environment.
Run them before a push or a release:

```bash
VISAGE_E2E=1 pytest tests/test_mode_normal.py tests/test_mode_hpc.py tests/test_mode_script.py
VISAGE_PIPELINE=1 pytest tests/test_pipeline.py
```

The browser tests need Playwright's Chromium (`pip install playwright && playwright install chromium`) and use port 8799.
The HPC and script tests run against a stand-in Slurm (`tests/fake_slurm.py`), so they need no cluster.

## Normal mode

**Automated** (`tests/test_mode_normal.py`). The test opens a small real run (micro-Uchuu, or `VISAGE_E2E_PAR`) in Chromium and checks that:

- the run loads and its galaxies are drawn;
- moving the snapshot slider changes the picture;
- colouring galaxies by sSFR changes the picture;
- Take Screenshot saves an image with its provenance note;
- quitting leaves no processes behind.

**By hand**

- [ ] `visage` opens the start page; Load a previous model opens a run.
- [ ] Turn, zoom and fly (WASD) keep up; the frame stays sharp while moving.
- [ ] Every snapshot plays through (Play), with no stalls once preloaded.
- [ ] Select a galaxy: the card shows its properties; Go and Isolate work.
- [ ] HD on the selected galaxy builds and leaves cleanly (Esc).
- [ ] A plot (Plotting) and a screenshot save, each with its provenance note.
- [ ] Quit: `ps aux | grep visage` shows nothing left.

## HPC mode

**Automated** (`tests/test_mode_hpc.py`). The test checks that:

- inside a Slurm job (`SLURM_JOB_ID`, `SLURM_MEM_PER_NODE`), ViSAGE knows it is on a compute node and caps its memory at 85% of the job;
- outside a job, the cap is the 4 GB default;
- ViSAGE's start page, opened where Slurm is, shows the HPC page first, with the cluster's partitions and account;
- Prepare a run → Submit sends two valid job scripts: `visage --index`, then `visage --prepare` after it;
- the page leads on to the normal start page and back.

**By hand**, on the cluster (OzSTAR), in one short interactive session (no batch jobs):

- [ ] `git pull` in the ViSAGE checkout.
- [ ] `sinteractive --time=0:30:00 --cpus-per-task=4 --mem=16G` (4 cores, 16 GB, 30 minutes).
- [ ] On the node, load ViSAGE's environment (`module load python/3.13.1`, then `source <venv>/bin/activate`) and start the start page: `python -m visage --port 8765 --no-browser`.
- [ ] On your own computer, open a tunnel to the node (the login node you ssh to, and the node from `hostname` there), then go to `http://localhost:8765`:
  `ssh -N -L 8765:localhost:8765 -J USER@LOGIN_NODE USER@NODE`
- [ ] The HPC page comes first and shows the cluster, its partitions and your account.
- [ ] Prepare a run → choose a run → the review shows the job; View a script; then Back (don't submit).
- [ ] Normal start page → Load a prepared run: it opens and its snapshots load by reading only.
- [ ] Quit ViSAGE, then `exit` the session; `seff <jobid>` afterwards.

## Script mode

**Automated** (`tests/test_mode_script.py`). The test checks that:

- `visage-hpc.sh install` makes a working environment, with ViSAGE installed editable;
- answering its questions prepares a run and makes a lightcone, both submitted;
- every job script it writes is valid shell and runs ViSAGE from that environment, with the account and partition set;
- the cone's stages are chained, each after the one before (`afterok`);
- `visage-hpc.sh watch` lists the jobs and their states.

**By hand**, on the login node (nothing needs submitting):

- [ ] `./visage-hpc.sh` the first time: it asks where things are and keeps the answers.
- [ ] The status lines show ViSAGE, SAGE26, LightSAGE, the account and the partitions.
- [ ] Each task as far as its review, then View a script and Back: run SAGE26, lightcone, validation report, open ViSAGE, prepare a run.
- [ ] `./visage-hpc.sh watch` lists earlier jobs and the tunnel command for a running viewer.
- [ ] When a real job is needed, submit only after its review, and check `seff <jobid>` afterwards.

## The pipeline

**Automated** (`tests/test_pipeline.py`), on the small Gadget4 trees in `SAGE26/input/gadget4_smoke`. The test runs:

- SAGE26 on 2 MPI ranks;
- the LightSAGE KD-tree and cone;
- SDSS photometry.

It then checks that:

- the provenance of every stage agrees (trees, snapshot list, box and cone);
- the numbers (the stellar mass function, counts, n(z), median magnitudes) match the stored reference exactly;
- `visage --prepare` writes a galaxy cache identical to SAGE26's files, and stored crowding identical to what loading would work out;
- the validation report of the box and cone is written.

After an intended model change, rerun with `VISAGE_PIPELINE_UPDATE=1`.
Check what changed before committing the new reference.

**By hand**, for a real run:

- [ ] SAGE26 with MPI (`mpirun -np 4 ./sage run.par`), into a fresh output folder.
- [ ] `visage --prepare --par run.par`: the summary line shows the cores busy.
- [ ] On a cluster, the prepare job's report (`seff <jobid>`) shows no under-used resource: CPU 75% or more, memory requested about 1.25 times the peak, time about 60% used (the OzSTAR guide).
- [ ] Open the run: the info panel's pipeline manifest lists every stage, with no warnings.
- [ ] Make a cone and its photometry; `visage --validate` writes the report.
- [ ] Screenshots and exports carry the manifest.
