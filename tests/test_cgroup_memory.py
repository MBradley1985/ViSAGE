"""A Slurm job's memory limit and the memory it holds, read where Slurm
sets them (cgroup v1 and v2), so ViSAGE counts what the job is killed for."""

from visage import system


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_cgroup_v2_slurm_job(tmp_path):
    root = tmp_path / "cg"
    job = root / "system.slice/slurmstepd.scope/job_123"
    step = job / "step_batch/user/task_0"
    _write(job / "memory.max", str(64 * 1024**3))
    _write(step / "memory.max", "max")
    _write(job / "memory.stat", "anon 1000\nfile 999999\nshmem 200\n")
    _write(step / "memory.stat", "anon 10\nshmem 0\n")
    dirs = system._cgroup_dirs(
        "0::/system.slice/slurmstepd.scope/job_123/step_batch/user/task_0\n",
        root,
    )
    assert dirs[0] == step and job in dirs and dirs[-1] == root
    assert system._cgroup_limit_dir(dirs) == (64 * 1024**3, job)
    # Process and shared memory where the limit is set; not the file cache.
    assert system.cgroup_memory_in_use(dirs) == 1200


def test_cgroup_v1_slurm_job(tmp_path):
    root = tmp_path / "cg"
    job = root / "memory/slurm/uid_1/job_9"
    step = job / "step_batch"
    _write(job / "memory.limit_in_bytes", str(16 * 1024**3))
    _write(step / "memory.limit_in_bytes", str(1 << 62))  # none
    _write(
        job / "memory.stat",
        "rss 5\ntotal_rss 3000\ntotal_shmem 400\ncache 7\n",
    )
    text = (
        "12:pids:/slurm/uid_1/job_9\n4:memory:/slurm/uid_1/job_9/step_batch\n"
    )
    dirs = system._cgroup_dirs(text, root)
    assert dirs[0] == step
    assert system._cgroup_limit_dir(dirs) == (16 * 1024**3, job)
    assert system.cgroup_memory_in_use(dirs) == 3400


def test_no_cgroup_memory(tmp_path):
    dirs = system._cgroup_dirs("", tmp_path / "none")
    assert system._cgroup_limit_dir(dirs) == (None, None)
    assert system.cgroup_memory_in_use(dirs) is None


def test_a_job_counts_its_cgroup(monkeypatch):
    """In a job, the cgroup's count (what Slurm kills by), without walking
    the node's processes; without one readable, the processes' own."""
    from visage.utils import budget

    monkeypatch.setattr(budget, "in_slurm_job", lambda: True)
    monkeypatch.setattr(system, "cgroup_memory_in_use", lambda: 10 * 1024**4)
    assert budget.used_bytes() == 10 * 1024**4
    monkeypatch.setattr(system, "cgroup_memory_in_use", lambda: 0)
    assert budget.used_bytes() > 1  # its processes' own memory


def test_process_memory_is_what_the_system_counts():
    """On macOS a process's memory is its physical footprint (freed pages
    the allocator keeps for reuse don't count); elsewhere its resident
    size."""
    import sys

    import numpy as np
    import psutil

    from visage.utils import budget

    me = psutil.Process()
    kept = [np.ones(1_000_000) for _ in range(50)]
    del kept[:45]  # ~360 MB freed, often kept resident by the allocator
    got = budget.process_bytes(me)
    rss = me.memory_info().rss
    assert got > 0
    if sys.platform == "darwin":
        assert got <= rss * 1.05
    else:
        assert abs(got - rss) < 64 * 2**20
