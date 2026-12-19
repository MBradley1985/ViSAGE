"""The HPC start page answers visage-hpc.sh's questions from the page."""

from __future__ import annotations

from visage.hpc import web


class _Page:
    """Answers each question with the next of `answers`; keeps what was
    asked."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.asked = []
        self.said = []

    def ask(self, text, options, default):
        self.asked.append((text, options, default))
        got = self.answers.pop(0)
        return default if got is None else got

    def say(self, text="", kind="out"):
        self.said.append(text)


def test_questions_become_buttons_or_a_box():
    page = _Page([None, "12", "Yes", "No", "b.par", "view a script"])
    ui = web._WebUI(page)
    assert ui.ask("Cores", "16") == "16"  # Enter keeps the default
    assert ui.number("Memory (GB)", 64) == 12
    assert ui.yes("MPI?", False) is True
    assert ui.yes("Compress?", True) is False
    assert ui.choose("Run", ["a.par", "b.par"], 1) == 2
    # The review's letter prompt: buttons, answered by letter.
    got = ui.ask("[s]ubmit  [v]iew a script  [e]dit resources  [b]ack", "s")
    assert got == "v"
    assert page.asked[-1][1] == [
        "submit",
        "view a script",
        "edit resources",
        "back",
    ]
    assert page.asked[2] == ("MPI?", ["Yes", "No"], "No")


def test_a_task_runs_the_terminal_code(tmp_path, monkeypatch):
    """The page drives the same task code: preparing a run reaches the
    review of the same job, and Back submits nothing."""
    from visage.hpc import cluster as cl
    from visage.hpc import tasks as tk
    from visage.hpc import terminal as term

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    par = tmp_path / "run.par"
    par.write_text("OutputDir .\n")
    s = tk.Settings(jobs_dir=str(tmp_path / "jobs"), runs=[str(par)])
    page = _Page([None, None, "back"])
    got = term.do_index(web._WebUI(page), s, cl.Cluster())
    assert got is None
    assert any("prepare" in line for line in page.said)
    assert not (tmp_path / "jobs").exists()


def test_page_only_with_slurm_or_asked(monkeypatch):
    monkeypatch.setenv("VISAGE_HPC_PAGE", "1")
    assert web.wanted()
    monkeypatch.delenv("VISAGE_HPC_PAGE")
    from visage.hpc import cluster as cl

    monkeypatch.setattr(cl, "_run", lambda cmd: "")  # no sinfo
    assert not web.wanted()
    monkeypatch.setattr(cl, "_run", lambda cmd: "slurm 24.05.1")
    assert web.wanted()
