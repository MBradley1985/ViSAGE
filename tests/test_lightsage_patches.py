"""ViSAGE's fixes to the LightSAGE tools ship as patches, applied for the
build and taken out again (visage/wizard/controller.py)."""

from __future__ import annotations

import shutil
import subprocess

import pytest


def test_patches_ship_and_build_script_applies_then_removes_them():
    from visage.wizard import controller as c

    patches = sorted(c._LC_PATCH_DIR.glob("*.patch"))
    names = [p.name for p in patches]
    assert "0001-rotate-spins-with-box-tiling.patch" in names
    assert "0002-sort-iterator-for-new-libcxx.patch" in names
    assert "0003-rotate-disc-spins-with-box-tiling.patch" in names
    for p in patches:
        text = p.read_text()
        assert text.startswith("diff --git a/") and "\n+" in text

    script = c._LC_BUILD_SCRIPT_TEMPLATE.format(
        lc_dir="/tmp/lightsage", patch_dir="/tmp/patches"
    )
    assert 'PATCH_DIR="/tmp/patches"' in script
    # Applied before cmake, always removed on exit (even if the build fails).
    assert script.index('git apply "$P"') < script.index("cmake -B bin")
    assert "trap unpatch EXIT" in script
    assert "git apply -R" in script


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_build_script_is_valid_bash(tmp_path):
    from visage.wizard import controller as c

    path = tmp_path / "build.sh"
    path.write_text(
        c._LC_BUILD_SCRIPT_TEMPLATE.format(lc_dir="/x", patch_dir="/y")
    )
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_an_upstream_checkout_moves_to_the_fork(tmp_path):
    """ViSAGE clones its LightSAGE fork; a checkout of upstream itself is
    pointed at the fork when it is next updated, upstream kept as a remote,
    and nothing else is touched."""
    import asyncio
    from types import SimpleNamespace

    from visage.wizard import controller as c

    assert c._LIGHTSAGE_REPO.endswith("/MBradley1985/LightSAGE")

    def git(*a, cwd):
        return subprocess.run(
            ["git", *a], cwd=cwd, capture_output=True, text=True
        ).stdout.strip()

    lc = tmp_path / "LightSAGE"
    lc.mkdir()
    git("init", "-q", cwd=lc)
    git("remote", "add", "origin", c._LIGHTSAGE_UPSTREAM + ".git", cwd=lc)
    other = tmp_path / "SAGE26"
    other.mkdir()
    git("init", "-q", cwd=other)
    git("remote", "add", "origin", c._LIGHTSAGE_UPSTREAM, cwd=other)

    async def capture(args, cwd):
        p = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True
        )
        return p.returncode, p.stdout

    said = []
    wiz = SimpleNamespace(
        _lc_dir=lc, _git_capture=capture, _emit=lambda m, k: said.append(m)
    )
    follow = c.WizardController._lc_follow_fork
    asyncio.run(follow(wiz, other))  # not the LightSAGE checkout
    assert (
        git("remote", "get-url", "origin", cwd=other) == c._LIGHTSAGE_UPSTREAM
    )
    asyncio.run(follow(wiz, lc))
    assert git("remote", "get-url", "origin", cwd=lc) == c._LIGHTSAGE_REPO
    assert (
        git("remote", "get-url", "upstream", cwd=lc) == c._LIGHTSAGE_UPSTREAM
    )
    assert said and "fork" in said[0]
    said.clear()
    asyncio.run(follow(wiz, lc))  # already the fork: nothing more
    assert not said


def test_a_lightsage_before_the_fork_release_is_refused(tmp_path):
    """A cone needs the fork at _LIGHTSAGE_MIN_TAG or later (SAGE26's light,
    any snapshots); upstream or an older fork is refused before it runs."""
    from visage.wizard import controller as c

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, capture_output=True)

    assert c.lightsage_too_old(tmp_path) == ""  # not a checkout: can't tell
    git("init", "-q")
    git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "upstream",
    )
    why = c.lightsage_too_old(tmp_path, "Update it.")
    assert c._LIGHTSAGE_MIN_TAG in why and why.endswith("Update it.")
    git("tag", c._LIGHTSAGE_MIN_TAG)
    git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "later",
    )
    assert c.lightsage_too_old(tmp_path) == ""
