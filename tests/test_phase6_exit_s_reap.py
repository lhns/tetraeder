"""The Case S driver survives being killed at any moment (advisor, delegated by the owner 2026-11-29; docs/box-driver.md "Stage by stage").
The driver is killed (kill -9 of its own shell, P6_KILL_AT) before a box job's launch, while it runs, after its done line and before its files
are pulled, in `fetch` and in `judged`; each stage is then called again until it ends, and the session must give the verdict of an
uninterrupted one, with one launch per job, one balloon release and the early A/A. The stand-in tools run by default (POSIX userland, no
hardware); the real binaries run when P6_REAP_REAL=1 and TETRAEDER_BIN is built (CI, after the Case S loopback step, whose results dir
P6_REAP_REF is the uninterrupted run compared against). Hardware label: none."""

import json
import os
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
RUNNING = 75

needs_posix = pytest.mark.skipif(
    os.name == "nt" or any(shutil.which(t) is None for t in ("bash", "pgrep", "setsid", "flock")),
    reason="needs bash, pgrep, setsid and flock",
)

FIRST = "gates bulk setup dryrun budget plan linkgate fetch calib predict".split()
SECOND = "judged aalast linkend summary".split()
REAL_STAGES = "gates bulk setup budget plan linkgate fetch calib predict judged aalast linkend summary".split()


def kill_all(lb):
    files = [(f, 0) for f in pathlib.Path(lb).glob("*/pids/*")] + [(f, -1) for f in pathlib.Path(lb).glob("*/jobs/*.done")]
    for f, i in files:  # a launch record is "<epoch> <pid>", the daemons' pid files hold the pid first
        try:
            pid = int(f.read_text().split()[i])
            if pid > 1:
                os.kill(pid, 9)
        except (ValueError, OSError, IndexError):
            pass


def call(env, stage, **extra):
    e = {**os.environ, **env, "STAGES": stage, **extra}
    return subprocess.run(["bash", str(SCRIPTS / "phase6_exit_s.sh")], cwd=ROOT, env=e, capture_output=True, text=True, timeout=1500)


def text(r):
    return (r.stdout + r.stderr)[-3000:]


def frozen(out):
    return (out / "predictions" / "FROZEN.sha256").read_text().split()[0]


def drive(env, stage, kills=(), **extra):
    """One stage: an invocation killed at each point of KILLS in turn (each must be reached), then calls until it ends (75 is running)."""
    for k in kills:
        r = call(env, stage, P6_KILL_AT=k, **extra)
        assert r.returncode == -9, f"{stage}: the kill point {k} was not reached (rc {r.returncode}): " + text(r)
    for _ in range(200):
        r = call(env, stage, **extra)
        if r.returncode != RUNNING:
            break
    assert r.returncode == 0, f"stage {stage}: " + text(r)
    return r


def verdict_facts(out):
    v = json.loads((out / "verdict-s.json").read_text())
    return {"verdict": v["verdict"], "clean": v.get("clean"), "failed": sorted(r["name"] for r in v["rules"] if not r["ok"]),
            "rounds": [r["clean"] for r in v["rounds"]]}


def fake_env(tmp, sub):
    return {"LOOPBACK": "fake", "RESULTS_NAME": "s", "RESULTS_ROOT": str(tmp / sub / "res"), "LB_DIR": str(tmp / sub / "lb"), "LB_SCENARIO": ""}


def fake_session(tmp, sub, kills=None, extra=None):
    env = fake_env(tmp, sub)
    out = tmp / sub / "res" / "s"
    kills = kills or {}
    try:
        for st in FIRST:
            drive(env, st, kills.get(st, ()), **(extra or {}))
        for st in SECOND:
            drive(env, st, kills.get(st, ()), FROZEN_SHA=frozen(out), **(extra or {}))
    finally:
        kill_all(env["LB_DIR"])
    return out, pathlib.Path(env["LB_DIR"])


FETCH_KILLS = ("step:fetch/preflight", "launch:fetch-235b-s", "launched:fetch-235b-s", "jobdone:fetch-235b-s", "launched:modelid-s",
               "jobdone:modelid-s", "jobdone:sc-a-s-r1", "step:fetch/budgets", "step:fetch/merge-budgets")
JUDGED_KILLS = ("launch:judged-s-r1", "launched:judged-s-r1", "jobdone:judged-s-r1", "step:judged/r1-post", "launched:judged-s-r2",
                "step:judged/aa-early", "launched:judged-s-r3")


@needs_posix
def test_killed_mid_fetch_and_mid_judged_gives_the_verdict_of_an_uninterrupted_session(tmp_path):
    ref, _ = fake_session(tmp_path, "ref")
    out, lb = fake_session(tmp_path, "cut", {"fetch": FETCH_KILLS, "judged": JUDGED_KILLS})
    assert verdict_facts(out) == verdict_facts(ref)
    assert verdict_facts(out)["verdict"] == "pass"
    # one balloon release per node, and the balloon back after it (the budget's, then the install's inflate)
    for n in ("a", "b"):
        assert [ln.split()[0] for ln in (lb / n / "balloon.log").read_text().splitlines()] == ["inflate", "release", "inflate"]
    # one model id job, one round job per round, each with one done line, and the early A/A
    assert (lb / "a" / "logs" / "launch-modelid-s.log").read_text().count("P6_MODELID_DONE") == 1
    rounds = sorted(p.name for p in (out / "judged").glob("r[0-9]*"))
    assert rounds == sorted(p.name for p in (ref / "judged").glob("r[0-9]*"))
    for r in rounds:
        assert (lb / "a" / "logs" / f"launch-judged-s-{r}.log").read_text().count("written") == 1, r
        assert (out / "judged" / r / "meta.json").exists() and not (out / "judged" / r / ".pre").exists()
    assert (out / "judged" / "aa-early.txt").exists() and (out / "judged" / "aa-last" / "cluster.json").exists()


@needs_posix
def test_a_call_budget_yields_while_a_round_runs_and_never_starts_a_second_one(tmp_path):
    env = fake_env(tmp_path, "s")
    out = tmp_path / "s" / "res" / "s"
    hold = tmp_path / "hold"
    try:
        for st in FIRST:
            drive(env, st)
        hold.write_text("")
        budget = {"P6_CALL_BUDGET_S": "3", "P6_POLL_S": "1", "LB_HOLD": str(hold), "FROZEN_SHA": frozen(out)}
        for _ in range(3):  # the round is held open on the box: every call answers running at once, and starts nothing more
            r = call(env, "judged", **budget)
            assert r.returncode == RUNNING and "P6_RUNNING" in r.stdout, text(r)
        assert sorted(p.name for p in (out / "judged").glob("r*")) == ["r1"] and not (out / "judged" / "r1" / "meta.json").exists()
        assert len(list((tmp_path / "s" / "lb" / "a" / "jobs").glob("launch-judged-*.done"))) == 1
        hold.unlink()
        drive(env, "judged", **budget)
        for st in SECOND[1:]:
            drive(env, st, **budget)
        assert verdict_facts(out)["verdict"] == "pass"
    finally:
        kill_all(env["LB_DIR"])


@needs_posix
def test_a_job_that_died_on_the_box_is_reported_failed_not_running(tmp_path):
    env = fake_env(tmp_path, "s")
    lb = tmp_path / "s" / "lb"
    try:
        drive(env, "gates")
        drive(env, "bulk")
        drive(env, "setup")
        # a launch record whose process is gone without an exit status (the box was restarted, the job killed)
        pids = lb / "a" / "jobs"
        pids.mkdir(parents=True, exist_ok=True)  # no box job ran on a yet in the stand-in gates, bulk and setup
        (pids / "launch-dead.done").write_text("1.0 999999\n")
        r = subprocess.run(["bash", str(SCRIPTS / "phase6_box.sh"), "job-status", "dead", "", "0"], cwd=ROOT,
                           env={**os.environ, "P6": str(lb / "a"), "P6_LOOPBACK": "1"}, capture_output=True, text=True)
        assert r.stdout.startswith("P6_JOB failed dead"), r.stdout + r.stderr
        r = subprocess.run(["bash", str(SCRIPTS / "phase6_box.sh"), "job-status", "never"], cwd=ROOT,
                           env={**os.environ, "P6": str(lb / "a"), "P6_LOOPBACK": "1"}, capture_output=True, text=True)
        assert r.stdout.startswith("P6_JOB none never")
    finally:
        kill_all(env["LB_DIR"])


# ---- the real binaries (CI) ---------------------------------------------------------------------------------------------------


def real_env(tmp):
    return {"LOOPBACK": "1", "RESULTS_NAME": "reap", "RESULTS_ROOT": str(tmp / "res"), "LB_DIR": str(tmp / "lb"), "THREADS": "2",
            "PROBE_REPEATS": "3", "PLAN_PROBE_REPEATS": "3"}


@pytest.mark.skipif(os.environ.get("P6_REAP_REAL") != "1" or not os.path.exists(os.environ.get("TETRAEDER_BIN", "/nonexistent")),
                    reason="the real binaries: CI sets P6_REAP_REAL=1 and TETRAEDER_BIN")
@needs_posix
def test_real_binaries_killed_mid_fetch_and_mid_judged_give_the_verdict_of_the_uninterrupted_run(tmp_path):
    env = real_env(tmp_path)
    out = tmp_path / "res" / "reap"
    kills = {"fetch": ("launched:modelid-reap", "jobdone:modelid-reap", "step:fetch/merge-budgets"),
             "judged": ("launched:judged-reap-r1", "jobdone:judged-reap-r1", "launched:judged-reap-r2", "step:judged/aa-early",
                        "launched:judged-reap-r3")}
    try:
        for st in REAL_STAGES:
            drive(env, st, kills.get(st, ()))
    finally:
        kill_all(env["LB_DIR"])
    facts = verdict_facts(out)
    assert facts["verdict"] == "no verdict" and facts["clean"] is True and facts["failed"] == [], facts
    lb = pathlib.Path(env["LB_DIR"])
    assert (lb / "a" / "logs" / "launch-modelid-reap.log").read_text().count("P6_MODELID_DONE") == 1
    for r in sorted(p.name for p in (out / "judged").glob("r[0-9]*")):
        assert (lb / "a" / "logs" / f"launch-judged-reap-{r}.log").read_text().count("ROUND_DONE") == 1, r
    assert (out / "judged" / "aa-early.txt").exists()
    ref = os.environ.get("P6_REAP_REF")
    if ref:
        assert facts == verdict_facts(pathlib.Path(ref)), (facts, verdict_facts(pathlib.Path(ref)))


@needs_posix
def test_the_call_budget_counts_from_the_first_step_not_from_the_script_start(tmp_path):
    """A slow driver start (about 55 s on the local Windows machine) must not use the budget up: the call runs a step (tree node cluster-call-budget-start)."""
    env = fake_env(tmp_path, "s")
    journal = tmp_path / "s" / "res" / "s" / "driver" / "steps.txt"
    try:
        r = call(env, "gates", P6_CALL_BUDGET_S="3", P6_SLOW_START_S="5")
        assert journal.exists() and journal.read_text().strip(), "no step ran in the call: " + text(r)
        assert r.returncode in (0, RUNNING), text(r)
    finally:
        kill_all(env["LB_DIR"])
