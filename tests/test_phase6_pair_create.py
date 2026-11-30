"""scripts/phase6_pair_create.sh with a fake `uv` (taxameter stand-in) first on PATH: the driver returns as soon as both creates log
"created instance", leaves the creates running, never reruns the finder or a create, and cleans a lone box up once. Hardware label:
none (needs bash, setsid and python3; skips cleanly without)."""

import os
import pathlib
import shutil
import subprocess
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "phase6_pair_create.sh"

needs_posix = pytest.mark.skipif(
    os.name == "nt" or any(shutil.which(t) is None for t in ("bash", "setsid", "python3")),
    reason="needs bash, setsid and python3",
)

FAKE_UV = r"""#!/usr/bin/env bash
# fake: uv run taxameter create|offers|endpoint|destroy ...
d="$FAKE_DIR"
shift 2
cmd=$1
shift
case "$cmd" in
  create)
    while [ $# -gt 0 ]; do case "$1" in --offer) offer=$2; shift ;; esac; shift; done
    echo "create $offer" >> "$d/calls.log"
    echo $$ > "$d/pid-$offer"
    [ -f "$d/norent-$offer" ] && { echo "no such offer"; exit 1; }
    echo "[12:00:00] [9$offer] created instance on host 123 (RTX 3090, \$0.4/h)"
    while [ ! -f "$d/finish-9$offer" ]; do sleep 0.2; done
    exit "$(cat "$d/finish-9$offer")"
    ;;
  offers) echo "offers" >> "$d/calls.log" ;;
  endpoint)
    id=$2
    if [ -f "$d/up-$id" ]; then echo "ssh $id UP"; else echo "ssh $id down"; fi
    ;;
  destroy) echo "destroy $2" >> "$d/destroys.log" ;;
esac
"""

FINDER = (
    """cat > "$1/pairs.json" <<'EOF'
{"pairs": [{"plannable": true, "flags": [], "boxes": [
 {"id": "101", "gpu_name": "RTX 3090", "machine_id": 1}, {"id": "102", "gpu_name": "RTX 3090", "machine_id": 2}]}]}
EOF
echo "finder" >> "$FAKE_DIR/calls.log"
"""
)


class Env:
    def __init__(self, tmp_path):
        self.fake = tmp_path / "fake"
        self.fake.mkdir()
        self.out = tmp_path / "out"
        bindir = tmp_path / "bin"
        bindir.mkdir()
        uv = bindir / "uv"
        uv.write_text(FAKE_UV, newline="\n")
        uv.chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
            "FAKE_DIR": str(self.fake),
            "VAST_STATE_DIR": str(tmp_path / "vast"),
            "PAIR_FINDER_CMD": FINDER,
            "PYTHON": "python3",
            "PAIR_CREATE_WAIT_S": "20",
        }

    def run(self, *args, **env):
        t0 = time.time()
        r = subprocess.run(
            ["bash", str(SCRIPT), *args], cwd=ROOT, env={**self.env, **env}, capture_output=True, text=True, timeout=60
        )
        return r, time.time() - t0

    def calls(self):
        p = self.fake / "calls.log"
        return p.read_text().split("\n")[:-1] if p.exists() else []

    def destroys(self):
        p = self.fake / "destroys.log"
        return p.read_text().split("\n")[:-1] if p.exists() else []

    def alive(self, offer):
        try:
            os.kill(int((self.fake / f"pid-{offer}").read_text()), 0)
            return True
        except (OSError, ValueError):
            return False

    def finish(self, offer, rc=0):
        (self.fake / f"finish-9{offer}").write_text(str(rc))

    def cleanup(self):
        for offer in (101, 102):
            self.finish(offer)  # releases a blocked fake create
        for offer in (101, 102):
            p = self.fake / f"pid-{offer}"
            if p.exists():
                try:
                    os.kill(int(p.read_text()), 9)
                except (OSError, ValueError):
                    pass


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    try:
        yield e
    finally:
        e.cleanup()


@needs_posix
def test_pair_env_while_creates_still_run(env):
    r, secs = env.run(str(env.out))
    assert r.returncode == 0, r.stdout + r.stderr
    assert secs < 15
    pair = (env.out / "pair.env").read_text()
    assert "ID_A=9101" in pair and "ID_B=9102" in pair and "OFFER_A=101" in pair
    assert env.alive(101) and env.alive(102)
    assert not (env.out / "create-a.rc").exists() and not (env.out / "create-b.rc").exists()
    assert (env.out / "creates-started").exists()


@needs_posix
def test_reinvocation_runs_no_finder_or_create(env):
    assert env.run(str(env.out))[0].returncode == 0
    before = env.calls()
    r, _ = env.run(str(env.out))
    assert r.returncode == 0 and "ID_A=9101" in r.stdout
    (env.out / "pair.env").unlink()  # even without pair.env the marker keeps it a status call
    r, _ = env.run(str(env.out))
    assert r.returncode == 0
    assert env.calls() == before
    assert sorted(c for c in before if c.startswith("create")) == ["create 101", "create 102"]
    assert before.count("finder") == 1


@needs_posix
def test_status_pending_then_pair(env):
    # hand-made state: the marker and two logs of creates that have not rented yet
    env.out.mkdir()
    (env.out / "creates-started").write_text("OFFER_A=101\nOFFER_B=102\nMACHINE_A=1\nMACHINE_B=2\nGPU_A=x\nGPU_B=x\nTA=1\nTB=1\n")
    (env.out / "create-a.log").write_text("starting\n")
    (env.out / "create-b.log").write_text("starting\n")
    r, _ = env.run("status", str(env.out), PAIR_CREATE_WAIT_S="0")
    assert r.returncode == 6
    (env.out / "create-a.log").write_text("[12:00:00] [9101] created instance on host 1 (x)\n")
    r, _ = env.run("status", str(env.out), PAIR_CREATE_WAIT_S="0")
    assert r.returncode == 6  # only one rented, the other still running
    (env.out / "create-b.log").write_text("[12:00:00] [9102] created instance on host 2 (x)\n")
    r, _ = env.run("status", str(env.out), PAIR_CREATE_WAIT_S="0")
    assert r.returncode == 0 and "ID_B=9102" in r.stdout
    assert (env.out / "pair.env").exists()


@needs_posix
def test_lone_box_exit_4_and_one_destroy(env):
    (env.fake / "norent-102").write_text("")
    r, _ = env.run(str(env.out))
    assert r.returncode == 4, r.stdout + r.stderr
    assert not (env.out / "pair.env").exists()
    r, _ = env.run("lone", str(env.out))  # box a is not up and young: call again
    assert r.returncode == 6 and env.destroys() == []
    env.finish(101, rc=1)  # its create fails: destroyed unchecked
    for _ in range(50):
        if (env.out / "create-a.rc").exists():
            break
        time.sleep(0.1)
    r, _ = env.run("lone", str(env.out))
    assert r.returncode == 0, r.stdout + r.stderr
    assert env.destroys() == ["destroy 9101"]
    assert (env.out / "lone.done").exists()
    r, _ = env.run("lone", str(env.out))
    assert r.returncode == 0 and env.destroys() == ["destroy 9101"]


@needs_posix
def test_neither_rented_exit_5(env):
    (env.fake / "norent-101").write_text("")
    (env.fake / "norent-102").write_text("")
    r, _ = env.run(str(env.out))
    assert r.returncode == 5, r.stdout + r.stderr


@needs_posix
def test_ready_six_then_zero(env):
    assert env.run(str(env.out))[0].returncode == 0
    r, _ = env.run("ready", str(env.out))
    assert r.returncode == 6 and r.stdout.count("down") == 2
    (env.fake / "up-9101").write_text("")
    r, _ = env.run("ready", str(env.out))
    assert r.returncode == 6 and "9101: UP" in r.stdout
    (env.fake / "up-9102").write_text("")
    r, _ = env.run("ready", str(env.out))
    assert r.returncode == 0 and r.stdout.count("UP") == 2
