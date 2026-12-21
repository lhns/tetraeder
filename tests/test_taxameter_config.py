"""taxameter.toml: the project's own settings checked against the repo (offline, no taxameter commands run)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from taxameter import config

ROOT = Path(__file__).resolve().parent.parent
SPEC = "bench/spec/phase0.toml"


@pytest.fixture(scope="module")
def cfg() -> config.Config:
    return config.load(ROOT / "taxameter.toml")


def _pin(key: str) -> str:
    return re.search(rf"^{key}=(\S+)", (ROOT / "vendor" / "PIN").read_text(encoding="utf-8"), re.M).group(1)


def test_push_paths_cover_workspace_members_and_build_rs_inputs(cfg):
    def covered(path: str) -> bool:
        return any(path == a or path.startswith(a + "/") for a in cfg.push.paths)

    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    for member in cargo["workspace"]["members"]:
        assert covered(member.removesuffix("/*")), member
    build_rs = (ROOT / "crates" / "ggml-sys" / "build.rs").read_text(encoding="utf-8")
    paths = re.findall(r'rerun-if-changed=((?:\.\./)+[^"]+)', build_rs)
    assert "../../vendor/PIN" in paths
    for p in paths:
        repo_path = p.replace("../", "")
        # vendor/llama.cpp is fetched on the box at the pin (scripts/ensure_patches.sh), not pushed
        if repo_path.startswith("vendor/llama.cpp") or any(repo_path.startswith(s) for s in cfg.push.submodules):
            continue
        assert covered(repo_path), repo_path


def test_push_paths_cover_files_the_crates_read_from_the_repo_root(cfg):
    # a test reading ../../tests/fixtures failed on the box because that directory was not pushed
    def covered(path: str) -> bool:
        return any(path == a or path.startswith(a + "/") for a in cfg.push.paths)

    for src in (ROOT / "crates").rglob("*.rs"):
        crate_dir = src.relative_to(ROOT).parts[:2]
        for p in re.findall(r'"((?:\.\./)+(?:[\w.-]+/)*[\w.-]+)', src.read_text(encoding="utf-8")):
            # relative to the source file (include_str!) or to the crate (CARGO_MANIFEST_DIR); check what exists
            for base in (src.parent, ROOT.joinpath(*crate_dir)):
                target = (base / p).resolve()
                if target.exists() and ROOT in target.parents:
                    rel = target.relative_to(ROOT).as_posix()
                    # a scan of all of bench/results skips what is not there (not pushed, ADR 0021)
                    assert covered(rel) or rel in ("bench", "bench/results"), f"{src.relative_to(ROOT)}: {p}"


def test_image_tag_comes_from_vendor_pin(cfg):
    assert cfg.image_ref() == f"ghcr.io/lhns/tetraeder-box:{_pin('image_tag')}"


def test_image_tag_encodes_all_pins():
    assert _pin("image_tag") == f"{_pin('tag')}-ik{_pin('ik_commit')[:8]}-bl{_pin('baseline_commit')[:8]}"


def test_bench_spec_llama_pin_matches_vendor_pin():
    # every spec's pin labels the build its llama-bench comes from: the engine pin (/opt/llama.cpp), except phase5, whose
    # llama-bench is the baseline build (/opt/llama.cpp-baseline, baseline_commit); a stale one mislabels results
    for path in sorted((ROOT / "bench/spec").glob("*.toml")):
        pins = tomllib.loads(path.read_text(encoding="utf-8")).get("pins", {})
        if "llama_cpp" in pins:
            assert pins["llama_cpp"] == _pin("baseline_commit" if path.name == "phase5.toml" else "commit"), path.name


def test_nightly_spec_yields_models(cfg):
    spec = tomllib.loads((ROOT / SPEC).read_text(encoding="utf-8"))
    expected = [m["hf"] for m in spec["model"].values() if m.get("hf")]
    assert expected
    assert cfg.model_specs() == expected


def test_config_loads_and_files_exist(cfg):
    # load() rejects unknown keys; the scripts it names must exist
    for rel in (cfg.nightly.script, cfg.box.provision_hook, cfg.box.verify_hook):
        assert (ROOT / rel).is_file(), rel
    assert cfg.min_cuda() == 12.8


def test_phase2_spec_ik_pin_matches_vendor_pin():
    spec = tomllib.loads((ROOT / "bench/spec/phase2-baseline.toml").read_text(encoding="utf-8"))
    assert spec["pins"]["ik_llama"] == _pin("ik_commit")
    assert any(e["id"] == "ik_llama" and e["kind"] == "ik-llama" for e in spec["engine"])
    assert {v["engine"] for v in spec["variant"]} <= {e["id"] for e in spec["engine"]}


def test_push_leaves_out_results_and_the_llama_submodule(cfg):
    # both made the push too slow through the Vast ssh proxy (20261113e)
    assert "bench" not in cfg.push.paths and "bench/results" not in cfg.push.paths
    assert "vendor/llama.cpp" not in cfg.push.submodules


def test_submodule_gitlink_matches_vendor_pin():
    # A gitlink behind the pin makes every checkout fetch the pin over a shallow clone, which
    # failed intermittently in CI ("shallow file has changed"); a commit -a once reset it.
    import subprocess

    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-tree", "HEAD", "vendor/llama.cpp"], capture_output=True, text=True
    )
    if out.returncode != 0 or not out.stdout.strip():
        return  # no git checkout (box)
    assert out.stdout.split()[2] == _pin("commit")
