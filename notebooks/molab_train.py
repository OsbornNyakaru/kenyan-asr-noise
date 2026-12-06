# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.16",
#     "numpy",
#     "pandas",
#     "scipy",
#     "soundfile",
#     "pyarrow",
#     "safetensors",
#     "torch",
#     "transformers>=5.5",
#     "accelerate",
#     "huggingface_hub>=0.35",
# ]
# ///
"""molab_train.py — trains one TRN spec (autoresearch/train_adapter.py) on molab. You never edit training here.

  1. Locally: write experiments/train/TRN-NNN.json, commit, `git push`, note the commit SHA.
  2. Here (molab, GPU): paste a Hugging Face token, type the TRN id and the commit SHA, press **Train**.
     The notebook downloads the repository at that commit, the test manifest and test noise (only to EXCLUDE them),
     and calls train_adapter.train. Checkpoints go to the private model repo nyakaruosborn/kenyan-asr-noise-adapters
     under <TRN>/ every eval, so a dropped session resumes when you press Train again.
  3. Locally: write an EXP spec whose systems.kik.adapter is "nyakaruosborn/kenyan-asr-noise-adapters:<TRN>",
     then the usual exp.py loop and molab_runner.py.
"""

import marimo

__generated_with = "0.16.5"
app = marimo.App(width="medium", app_title="Kenyan ASR in noise — adapter training")


@app.cell
def _():
    import importlib
    import io
    import json
    import os
    import shutil
    import subprocess
    import sys
    import tarfile
    import time
    import traceback
    import urllib.request
    from importlib.util import find_spec
    from pathlib import Path

    import marimo as mo

    REQUIRED = {"torch": "torch", "transformers": "transformers>=5.5", "accelerate": "accelerate",
                "soundfile": "soundfile", "scipy": "scipy", "pyarrow": "pyarrow", "safetensors": "safetensors",
                "huggingface_hub": "huggingface_hub>=0.35"}
    _missing = [spec for mod, spec in REQUIRED.items() if find_spec(mod) is None]
    _err = ""
    if _missing:
        _cmd = ([shutil.which("uv"), "pip", "install", "--python", sys.executable, *_missing] if shutil.which("uv")
                else [sys.executable, "-m", "pip", "install", "-q", *_missing])
        _p = subprocess.run(_cmd, capture_output=True, text=True)
        _err = "" if _p.returncode == 0 else _p.stderr[-1500:]
        importlib.invalidate_caches()
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    mo.md(f"Packages: {'installed ' + ', '.join(_missing) if _missing else 'ready'} · torch {torch.__version__} · "
          f"GPU: **{gpu or 'none (training needs a GPU; stop here)'}**" + (f"\n\n```\n{_err}\n```" if _err else ""))
    return Path, gpu, importlib, io, json, mo, os, sys, tarfile, time, traceback, urllib


@app.cell
def _(mo, os):
    token_in = mo.ui.text(kind="password", label="Hugging Face token (read on the data repo and MCAA1-MSU/anv_data_ke, "
                          "write on the adapters repo); press Enter", full_width=True)
    trn_in = mo.ui.text(value="TRN-001", label="TRN id")
    sha_in = mo.ui.text(value="", label="git commit SHA (full, from `git rev-parse HEAD` after pushing)", full_width=True)
    data_in = mo.ui.text(value=os.environ.get("HF_DATA_REPO", "nyakaruosborn/kenyan-asr-noise-data"), label="data repo",
                         full_width=True)
    out_in = mo.ui.text(value="nyakaruosborn/kenyan-asr-noise-adapters", label="adapters repo (private model repo)",
                        full_width=True)
    mo.vstack([token_in, trn_in, sha_in, data_in, out_in])
    return data_in, out_in, sha_in, token_in, trn_in


@app.cell
def _(data_in, mo, os, out_in, token_in):
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    HF_TOKEN = token_in.value.strip() or os.environ.get("HF_TOKEN", "").strip() or None
    if HF_TOKEN:
        os.environ["HF_TOKEN"] = HF_TOKEN
    api = HfApi(token=HF_TOKEN)
    DATA_REPO, OUT_REPO = data_in.value.strip(), out_in.value.strip()
    _lines = []
    try:
        _lines.append(f"Signed in as **{api.whoami()['name']}**")
        for _r in (DATA_REPO, "MCAA1-MSU/anv_data_ke"):
            try:
                api.repo_info(_r, repo_type="dataset")
                api.list_repo_files(_r, repo_type="dataset")
                _lines.append(f"- `{_r}`: visible")
            except Exception as _e:
                _lines.append(f"- `{_r}`: **not visible** ({type(_e).__name__})")
        api.create_repo(OUT_REPO, repo_type="model", private=True, exist_ok=True)
        _priv = api.repo_info(OUT_REPO, repo_type="model").private
        _lines.append(f"- `{OUT_REPO}`: {'private, ready' if _priv else '**PUBLIC: training will refuse to upload**'}")
        out_ok = bool(_priv)
    except Exception as _e:
        out_ok = False
        _lines.append(f"**Not signed in or no write access** ({type(_e).__name__}: {str(_e)[:160]})")
    mo.md("\n".join(_lines))
    return CommitOperationAdd, DATA_REPO, HF_TOKEN, OUT_REPO, api, hf_hub_download, out_ok


@app.cell
def _(CommitOperationAdd, OUT_REPO, api, hf_hub_download, time):
    class HubStore:
        """<TRN>/ in the private adapters repo, as train_adapter.train expects it."""

        def __init__(self, trn):
            self.base = trn
            self.files = {f for f in api.list_repo_files(OUT_REPO, repo_type="model") if f.startswith(trn + "/")}

        def exists(self, name):
            return f"{self.base}/{name}" in self.files

        def get(self, name):
            return hf_hub_download(OUT_REPO, f"{self.base}/{name}", repo_type="model", token=api.token, force_download=True)

        def put(self, files):
            ops = [CommitOperationAdd(path_in_repo=f"{self.base}/{k}", path_or_fileobj=v.encode() if isinstance(v, str) else v)
                   for k, v in files.items()]
            for attempt in range(4):
                try:
                    api.create_commit(OUT_REPO, repo_type="model", operations=ops,
                                      commit_message=f"{self.base}: {', '.join(files)}")
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(10 * (attempt + 1))
            self.files |= {f"{self.base}/{k}" for k in files}

    return (HubStore,)


@app.cell
def _(mo):
    train_btn = mo.ui.run_button(label="Train")
    train_btn
    return (train_btn,)


@app.cell
def _(
    DATA_REPO, HF_TOKEN, HubStore, Path, gpu, importlib, io, json, mo, out_ok, sha_in, sys, tarfile, time, traceback,
    train_btn, trn_in, urllib,
):
    mo.stop(not train_btn.value, mo.md("_Fill in the boxes, then press **Train**._"))
    mo.stop(not gpu, mo.callout(mo.md("No GPU in this session."), kind="danger"))
    mo.stop(not out_ok, mo.callout(mo.md("The adapters repo is not ready: see the sign-in line above."), kind="danger"))
    _sha, _trn = sha_in.value.strip(), trn_in.value.strip()
    mo.stop(len(_sha) != 40, mo.callout(mo.md("Give the full 40-character commit SHA."), kind="danger"))
    _lines = []

    def _log(m):
        _lines.append(f"[{time.strftime('%H:%M:%S')}] {m}")
        mo.output.replace(mo.md("```\n" + "\n".join(_lines[-40:]) + "\n```"))

    WORK = Path.cwd() / "train_work"
    _root = WORK / "code" / _sha
    if not (_root / ".ok").exists():
        with urllib.request.urlopen(f"https://codeload.github.com/OsbornNyakaru/kenyan-asr-noise/tar.gz/{_sha}", timeout=120) as _r:
            _blob = _r.read()
        _root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(_blob), mode="r:gz") as _tf:
            _tf.extractall(_root, filter="data")
        (_root / ".ok").write_text("ok")
    _code = next(p for p in _root.iterdir() if p.is_dir())
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=DATA_REPO, repo_type="dataset", local_dir=str(_code / "data" / "raw"), token=HF_TOKEN,
                      allow_patterns=["manifest.csv", "noise/*"])      # to EXCLUDE test clips and test noise only
    for _name in [m for m in sys.modules if m in {"prepare", "train_adapter"}]:
        del sys.modules[_name]
    sys.path[:] = [p for p in sys.path if "/train_work/code/" not in p]
    sys.path.insert(0, str(_code / "autoresearch"))
    importlib.invalidate_caches()
    T = importlib.import_module("train_adapter")
    _spec = json.loads((_code / "experiments" / "train" / f"{_trn}.json").read_text())
    _store = HubStore(_trn)
    try:
        _res = T.train(_spec, _store, WORK, log=_log)
        _res.update(git_sha=_sha, gpu=gpu)
        _store.put({"result.json": json.dumps(_res, indent=2, default=str)})
        _log(f"done: best step {_res['best']['step']} {_res['best']}")
    except Exception as _e:
        _store.put({"crash.txt": "".join(traceback.format_exception(_e))[-4000:]})
        _log(f"CRASH: {type(_e).__name__}: {_e}")
    return


if __name__ == "__main__":
    app.run()
