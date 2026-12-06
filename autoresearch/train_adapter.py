"""train_adapter.py — fine-tune the MMS-1B-all Kikuyu adapter (TRN specs), so EXP-008 onwards can test it in noise.

Only the adapter (about 2M weights in each encoder layer plus the output layer) trains; the 1B-weight base stays
frozen, as in the MMS paper. Training starts from the released Kikuyu adapter and keeps its 39-symbol vocabulary, so
the fine-tuned model is a drop-in replacement for `systems.kik` in experiment.py.

A TRN spec is experiments/train/TRN-NNN.json:  {"trn": "TRN-001", "description": ..., "config": {...}}. Config keys
are in DEFAULT_TRAIN_CONFIG. Two rules keep the noise test fair:

1. No test clip leaks into training. Every speaker and every normalised sentence in data/raw/manifest.csv (all clip
   sets, all languages) is dropped from the training stream, as experiments/ANV_OVERLAP.md asks.
2. The test noise is never heard in training. With `noise.kind = "musan"`, every MUSAN noise file that contains the
   test noise (noise/machine.wav, found by normalised cross-correlation) is dropped. If no file matches, training
   stops: the exclusion could not be verified (set `noise.allow_unverified` only after checking by hand).

Checkpoints are chosen on held-out TRAINING speakers (about 1 in 50, by a hash of the speaker id) mixed with
training noise, never on the test clips or the test noise.

Locally: `python autoresearch/train_adapter.py TRN-001 --smoke` runs the whole loop on a tiny random model and
synthetic speech (no downloads). molab runs the real spec through notebooks/molab_train.py.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare as P  # noqa: E402

DEFAULT_TRAIN_CONFIG = {
    "base_model": "facebook/mms-1b-all",
    "lang": "kik",
    "source": {"repo": "MCAA1-MSU/anv_data_ke", "prefix": "kik/train/scripted/audios/"},
    "hours": 20.0,                    # training audio kept after filtering
    "min_dur": 1.0, "max_dur": 15.0,  # seconds
    "holdout_every": 50,              # 1 in N training speakers held out for checkpoint choice
    "val_clips": 300,
    "noise": {"kind": "none"},        # training augmentation, or {"kind": "musan", "p_clean": 0.2, "snr_db": [0, 20]}
    "val_noise": {"kind": "musan"},   # validation noise; the same for every run, so all pick checkpoints alike
    "val_snr_db": 5,                  # noisy half of validation, training noise only
    "steps": 3000, "lr": 1e-3, "warmup": 200, "batch_seconds": 200, "max_batch": 32,
    "eval_every": 250, "seed": 42,
}
MUSAN_URLS = ["https://www.openslr.org/resources/17/musan.tar.gz",
              "https://us.openslr.org/resources/17/musan.tar.gz",
              "https://openslr.trmal.net/resources/17/musan.tar.gz"]


def config_of(spec: dict) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_TRAIN_CONFIG))
    for k, v in spec.get("config", {}).items():
        cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    return cfg


# ── text ─────────────────────────────────────────────────────────────────────


def training_text(text: str, vocab: set[str]) -> str | None:
    """The harness normalisation (so training and scoring agree), or None if a character is outside the vocabulary
    (for Kikuyu: the digits 3 and 5-9, and stray accented letters such as û or ì)."""
    t = P.normalise(text)
    if not t or any(ch not in vocab for ch in t.replace(" ", "")):
        return None
    return t


def is_holdout(speaker: str, every: int) -> bool:
    return int(hashlib.sha256(str(speaker).encode()).hexdigest()[:8], 16) % every == 0


def test_exclusions(manifest: pd.DataFrame) -> tuple[set, set]:
    """Speakers and normalised sentences of every test clip, whatever its clip set or language."""
    spk = {s for s in manifest["speaker"].fillna("").astype(str) if s}
    txt = {P.normalise(t) for t in manifest["text"]}
    return spk, txt


# ── noise ────────────────────────────────────────────────────────────────────


def max_ncc(needle: np.ndarray, hay: np.ndarray) -> float:
    """Largest normalised cross-correlation of `needle` at any offset in `hay` (1.0 = `hay` contains `needle`,
    whatever the volume)."""
    a = np.asarray(needle, dtype=np.float64)
    b = np.asarray(hay, dtype=np.float64)
    if len(b) < len(a):
        a, b = b, a
    a = a - a.mean()
    na = np.linalg.norm(a)
    if na == 0:
        return 0.0
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    corr = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)[: len(b) - len(a) + 1]
    c1 = np.concatenate([[0.0], np.cumsum(b)])
    c2 = np.concatenate([[0.0], np.cumsum(b * b)])
    s1 = c1[len(a):] - c1[: len(b) - len(a) + 1]
    s2 = c2[len(a):] - c2[: len(b) - len(a) + 1]
    var = np.maximum(s2 - s1 * s1 / len(a), 1e-12)
    return float(np.max(corr / (na * np.sqrt(var))))


def contains_test_noise(test_noise: np.ndarray, cand: np.ndarray, probe_s: float = 3.0, thresh: float = 0.9) -> bool:
    """True if `cand` holds any part of the test noise. Three probes (start, middle, end of the test noise) so a
    file that holds only part of it is still caught."""
    k = int(probe_s * P.SR)
    if len(test_noise) <= k:
        return max_ncc(test_noise, cand) >= thresh
    starts = [0, (len(test_noise) - k) // 2, len(test_noise) - k]
    return any(max_ncc(test_noise[s:s + k], cand) >= thresh for s in starts)


def fetch_musan_noise(dest: Path, log=print) -> list[Path]:
    """MUSAN's noise/ folder (free-sound and sound-bible, 16 kHz wav), streamed out of the 11 GB archive once."""
    out = dest / "musan_noise"
    if (out / ".ok").exists():
        return sorted(out.rglob("*.wav"))
    out.mkdir(parents=True, exist_ok=True)
    for url in MUSAN_URLS:
        try:
            log(f"streaming {url} (keeps musan/noise only)")
            with urllib.request.urlopen(url, timeout=120) as r, tarfile.open(fileobj=r, mode="r|gz") as tf:
                for m in tf:
                    if m.isfile() and m.name.startswith("musan/noise/") and m.name.endswith(".wav"):
                        target = out / m.name.removeprefix("musan/noise/")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(tf.extractfile(m).read())
            (out / ".ok").write_text("ok")
            return sorted(out.rglob("*.wav"))
        except Exception as e:  # try the next mirror
            log(f"  failed: {type(e).__name__}: {e}")
    raise RuntimeError("could not download MUSAN from any mirror")


def load_noise_pool(files: list[Path], test_noise: np.ndarray, log=print) -> tuple[list[np.ndarray], list[str]]:
    """Every noise file at 16 kHz, minus the ones that contain the test noise. Returns (pool, excluded names)."""
    import soundfile as sf

    pool, excluded = [], []
    for f in files:
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        x = resample(x.mean(1), sr)
        if len(x) < P.SR or P.power(x) == 0:
            continue
        if contains_test_noise(test_noise, x):
            excluded.append(f.name)
            continue
        pool.append(x.astype(np.float16))
    log(f"noise pool: {len(pool)} files, {sum(len(x) for x in pool) / P.SR / 3600:.2f} h; "
        f"excluded as the test noise: {excluded}")
    return pool, excluded


def resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == P.SR:
        return np.asarray(x, dtype=np.float32)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr, P.SR)
    return resample_poly(x, P.SR // g, sr // g).astype(np.float32)


def add_noise(clean: np.ndarray, pool: list[np.ndarray], noise_cfg: dict, rng: np.random.Generator, key: str):
    """Training augmentation: clean with probability p_clean, else one random pool file at a random SNR. Mixing is
    the harness's own P.mix, so "x dB" means the same thing in training and in testing."""
    if not pool or rng.random() < float(noise_cfg.get("p_clean", 0.2)):
        return clean, None
    lo, hi = noise_cfg.get("snr_db", [0, 20])
    snr = float(rng.uniform(lo, hi))
    noise = pool[int(rng.integers(len(pool)))].astype(np.float32)
    return P.mix(clean, noise, snr, f"{key}:{rng.integers(1 << 30)}"), snr


# ── data ─────────────────────────────────────────────────────────────────────


def stream_rows(cfg: dict, log=print):
    """(filename, speaker, text, audio bytes) from the source shards, one row group at a time, row groups in a
    seeded random order so the kept hours spread across speakers and recording days."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    src = cfg["source"]
    fs = HfFileSystem()
    files = sorted(f for f in HfApi().list_repo_files(src["repo"], repo_type="dataset")
                   if f.startswith(src["prefix"]) and f.endswith(".parquet"))
    groups = []
    for f in files:
        with fs.open(f"datasets/{src['repo']}/{f}", "rb") as fh:
            groups += [(f, g) for g in range(pq.ParquetFile(fh).metadata.num_row_groups)]
    order = np.random.default_rng(cfg["seed"]).permutation(len(groups))
    log(f"source: {len(files)} shards, {len(groups)} row groups")
    for i in order:
        f, g = groups[i]
        with fs.open(f"datasets/{src['repo']}/{f}", "rb") as fh:
            t = pq.ParquetFile(fh).read_row_group(g, columns=["audio", "filename", "recorder_uuid", "transcription",
                                                               "language"]).to_pylist()
        for r in t:
            if r.get("language") not in (None, "Kikuyu") or not r["audio"] or not r["audio"].get("bytes"):
                continue
            yield r["filename"], str(r["recorder_uuid"]), r["transcription"], r["audio"]["bytes"]


def collect(rows, cfg: dict, vocab: set, excl_spk: set, excl_txt: set, log=print) -> dict:
    """Fill the training set to cfg['hours'] and the validation set to cfg['val_clips']; count every drop."""
    import soundfile as sf

    train, val, drops = [], [], {}
    secs, need = 0.0, 3600 * float(cfg["hours"])

    def drop(why):
        drops[why] = drops.get(why, 0) + 1

    for name, spk, text, blob in rows:
        if secs >= need and len(val) >= cfg["val_clips"]:
            break
        hold = is_holdout(spk, cfg["holdout_every"])
        if (hold and len(val) >= cfg["val_clips"]) or (not hold and secs >= need):
            continue
        if spk in excl_spk:
            drop("test speaker")
            continue
        t = training_text(text, vocab)
        if t is None:
            drop("character outside vocabulary")
            continue
        if t in excl_txt:
            drop("test sentence")
            continue
        x, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
        x = resample(x.mean(1), sr)
        d = len(x) / P.SR
        if not (cfg["min_dur"] <= d <= cfg["max_dur"]) or P.power(x) == 0:
            drop("duration or silence")
            continue
        clip = {"key": name, "speaker": spk, "text": t, "audio": np.clip(x * 32767, -32768, 32767).astype(np.int16)}
        if hold:
            val.append(clip)
        else:
            train.append(clip)
            secs += d
    log(f"train: {len(train)} clips, {secs / 3600:.2f} h, {len({c['speaker'] for c in train})} speakers · "
        f"val: {len(val)} clips, {len({c['speaker'] for c in val})} speakers · dropped: {drops}")
    if secs < 0.5 * need or not val:
        raise RuntimeError(f"only {secs / 3600:.2f} h of training audio and {len(val)} validation clips")
    return {"train": train, "val": val, "drops": drops, "train_hours": secs / 3600}


def audio_of(clip: dict) -> np.ndarray:
    return clip["audio"].astype(np.float32) / 32767


# ── model ────────────────────────────────────────────────────────────────────


def build_model(cfg: dict, device: str):
    """(processor, model) with only the adapter trainable. "tiny-random" is a few-KB model for the smoke test."""
    import torch
    from transformers import AutoProcessor, Wav2Vec2Config, Wav2Vec2ForCTC

    if cfg["base_model"] == "tiny-random":
        from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Processor

        vocab = {c: i for i, c in enumerate(["<pad>", "<s>", "</s>", "<unk>", "|", *"abcdefghijklmnopqrstuvwxyzĩũ'"])}
        tmp = Path(cfg.get("_tmp", "/tmp")) / "tiny_vocab.json"
        tmp.write_text(json.dumps(vocab))
        tok = Wav2Vec2CTCTokenizer(str(tmp), word_delimiter_token="|")
        proc = Wav2Vec2Processor(Wav2Vec2FeatureExtractor(sampling_rate=P.SR, return_attention_mask=True), tok)
        mcfg = Wav2Vec2Config(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                              intermediate_size=64, conv_dim=(32, 32), conv_stride=(5, 4), conv_kernel=(10, 8),
                              num_conv_pos_embeddings=16, adapter_attn_dim=8, mask_time_prob=0.0,
                              do_stable_layer_norm=True, feat_extract_norm="layer",
                              ctc_loss_reduction="mean", pad_token_id=0)
        torch.manual_seed(cfg["seed"])
        model = Wav2Vec2ForCTC(mcfg)
    else:
        proc = AutoProcessor.from_pretrained(cfg["base_model"], target_lang=cfg["lang"])
        model = Wav2Vec2ForCTC.from_pretrained(cfg["base_model"], target_lang=cfg["lang"], ignore_mismatched_sizes=True,
                                               layerdrop=0.0, attention_dropout=0.0, hidden_dropout=0.0,
                                               feat_proj_dropout=0.0, mask_time_prob=0.05,
                                               ctc_loss_reduction="mean", ctc_zero_infinity=True)
    for p in model.parameters():
        p.requires_grad = False
    adapter = model._get_adapters()
    for p in adapter.values():
        p.requires_grad = True
    return proc, model.to(device)


def adapter_state(model) -> dict:
    return {k: v.detach().float().cpu().contiguous() for k, v in model._get_adapters().items()}


def vocab_of(proc) -> set[str]:
    special = {proc.tokenizer.pad_token, proc.tokenizer.unk_token, proc.tokenizer.bos_token, proc.tokenizer.eos_token, "|"}
    return {c for c in proc.tokenizer.get_vocab() if c not in special and len(c) == 1}


def transcribe(proc, model, audios: list[np.ndarray], device: str, bs: int = 8) -> list[str]:
    import torch

    model.eval()
    out = []
    for i in range(0, len(audios), bs):
        inp = proc(audios[i:i + bs], sampling_rate=P.SR, return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            out += proc.batch_decode(model(**inp).logits.argmax(-1))
    model.train()
    return out


def validate(proc, model, data: dict, pool, cfg: dict, device: str) -> dict:
    """WER on held-out training speakers, clean and at val_snr_db with training noise (fixed per clip)."""
    val = data["val"]
    refs = [c["text"] for c in val]
    res = {}
    clean = [audio_of(c) for c in val]
    conds = {"clean": clean}
    if pool:
        rng = np.random.default_rng(cfg["seed"] + 1)
        conds[f"{cfg['val_snr_db']}dB"] = [
            P.mix(x, pool[int(rng.integers(len(pool)))].astype(np.float32), cfg["val_snr_db"], c["key"])
            for x, c in zip(clean, val)]
    for name, auds in conds.items():
        hyps = transcribe(proc, model, auds, device)
        res[name] = P.metrics(pd.DataFrame([P.clip_counts(r, h) for r, h in zip(refs, hyps)]))["wer"]
    res["select"] = float(np.mean(list(res.values())))
    return res


# ── training loop ────────────────────────────────────────────────────────────


def train(spec: dict, store, work: Path, log=print, smoke: bool = False) -> dict:
    """Train one TRN spec. store: exists(name), get(name) -> local path, put({name: bytes | str}); names are
    relative to <TRN>/ in the adapters repo. Resumes from ckpt.pt if the store has one."""
    import torch
    from safetensors.torch import save as st_save

    cfg = config_of(spec)
    cfg["_tmp"] = str(work)
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc, model = build_model(cfg, device)
    vocab = vocab_of(proc)

    manifest = P.load_manifest()
    excl_spk, excl_txt = test_exclusions(manifest)
    test_noise = P.load_noise("machine.wav")
    log(f"{spec['trn']} on {device}: excluding {len(excl_spk)} test speakers and {len(excl_txt)} test sentences")

    pool, excluded = [], []
    if cfg["noise"]["kind"] not in ("none", "musan"):
        raise ValueError(f"unknown noise kind {cfg['noise']['kind']}")
    if "musan" in (cfg["noise"]["kind"], cfg["val_noise"]["kind"]):
        files = synthetic_noise_files(work, test_noise) if smoke else fetch_musan_noise(work, log)
        pool, excluded = load_noise_pool(files, test_noise, log)
        if not excluded and not (cfg["noise"].get("allow_unverified") or cfg["val_noise"].get("allow_unverified")):
            raise RuntimeError("no MUSAN file matches the test noise, so its exclusion is unverified; stopping")
        if not pool:
            raise RuntimeError("empty noise pool")
    train_pool = pool if cfg["noise"]["kind"] == "musan" else []
    val_pool = pool if cfg["val_noise"]["kind"] == "musan" else []

    rows = synthetic_rows(cfg) if smoke else stream_rows(cfg, log)
    data = collect(rows, cfg, vocab, excl_spk, excl_txt, log)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    total = int(cfg["steps"])
    warm = max(1, int(cfg["warmup"]))
    sched = torch.optim.lr_scheduler.LambdaLR(   # linear warm-up, then linear decay to zero
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    amp = device == "cuda" and torch.cuda.is_bf16_supported()

    hist, best, step = [], {"select": math.inf}, 0
    if store.exists("ckpt.pt"):
        ck = torch.load(store.get("ckpt.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["adapter"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, hist, best = ck["step"], ck["hist"], ck["best"]
        rng = np.random.default_rng([cfg["seed"], step])
        log(f"resumed at step {step}, best {best.get('select'):.4f}")

    if step == 0:
        base = validate(proc, model, data, val_pool, cfg, device)
        hist.append({"step": 0, **base})
        best = {"step": 0, **base}
        store.put({"adapter.kik.safetensors": st_save(adapter_state(model)), "best.json": json.dumps(best)})
        log(f"step 0 (released adapter): {base}")

    train_set = data["train"]
    durs = np.array([len(c["audio"]) / P.SR for c in train_set])
    model.train()
    t0, losses = time.time(), []
    while step < total:
        idx, secs = [], 0.0
        for i in rng.permutation(len(train_set)):
            if idx and (secs + durs[i] > cfg["batch_seconds"] or len(idx) >= cfg["max_batch"]):
                break
            idx.append(i)
            secs += durs[i]
        auds = [add_noise(audio_of(train_set[i]), train_pool, cfg["noise"], rng, train_set[i]["key"])[0] for i in idx]
        inp = proc(auds, sampling_rate=P.SR, return_tensors="pt", padding=True)
        lab = proc.tokenizer([train_set[i]["text"] for i in idx], padding=True, return_tensors="pt")
        labels = lab["input_ids"].masked_fill(lab["attention_mask"] == 0, -100)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = model(input_values=inp["input_values"].to(device),
                         attention_mask=inp.get("attention_mask").to(device) if "attention_mask" in inp else None,
                         labels=labels.to(device)).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        losses.append(float(loss))
        if step % cfg["eval_every"] == 0 or step == total:
            v = validate(proc, model, data, val_pool, cfg, device)
            rec = {"step": step, "loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0], **v}
            hist.append(rec)
            losses = []
            files = {}
            if v["select"] < best["select"]:
                best = {"step": step, **v}
                files["adapter.kik.safetensors"] = st_save(adapter_state(model))
                files["best.json"] = json.dumps(best)
            buf = io.BytesIO()
            torch.save({"adapter": adapter_state(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "hist": hist, "best": best}, buf)
            files["ckpt.pt"] = buf.getvalue()
            files["history.json"] = json.dumps(hist, indent=1)
            store.put(files)
            log(f"step {step}/{total} loss {rec['loss']:.3f} val {v} best@{best['step']} "
                f"({(time.time() - t0) / 60:.1f} min)")

    summary = {"trn": spec["trn"], "status": "ok", "best": best, "train_hours": data["train_hours"],
               "train_clips": len(train_set), "train_speakers": len({c["speaker"] for c in train_set}),
               "val_clips": len(data["val"]), "dropped": data["drops"], "noise_pool_files": len(pool), "trained_with_noise": bool(train_pool),
               "noise_excluded_as_test": excluded, "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
               "base_model": cfg["base_model"]}
    store.put({"result.json": json.dumps(summary, indent=2)})
    return summary


# ── smoke test (no downloads) ────────────────────────────────────────────────


def synthetic_rows(cfg: dict):
    import soundfile as sf

    rng = np.random.default_rng(0)
    words = ["ni", "uria", "mundu", "thii", "ruui", "nyumba", "andu"]
    for i in range(400):
        t = " ".join(rng.choice(words, size=int(rng.integers(2, 5))))
        x = (0.2 * np.sin(2 * np.pi * (150 + 40 * len(t)) * np.arange(int(P.SR * rng.uniform(1.2, 2.5))) / P.SR))
        buf = io.BytesIO()
        sf.write(buf, x.astype(np.float32), P.SR, format="WAV")
        yield f"syn{i}.wav", f"spk{i % 60}", t, buf.getvalue()


def synthetic_noise_files(work: Path, test_noise: np.ndarray) -> list[Path]:
    """Three fake noise files; the second holds a slice of the test noise, so the exclusion must catch it."""
    import soundfile as sf

    out = work / "syn_noise"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    a = rng.standard_normal(P.SR * 6).astype(np.float32) * 0.1
    b = np.concatenate([a[: P.SR], 0.5 * test_noise[: P.SR * 4], a[: P.SR]])
    c = rng.standard_normal(P.SR * 6).astype(np.float32) * 0.05
    paths = []
    for n, x in (("a.wav", a), ("contains_test.wav", b), ("c.wav", c)):
        sf.write(out / n, x, P.SR)
        paths.append(out / n)
    return paths


class LocalStore:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def exists(self, name):
        return (self.folder / name).exists()

    def get(self, name):
        return str(self.folder / name)

    def put(self, files: dict):
        for k, v in files.items():
            (self.folder / k).write_bytes(v.encode() if isinstance(v, str) else v)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("trn")
    ap.add_argument("--smoke", action="store_true", help="tiny random model, synthetic speech and noise")
    a = ap.parse_args()
    spec = json.loads((HERE.parent / "experiments" / "train" / f"{a.trn}.json").read_text())
    work = HERE.parent / "experiments" / "train" / "local" / a.trn
    if a.smoke:
        spec["config"] = {**spec.get("config", {}), "base_model": "tiny-random", "hours": 0.1, "val_clips": 20,
                          "steps": 6, "eval_every": 3, "warmup": 2, "batch_seconds": 10, "holdout_every": 5}
    print(json.dumps(train(spec, LocalStore(work), work, smoke=a.smoke), indent=2, default=str))
