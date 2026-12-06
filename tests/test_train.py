"""Tests for autoresearch/train_adapter.py: the two fairness rules (no test clip in training, no test noise in
training) and the text and noise handling. No downloads; the model test is skipped where torch cannot run it."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "autoresearch"))
import prepare as P  # noqa: E402
import train_adapter as T  # noqa: E402

KIK = set("aĩnrũiotmeegkhwudycbjslpfz'-01v24q")


def _noise(seconds, seed):
    return np.random.default_rng(seed).standard_normal(int(P.SR * seconds)).astype(np.float32) * 0.1


def test_test_noise_found_inside_a_longer_quieter_file():
    test = _noise(8, 0)
    host = np.concatenate([_noise(5, 1), 0.3 * test[P.SR:P.SR * 6], _noise(5, 2)])
    assert T.contains_test_noise(test, host)


def test_test_noise_found_when_file_holds_only_its_end():
    test = _noise(8, 0)
    assert T.contains_test_noise(test, np.concatenate([_noise(4, 3), test[-P.SR * 3:]]))


def test_other_noise_not_flagged():
    assert not T.contains_test_noise(_noise(8, 0), _noise(20, 5))


def test_training_text_uses_harness_normalisation_and_vocabulary():
    assert T.training_text("Nĩ Wega, Mũno!", KIK) == "nĩ wega mũno"
    assert T.training_text("mīaka", KIK) == "mĩaka"            # corrupted macron fixed as in scoring
    assert T.training_text("mwaka 1998", KIK) is None           # 9 and 8 are not in the Kikuyu vocabulary
    assert T.training_text("   ", KIK) is None


def test_test_speakers_and_sentences_are_excluded():
    m = pd.DataFrame({"speaker": ["s1", None, "s2"], "text": ["Nĩ wega.", "thii", "Mũno"]})
    spk, txt = T.test_exclusions(m)
    assert spk == {"s1", "s2"} and txt == {"nĩ wega", "thii", "mũno"}
    rows = [("a", "s1", "ũrĩa", b""), ("b", "s9", "Nĩ wega!", b"")]
    with pytest.raises(RuntimeError):          # both rows dropped before audio is read, so nothing is kept
        T.collect(iter(rows), {**T.DEFAULT_TRAIN_CONFIG, "hours": 0.001, "val_clips": 1}, KIK, spk, txt, log=lambda m: None)


def test_augmentation_hits_the_requested_snr():
    rng = np.random.default_rng(0)
    clean = 0.3 * np.sin(2 * np.pi * 200 * np.arange(P.SR * 2) / P.SR).astype(np.float32)
    noise = _noise(10, 7)
    out, snr = T.add_noise(clean, [noise.astype(np.float16)], {"p_clean": 0.0, "snr_db": [5, 5]}, rng, "k")
    added = out - clean
    assert snr == 5 and abs(10 * np.log10(P.power(clean) / P.power(added)) - 5) < 0.2


def test_p_clean_one_never_adds_noise():
    rng = np.random.default_rng(0)
    x = _noise(1, 0)
    for _ in range(20):
        y, snr = T.add_noise(x, [_noise(3, 1)], {"p_clean": 1.0}, rng, "k")
        assert snr is None and np.array_equal(x, y)


def test_holdout_is_stable_and_about_one_in_n():
    spk = [f"speaker{i}" for i in range(5000)]
    share = np.mean([T.is_holdout(s, 50) for s in spk])
    assert 0.01 < share < 0.03 and T.is_holdout("x", 50) == T.is_holdout("x", 50)


def test_only_adapter_trains(tmp_path):
    try:
        proc, model = T.build_model({**T.DEFAULT_TRAIN_CONFIG, "base_model": "tiny-random", "_tmp": str(tmp_path)}, "cpu")
    except ImportError as e:      # this Mac's torch is too old for the pinned transformers; molab runs it
        pytest.skip(str(e)[:80])
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == set(model._get_adapters()) and any("adapter_layer" in n for n in trainable)
