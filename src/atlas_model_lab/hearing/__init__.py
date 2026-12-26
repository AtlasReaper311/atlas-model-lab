"""Teach the network to hear: sound to picture, picture to drums, drums to a timed list."""

from atlas_model_lab.hearing.data import load_audio, make_batch, read_wav, resample
from atlas_model_lab.hearing.features import (
    HOP,
    PATCH_FRAMES,
    PATCH_SIZE,
    SAMPLE_RATE,
    log_mel,
    mel_filterbank,
    patch_at,
)
from atlas_model_lab.hearing.listen import Hit, hits_to_json, listen
from atlas_model_lab.hearing.model import HearingConfig, HearingNet, train_hearing_net
from atlas_model_lab.hearing.onsets import pick_onsets, spectral_flux
from atlas_model_lab.hearing.synth import DRUMS

__all__ = [
    "DRUMS",
    "HOP",
    "PATCH_FRAMES",
    "PATCH_SIZE",
    "SAMPLE_RATE",
    "HearingConfig",
    "HearingNet",
    "Hit",
    "hits_to_json",
    "listen",
    "load_audio",
    "log_mel",
    "make_batch",
    "mel_filterbank",
    "patch_at",
    "pick_onsets",
    "read_wav",
    "resample",
    "spectral_flux",
    "train_hearing_net",
]
