"""VEGA's cochlea (Stage 135): sound -> auditory-nerve firing rates. FIXED, nothing learned.

The parts, each taken from the literature (no borrowed speech model):

  outer / middle ear   a gentle high-pass (pre-emphasis, 0.97): the middle ear passes 1-4 kHz best and
                       little below a few hundred Hz (MODEL, simplified: Puria 2003 transfer, as one pole)
  basilar membrane     64 gammatone filters, 4th order, centre frequencies equally spaced on the ERB-rate
                       scale from 80 Hz to 7.5 kHz, bandwidths 1 ERB (MODEL: Patterson et al. 1992;
                       ERB from Glasberg & Moore 1990). scipy.signal.gammatone gives the IIR form (Slaney 1993).
  inner hair cells     half-wave rectification, then compression (power 0.3 of the rectified signal:
                       basilar-membrane compression, Ruggero et al. 1997, ~0.2-0.3 dB/dB), then a 2nd-order
                       low-pass at 80 Hz (ASSUMED: speech envelope and syllable rates are < 50 Hz; phase locking
                       to fine structure above that is dropped, as most of cortex does not see it)
  auditory nerve       sampled every 10 ms (100 frames a second); each channel then divided by a running
                       mean of its own level over ~0.5 s plus a constant (ASSUMED: adaptation /
                       gain control in nerve and brainstem, Dean et al. 2005), so a loud and a quiet voice give
                       similar patterns

Output: (frames, 64) float32, roughly 0..3, one row per 10 ms.
"""
import numpy as np
from scipy import signal

FS = 16000
N_CH = 64
F_LO, F_HI = 80.0, 7500.0
FRAME_HZ = 100
ADAPT_S = 0.5


def erb_space(lo=F_LO, hi=F_HI, n=N_CH):
    """Centre frequencies equally spaced on the ERB-rate scale (Glasberg & Moore 1990)."""
    e = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
    inv = lambda x: (10 ** (x / 21.4) - 1) / 0.00437
    return inv(np.linspace(e(lo), e(hi), n))


CF = erb_space()
_FILTERS = [signal.gammatone(f, "iir", fs=FS) for f in CF]
_LOWPASS = signal.butter(2, 80.0, fs=FS, output="sos")


def to_16k(x, fs):
    """Any rate, any channel count -> mono float32 at 16 kHz."""
    x = np.asarray(x, np.float32)
    if x.ndim == 2:
        x = x.mean(1)
    if fs != FS:
        g = np.gcd(int(fs), FS)
        x = signal.resample_poly(x, FS // g, int(fs) // g).astype(np.float32)
    return x


def cochlea(x, fs=FS):
    """Sound samples -> (frames, 64) auditory-nerve rates, 100 frames a second."""
    x = to_16k(x, fs)
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-8) * 0.05                                    # a fixed listening level
    x = signal.lfilter([1.0, -0.97], [1.0], x)                                           # middle ear
    step = FS // FRAME_HZ
    n = len(x) // step
    out = np.empty((n, N_CH), np.float32)
    for c, (b, a) in enumerate(_FILTERS):
        y = signal.lfilter(b, a, x)                                                      # basilar membrane place c
        y = np.maximum(y, 0.0) ** 0.3                                                    # inner hair cell
        y = signal.sosfilt(_LOWPASS, y)
        out[:, c] = y[step // 2: step // 2 + n * step: step][:n]
    out = np.maximum(out, 0.0)
    k = int(ADAPT_S * FRAME_HZ)                                                          # adaptation
    lvl = signal.lfilter([1.0 / k], [1.0, -(1 - 1.0 / k)], out.mean(1, keepdims=True), axis=0)
    return (out / (lvl + 0.02)).astype(np.float32)
