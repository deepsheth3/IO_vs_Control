"""
EDA utilities for DotNex: CJK font setup, script detection, and concentration metrics.

CJK fonts: For correct rendering of Chinese/Japanese/Korean in figures, install a
CJK-capable font (e.g. system package fonts-noto-cjk or Noto Sans CJK). Otherwise
DejaVu Sans is used and axes.unicode_minus is set to False.
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def script_label(text):
    """Return 'cjk' if text contains any CJK codepoint, else 'latin'.
    CJK: CJK Unified (U+4E00–9FFF), CJK Ext A (U+3400–4DBF), Hangul (U+AC00–D7AF),
    Hiragana/Katakana (U+3040–30FF)."""
    if not text or not isinstance(text, str):
        return "latin"
    for c in text:
        o = ord(c)
        if (
            0x4E00 <= o <= 0x9FFF
            or 0x3400 <= o <= 0x4DBF
            or 0xAC00 <= o <= 0xD7AF
            or 0x3040 <= o <= 0x30FF
        ):
            return "cjk"
    return "latin"


def gini_coefficient(x):
    """Gini coefficient (0 = equal, 1 = max concentration). x: 1d array of non-negative values."""
    x = np.asarray(x, dtype=float).ravel()
    x = x[np.isfinite(x) & (x >= 0)]
    if len(x) == 0:
        return float("nan")
    x = np.sort(x)
    n = len(x)
    cum = np.cumsum(x)
    if cum[-1] == 0:
        return 0.0
    return (n + 1 - 2 * np.sum(cum) / cum[-1]) / n


def setup_cjk_font():
    """Set matplotlib to a CJK-capable font for hashtags and text.
    Tries Noto Sans CJK SC/JP/KR, SimHei, Microsoft YaHei, Arial Unicode MS.
    Sets axes.unicode_minus = False; fallback is DejaVu Sans."""
    matplotlib.rcParams["axes.unicode_minus"] = False
    try:
        from matplotlib import font_manager
        for name in (
            "Noto Sans CJK SC",
            "Noto Sans CJK JP",
            "Noto Sans CJK KR",
            "SimHei",
            "Microsoft YaHei",
            "Arial Unicode MS",
        ):
            if any(f.name == name for f in font_manager.fontManager.ttflist):
                plt.rcParams["font.sans-serif"] = [name] + list(plt.rcParams.get("font.sans-serif", []))
                plt.rcParams["font.family"] = "sans-serif"
                return
    except Exception:
        pass
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"] + list(plt.rcParams.get("font.sans-serif", []))
