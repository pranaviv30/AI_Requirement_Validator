"""Verify WCAG 2.1 contrast ratios for light and dark CSS variables in static/style.css."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple


CSS_PATH = Path(__file__).resolve().parent.parent / "static" / "style.css"


def _parse_block(css_text: str, selector_pattern: str) -> Dict[str, str]:
    match = re.search(selector_pattern + r"\s*\{([^}]*)\}", css_text, re.DOTALL)
    if not match:
        return {}
    block = match.group(1)
    vars_map: Dict[str, str] = {}
    for var_match in re.finditer(r"(--[a-zA-Z0-9_-]+)\s*:\s*([^;]+);", block):
        name, val = var_match.group(1).strip(), var_match.group(2).strip()
        if re.fullmatch(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?", val):
            vars_map[name] = val
    return vars_map


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _relative_luminance(rgb: Tuple[int, int, int]) -> float:
    def channel(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast_ratio(c1: str, c2: str) -> float:
    l1 = _relative_luminance(_hex_to_rgb(c1))
    l2 = _relative_luminance(_hex_to_rgb(c2))
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


PAIRS: List[Tuple[str, str, str, float]] = [
    ("Body ink on surface", "--ink", "--surface", 4.5),
    ("Body ink on surface-2", "--ink", "--surface-2", 4.5),
    ("Body ink on surface-alt", "--ink", "--surface-alt", 4.5),
    ("Body ink on bg-page", "--ink", "--bg-page", 4.5),
    ("Muted text on surface", "--muted", "--surface", 4.5),
    ("Muted text on surface-2", "--muted", "--surface-2", 4.5),
    ("Muted text on surface-alt", "--muted", "--surface-alt", 4.5),
    ("Primary link/accent on surface", "--primary", "--surface", 4.5),
    ("Primary link/accent on surface-2", "--primary", "--surface-2", 4.5),
    ("Primary link/accent on surface-alt", "--primary", "--surface-alt", 4.5),
    ("Primary button ink on bg", "--btn-primary-ink", "--btn-primary-bg", 4.5),
    ("Secondary button ink on bg", "--btn-secondary-ink", "--btn-secondary-bg", 4.5),
    ("Input ink on input-bg", "--input-ink", "--input-bg", 4.5),
    ("Badge ink on badge-bg", "--badge-ink", "--badge-bg", 4.5),
    ("Tag ink on tag-bg", "--tag-ink", "--tag-bg", 4.5),
    ("Status pill ink on pill-bg", "--pill-ink", "--pill-bg", 4.5),
    ("Success ink on success-bg", "--success-ink", "--success-bg", 4.5),
    ("Warning ink on warning-bg", "--warning-ink", "--warning-bg", 4.5),
    ("Danger ink on danger-bg", "--danger-ink", "--danger-bg", 4.5),
    ("Danger ink on surface", "--danger-ink", "--surface", 4.5),
    ("Warning ink on surface", "--warning-ink", "--surface", 4.5),
    ("Success ink on surface", "--success-ink", "--surface", 4.5),
    ("Body ink on warning-bg", "--ink", "--warning-bg", 4.5),
    ("Body ink on danger-bg", "--ink", "--danger-bg", 4.5),
    ("Teal accent on surface", "--teal", "--surface", 4.5),
    ("Matrix Direct ink on bg", "--nxn-d-ink", "--nxn-d-bg", 4.5),
    ("Matrix Indirect ink on bg", "--nxn-t-ink", "--nxn-t-bg", 4.5),
    ("Matrix Diagonal ink on bg", "--nxn-diag-ink", "--nxn-diag-bg", 4.5),
    ("Cycle alert ink on bg", "--cycle-ink", "--cycle-bg", 4.5),
]


def main() -> int:
    css_text = CSS_PATH.read_text(encoding="utf-8")
    themes = {
        "light": _parse_block(css_text, r":root"),
        "dark": _parse_block(css_text, r'\[data-theme="dark"\]'),
    }

    failures: List[str] = []
    for theme_name, theme_vars in themes.items():
        print(f"=== Theme: {theme_name} ===")
        if not theme_vars:
            failures.append(f"{theme_name}: no CSS variables found")
            continue
        for label, fg_var, bg_var, min_ratio in PAIRS:
            fg = theme_vars.get(fg_var)
            bg = theme_vars.get(bg_var)
            if not fg or not bg:
                failures.append(f"{theme_name} | {label}: missing {fg_var} or {bg_var}")
                continue
            ratio = contrast_ratio(fg, bg)
            status = "PASS" if ratio >= min_ratio else "FAIL"
            print(f"  [{status}] {label}: {fg} on {bg} = {ratio:.2f}:1 (min {min_ratio:.1f}:1)")
            if ratio < min_ratio:
                failures.append(f"{theme_name} | {label}: {ratio:.2f}:1 < {min_ratio:.1f}:1")

    if failures:
        print("\nContrast failures:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("\nAll light and dark contrast checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
