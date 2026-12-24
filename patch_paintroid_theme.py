#!/usr/bin/env python3
"""Apply Arryn's red theme to the pinned Paintroid source before publishing its AARs."""

from pathlib import Path
import re
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else "external/Paintroid")

def replace_color(file_path: Path, name: str, value: str) -> None:
    text = file_path.read_text(encoding="utf-8")
    pattern = rf'(<color\\s+name="{re.escape(name)}">)[^<]*(</color>)'
    updated, count = re.subn(pattern, rf'\\g<1>{value}\\g<2>', text, count=1)
    if count != 1:
        raise SystemExit(f"Expected exactly one color '{name}' in {file_path}, found {count}")
    file_path.write_text(updated, encoding="utf-8")

paintroid_colors = root / "Paintroid/src/main/res/values/colors.xml"
colorpicker_colors = root / "colorpicker/src/main/res/values/colors.xml"
intro_layout = root / "Paintroid/src/main/res/layout/pocketpaint_slide_intro_possibilities.xml"

for name, value in {
    "pocketpaint_colorPrimary": "#D96B6B",
    "pocketpaint_colorPrimaryDark": "#A83232",
    "pocketpaint_colorAccent": "#D96B6B",
    "pocketpaint_colorAccentAlpha60": "#99D96B6B",
    "pocketpaint_main_separator_color": "#F3DADA",
    "pocketpaint_main_bottom_bar_selected": "#D96B6B",
    "pocketpaint_main_rectangle_tool_accent_color": "#99D96B6B",
    "pocketpaint_chip_selected_background_color": "#33D96B6B",
}.items():
    replace_color(paintroid_colors, name, value)

replace_color(colorpicker_colors, "pocketpaint_color_picker_actionbar_color", "#A83232")

layout_text = intro_layout.read_text(encoding="utf-8")
layout_updated, count = re.subn(r'android:background="#d20097a7"', 'android:background="#d2d96b6b"', layout_text, count=1)
if count != 1:
    raise SystemExit(f"Expected the Pocket Paint intro overlay color in {intro_layout}, found {count}")
intro_layout.write_text(layout_updated, encoding="utf-8")

print("Arryn red theme applied to Paintroid and Color Picker resources.")
