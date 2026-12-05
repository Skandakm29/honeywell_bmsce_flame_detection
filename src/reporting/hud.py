"""Operator HUD (Week 6): a status bar added BELOW the picture, so it never hides part of the view.

Shows the camera state and reason, the degraded flag, the fire alarm timer, the output states, evidence recording
and the versions. The fault banner over the picture comes from src/tamper/overlay.py (draw_banner).
"""
import cv2
import numpy as np

RED, GREEN, AMBER, GREY, WHITE = (0, 0, 255), (0, 200, 0), (0, 200, 255), (180, 180, 180), (255, 255, 255)


def hud_lines(info):
    """info: Reporting.hud_info() -> [(text, colour)]."""
    lines = []
    if info.get('fire_since') is not None:
        seconds = max(0, int(info['t'] - info['fire_since']))
        lines.append((f'FIRE ALARM  {seconds // 60:02d}:{seconds % 60:02d}  since {info["fire_since_local"]}', RED))
    else:
        lines.append(('fire alarm: off' + (' (flame WARNING)' if info.get('warning') else ''),
                      AMBER if info.get('warning') else GREEN))
    state = info.get('tamper_state')
    if state is not None:
        degraded = ' | FIRE DETECTION DEGRADED' if info.get('degraded') else ''
        colour = GREEN if state == 'NORMAL' else RED if info.get('fault') else AMBER
        lines.append((f'camera: {state}{degraded} - {info.get("tamper_reason", "")}', colour))
    out = info.get('outputs') or {}
    fault_text = 'energised (healthy)' if out.get('fault') else 'DROPPED (fault)'
    lines.append((f'outputs: FIRE {"ON" if out.get("fire") else "off"} | FAULT {fault_text}'
                  + (f' | recording evidence {info["recording"]}' if info.get('recording') else '')
                  + (f' | zones obstructed: {", ".join(info["zones"])}' if info.get('zones') else ''),
                  RED if out.get('fire') or not out.get('fault') else GREY))
    v = info.get('versions') or {}
    lines.append((f'sw {v.get("software_version")} | model {v.get("model_version")} | settings '
                  f'{v.get("settings_id")} | ref {v.get("reference_version") or "-"}', GREY))
    return lines


def wrap(text, width, scale):
    """Split text into pieces that fit width pixels, breaking at ' | ' first, then at spaces."""
    fits = lambda t: cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] <= width
    if fits(text):
        return [text]
    for sep in (' | ', ' '):
        parts, lines, line = text.split(sep), [], ''
        if len(parts) == 1:
            continue
        for part in parts:
            candidate = part if not line else line + sep + part
            if fits(candidate) or not line:
                line = candidate
            else:
                lines.append(line)
                line = part
        lines.append(line)
        if all(fits(x) for x in lines):
            return lines
    return [text]


def add_status_bar(view, lines, line_h=20, scale=.48):
    """The picture with a dark status bar of the given lines appended below it (long lines are wrapped)."""
    w = view.shape[1]
    rows = [(piece, colour) for text, colour in lines for piece in wrap(text, w - 16, scale)]
    bar = np.zeros((10 + line_h * len(rows), w, 3), np.uint8)
    for i, (text, colour) in enumerate(rows):
        cv2.putText(bar, text, (8, 6 + line_h * (i + 1) - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)
    return np.vstack([view, bar])
