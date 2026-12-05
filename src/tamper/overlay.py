"""Screen output for the tamper monitor: a banner and status lines (drawn on a copy, never on the analysed frame)."""
import cv2

COLOUR = dict(NORMAL=(0, 200, 0), RECOVERING=(0, 200, 255), UNCERTAIN=(0, 220, 255))
FAULT_COLOUR = (0, 0, 255)


def tamper_lines(out, stream=None, versions=True):
    """[(text, BGR)] status lines for draw_lines (src/obstruction/overlay.py). versions=False leaves out the
    reference and settings IDs (the Week 6 status bar shows them on its own version line)."""
    colour = COLOUR.get(out['state'], FAULT_COLOUR)
    flag = ' | FIRE DETECTION DEGRADED' if out['degraded'] else ''
    lines = [(f'CAMERA: {out["state"]}{flag} - {out["reason"]}', colour)]
    if out['fault']:
        lines.append(('FAULT OUTPUT ACTIVE (camera fault reported)', FAULT_COLOUR))
    for note in out['notes']:
        lines.append((note, (255, 200, 0)))
    m = out['measures']
    detail = [f'ref {m.get("reference_version") or "none"}', f'settings {out["settings_id"]}'] if versions else []
    if m.get('sharpness_ratio') is not None:
        detail.append(f'sharp {m["sharpness_ratio"]:.2f}')
    if m.get('covered_share') is not None:
        detail.append(f'cover {100 * m["covered_share"]:.0f}%')
    if m.get('shift_deg') is not None:
        detail.append(f'shift {m["shift_deg"]:.2f} deg')
    if m.get('mean_grey') is not None:
        detail.append(f'grey {m["mean_grey"]:.0f}')
    if stream:
        age = stream.get('last_frame_age_s')
        detail.append(f'reconnects {stream["reconnects"]}' + (f' | last frame {age:.1f} s ago' if age else ''))
    lines.append((' | '.join(detail), (200, 200, 200)))
    return lines


def draw_banner(view, out):
    """Coloured frame around the picture for every non-NORMAL state; for a fault also a banner along the TOP edge
    (never over the middle of the picture, where a fire may be), scaled to fit the width."""
    if out['state'] == 'NORMAL':
        return view
    colour = COLOUR.get(out['state'], FAULT_COLOUR)
    h, w = view.shape[:2]
    view = view.copy()
    cv2.rectangle(view, (0, 0), (w - 1, h - 1), colour, 6)
    if not out['fault']:            # UNCERTAIN / RECOVERING: the coloured frame and the status line are enough
        return view
    text = f'CAMERA {out["state"]} - FIRE DETECTION DEGRADED'
    scale = .7
    while scale > .35 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] > w - 20:
        scale -= .05
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = max(6, (w - tw) // 2)
    cv2.rectangle(view, (x - 6, 6), (x + tw + 6, 14 + th), (0, 0, 0), -1)
    cv2.putText(view, text, (x, 10 + th), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)
    return view
