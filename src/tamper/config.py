"""Week 5 tamper settings: one declared, versioned set of values for every camera (no per-site tuning).

The settings ID is `<settings_name>-<first 8 hex of SHA256 of the values>`, so two runs with the same ID used exactly
the same numbers. Movement limits are given in degrees and converted to analysis pixels with the declared horizontal
field of view, so they do not depend on the camera or processing resolution.
"""
import copy
import hashlib
import json
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'configs/tamper/tamper_v1.json'

REQUIRED = {
    'stream': ('lost_after_s', 'retry_first_s', 'retry_max_s', 'hung_read_s'),
    'frozen': ('identical_s', 'noise_ratio', 'noise_s', 'min_baseline_noise'),
    'brightness': ('dark_mean', 'bright_saturated_share', 'bright_mean', 'bright_on_s', 'dark_policy',
                   'dark_fault_after_s'),
    'cover': ('cell_edge_ratio', 'cell_max_std', 'min_reference_cell_edge', 'share', 'must_touch_border', 'on_s'),
    'focus': ('sharpness_ratio', 'on_s'),
    'moved': ('shift_deg', 'angle_deg', 'scale_change', 'check_s', 'on_s', 'unknown_s'),
    'states': ('off_s', 'pending_s', 'recover_s', 'recover_needs_operator', 'uncertain_fault_after_s', 'fire_hold_s'),
}


class TamperConfig:
    def __init__(self, data, source=''):
        data = copy.deepcopy(data)
        for section, keys in REQUIRED.items():
            missing = [k for k in keys if k not in data.get(section, {})]
            if missing:
                raise ValueError(f'tamper config: {section} is missing {missing}')
        for key in ('settings_name', 'analysis_width', 'hfov_deg', 'grid'):
            if key not in data:
                raise ValueError(f'tamper config: {key} is missing')
        if not 0 < data['hfov_deg'] < 180:
            raise ValueError('hfov_deg must be in (0, 180)')
        if data['analysis_width'] < 64:
            raise ValueError('analysis_width must be >= 64')
        if data['brightness']['dark_policy'] not in ('uncertain', 'fault'):
            raise ValueError("brightness.dark_policy must be 'uncertain' or 'fault'")
        self.data, self.source = data, str(source)
        values = {k: v for k, v in data.items() if not k.startswith('_')}
        digest = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:8]
        self.settings_id = f"{data['settings_name']}-{digest}"

    def __getitem__(self, key):
        return self.data[key]

    @property
    def analysis_width(self):
        return int(self.data['analysis_width'])

    @property
    def grid(self):
        return int(self.data['grid']['cols']), int(self.data['grid']['rows'])

    def degrees_to_pixels(self, degrees, width=None):
        """Image shift in pixels (at `width`, default the analysis width) for a camera rotation of `degrees`.
        Small-angle pinhole approximation at the image centre: px = f * tan(deg), f = (w / 2) / tan(hfov / 2)."""
        import math
        width = width or self.analysis_width
        focal = (width / 2) / math.tan(math.radians(self.data['hfov_deg']) / 2)
        return focal * math.tan(math.radians(degrees))

    def summary(self):
        return dict(settings_id=self.settings_id, source=self.source,
                    values={k: v for k, v in self.data.items() if not k.startswith('_')})


def load_config(path=DEFAULT_CONFIG):
    path = Path(path)
    return TamperConfig(json.loads(path.read_text(encoding='utf-8')), path)
