from __future__ import annotations
import copy
from pathlib import Path
import yaml


def load_config(path: str | Path) -> dict:
    path = Path(path).expanduser().resolve()
    with path.open('r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError('Config must be a YAML mapping')
    cfg = copy.deepcopy(cfg)
    cfg['_config_file'] = str(path)
    cfg['_project_root'] = str(Path(__file__).resolve().parents[1])
    mode = cfg.get('mode')
    if mode not in {'image', 'patch'}:
        raise ValueError("mode must be 'image' or 'patch'")
    if cfg.get('data', {}).get('dataset') not in {'farmland', 'hermiston', 'river'}:
        raise ValueError('Unknown dataset; choose farmland/hermiston/river')
    if not cfg.get('model', {}).get('factory'):
        raise ValueError('model.factory is required, e.g. models.user_model:build_model')
    return cfg


def root_path(cfg: dict, path: str | Path) -> Path:
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = Path(cfg['_project_root']) / path
    return path.resolve()
