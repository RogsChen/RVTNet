"""Generate before/after/GT figures for all three datasets in one invocation.

Run from the project root: python cdkit/visualize_datasets.py
Figures are written to output/figure, independently of training outputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from cdkit.config import load_config, root_path
from cdkit.data import DATASETS, _gt_transform, _load_one
from cdkit.visualization import labels_to_grayscale


# These are false-color RGB channels, expressed as zero-based band indices.
# The same channels and stretch limits are used for both acquisition dates.
RGB_BANDS = (30, 20, 10)
PERCENTILES = (2, 98)
SPECS = {
    'river': {
        'title': 'River',
        # Match the supplied Fig. 7: its May panel has the long exposed islands
        # in local river_after.mat, despite that file's "after" name.
        'order': ('t1', 't2'),
        'dates': ('May 3, 2013', 'December 31, 2013'),
        'date_source': 'https://www.mdpi.com/2072-4292/13/5/895',
        'order_note': 'Matched to the user-provided reference figure by island geometry: May=river_after.mat, December=river_before.mat; local filename suffixes are reversed.',
    },
    'farmland': {
        'title': 'Farmland',
        'order': ('t1', 't2'),
        'dates': ('May 3, 2006', 'April 23, 2007'),
        'date_source': 'https://isprs-archives.copernicus.org/articles/XLIII-B3-2020/1629/2020/isprs-archives-XLIII-B3-2020-1629-2020.pdf',
    },
    'hermiston': {
        'title': 'Hermiston',
        'order': ('t1', 't2'),
        'dates': ('May 1, 2004', 'May 8, 2007'),
        'date_source': 'https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0323446',
    },
}


def false_color_pair(before, after):
    if before.ndim != 3 or before.shape != after.shape:
        raise ValueError('HSI acquisitions must have the same [H,W,C] shape')
    if max(RGB_BANDS) >= before.shape[-1]:
        raise ValueError(f'Cannot use RGB bands {RGB_BANDS} with {before.shape[-1]} bands')
    pair = [np.asarray(cube[..., RGB_BANDS], dtype=np.float32) for cube in (before, after)]
    pixels = np.concatenate([rgb.reshape(-1, 3) for rgb in pair], axis=0)
    if not np.isfinite(pixels).all():
        raise ValueError('Selected visualization bands contain NaN or Inf')
    low, high = np.percentile(pixels, PERCENTILES, axis=0)
    span = np.where(high > low, high-low, 1.)
    images = [Image.fromarray(np.rint(np.clip((rgb-low)/span, 0., 1.)*255).astype(np.uint8))
              for rgb in pair]
    return images, dict(low=low.tolist(), high=high.tolist())


def serif_font(size):
    for path in ('C:/Windows/Fonts/times.ttf',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
                 '/System/Library/Fonts/Supplemental/Times New Roman.ttf'):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def wrap_caption(text, draw, font, width):
    lines, line = [], ''
    # Keep dates and the final panel description together across line breaks.
    words = re.findall(r'[A-Z][a-z]+ \d{1,2}, \d{4}\.|\(c\) Ground truth\.|\S+', text)
    for word in words:
        candidate = f'{line} {word}'.strip()
        if line and draw.textlength(candidate, font=font) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


def compose_figure(images, caption):
    scale, margin, gap = 2, 80, 70
    width, height = images[0].size
    if any(image.size != (width, height) for image in images):
        raise ValueError('HSI and GT image sizes must agree')
    cell_width, cell_height = width*scale, height*scale
    panel_width = 2*margin+3*cell_width+2*gap
    panel_height = margin+cell_height+100
    panel = Image.new('RGB', (panel_width, panel_height), 'white')
    draw = ImageDraw.Draw(panel)
    for i, (image, letter) in enumerate(zip(images, ('(a)', '(b)', '(c)'))):
        left = margin+i*(cell_width+gap)
        panel.paste(image.convert('RGB').resize((cell_width, cell_height), Image.Resampling.NEAREST),
                    (left, margin))
        draw.text((left+cell_width/2, margin+cell_height+10), letter,
                  fill='black', font=serif_font(48), anchor='mt')
    font = serif_font(36)
    lines = wrap_caption(caption, draw, font, panel_width-2*margin)
    figure = Image.new('RGB', (panel_width, panel_height+30+len(lines)*48+margin//2), 'white')
    figure.paste(panel, (0, 0))
    draw = ImageDraw.Draw(figure)
    for i, line in enumerate(lines):
        draw.text((margin, panel_height+20+i*48), line, fill='black', font=font)
    return panel, figure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT/'configs/a_train_text_nll.yaml'))
    parser.add_argument('--output-dir', default=str(ROOT/'output/figure'))
    args = parser.parse_args(argv)
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = ROOT/config_path
    cfg = load_config(config_path)
    data_root = root_path(cfg, cfg['data']['root'])
    destination = Path(args.output_dir).expanduser()
    if not destination.is_absolute():
        destination = ROOT/destination
    destination.mkdir(parents=True, exist_ok=True)
    manifest = dict(display='three-band false color; no PCA or training normalization',
                    rgb_bands_zero_based=list(RGB_BANDS), rgb_bands_one_based=[i+1 for i in RGB_BANDS],
                    shared_percentile_stretch=list(PERCENTILES), datasets={})
    for name, spec in SPECS.items():
        meta = dict(DATASETS[name])
        meta.update(cfg['data'].get('overrides', {}).get(name, {}))
        before_source, after_source = [meta[key] for key in spec['order']]
        before, after = [_load_one(data_root, source) for source in (before_source, after_source)]
        gt = _gt_transform(_load_one(data_root, meta['gt']), meta['gt_transform'])
        if before.shape[:2] != gt.shape:
            raise ValueError(f'{name}: HSI and GT spatial shapes differ')
        colors, stretch = false_color_pair(before, after)
        truth = Image.fromarray(labels_to_grayscale(gt))
        date_before, date_after = spec['dates']
        caption = (f'{spec["title"]} dataset. (a) HSI was acquired on {date_before}. '
                   f'(b) HSI was acquired on {date_after}. (c) Ground truth.')
        folder = destination/name
        folder.mkdir(parents=True, exist_ok=True)
        images = [*colors, truth]
        for image, filename in zip(images, ('a_before.png', 'b_after.png', 'c_gt.png')):
            image.save(folder/filename, dpi=(300, 300))
        panel, figure = compose_figure(images, caption)
        panel.save(folder/'panel_abc.png', dpi=(300, 300))
        figure.save(folder/'figure.png', dpi=(300, 300))
        (folder/'caption.txt').write_text(caption+'\n', encoding='utf-8')
        manifest['datasets'][name] = dict(shape=list(before.shape),
            before=dict(file=before_source[0], mat_key=before_source[1], date=date_before),
            after=dict(file=after_source[0], mat_key=after_source[1], date=date_after),
            ground_truth=dict(file=meta['gt'][0], transform=meta['gt_transform'],
                              changed_pixels=int((gt==2).sum())),
            date_source=spec['date_source'], stretch=stretch,
            order_note=spec.get('order_note', 'Chronological order follows the acquisition years in source filenames.'),
            figure=str((folder/'figure.png').resolve()))
        print(f'{spec["title"]}: {before.shape}; {date_before} -> {date_after}; {folder/"figure.png"}')
    (destination/'figure_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                  encoding='utf-8')
    print(f'Done: {destination.resolve()}')
    return destination


if __name__ == '__main__':
    main()
