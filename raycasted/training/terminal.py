"""Configurable terminal table and progress status for training runs."""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

DEFAULT_METRICS = ['train_loss', 'bPQ', 'mAP50', 'best_fit', 'time']

COLUMN_SPECS = {
    'train_loss': ('train_loss', '{:.4f}', 10),
    'bPQ': ('metrics/bPQ', '{:.3f}', 6),
    'mPQ': ('metrics/mPQ', '{:.3f}', 6),
    'bSQ': ('metrics/bSQ', '{:.3f}', 6),
    'bDQ': ('metrics/bDQ', '{:.3f}', 6),
    'detF1': ('metrics/detF1', '{:.3f}', 6),
    'clsF1': ('metrics/clsF1', '{:.3f}', 6),
    'duplicate': ('metrics/duplicate', '{:.3f}', 9),
    'mAP50': ('metrics/mAP50(P)', '{:.3f}', 6),
    'mAP50-95': ('metrics/mAP50-95(P)', '{:.3f}', 10),
    'precision': ('metrics/precision(P)', '{:.3f}', 9),
    'recall': ('metrics/recall(P)', '{:.3f}', 6),
    'best_fit': ('best_fitness', '{:.3f}', 9),
    'time': ('train_time', None, 8),
    'val_time': ('val_time', None, 8),
    'total_time': ('total_time', None, 10),
    'lr': ('lr', '{:.2e}', 10),
}

FITNESS_METRIC_KEYS = {
    'bPQ': 'metrics/bPQ',
    'mPQ': 'metrics/mPQ',
    'bSQ': 'metrics/bSQ',
    'bDQ': 'metrics/bDQ',
    'detF1': 'metrics/detF1',
    'clsF1': 'metrics/clsF1',
    'duplicate': 'metrics/duplicate',
    'mAP50': 'metrics/mAP50(P)',
    'mAP50-95': 'metrics/mAP50-95(P)',
    'precision': 'metrics/precision(P)',
    'recall': 'metrics/recall(P)',
}


def _fmt_seconds(value) -> str:
    """Format seconds as mm:ss or hh:mm:ss."""
    if value in (None, ''):
        return '-'
    try:
        seconds = max(0, int(round(float(value))))
    except (TypeError, ValueError):
        return '-'
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f'{h:02d}:{m:02d}:{s:02d}' if h else f'{m:02d}:{s:02d}'


def _bar(fraction: float, width: int = 20) -> str:
    """Render an ASCII/Unicode progress bar."""
    fraction = max(0.0, min(1.0, float(fraction)))
    filled = int(round(fraction * width))
    return '█' * filled + '░' * (width - filled)


def _safe_float(value):
    """Convert a value to float or None."""
    if value in (None, ''):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class TerminalDisplay:
    """One header, one completed row per epoch, and a live status line."""

    def __init__(
        self,
        results_path: Path,
        training_config: dict,
        epochs: int,
        start_epoch: int = 0,
        stream=None,
    ):
        """Initialize the table and print the header/history."""
        self.stream = stream or sys.stdout
        cfg = (training_config.get('terminal') or {}) if isinstance(training_config, dict) else {}
        self.fitness_weights = dict(
            (training_config.get('fitness_weights') if isinstance(training_config, dict) else None)
            or {'mAP50': 0.3, 'bPQ': 0.7}
        )
        self.metrics = list(cfg.get('metrics') or DEFAULT_METRICS)
        unknown = [m for m in self.metrics if m not in COLUMN_SPECS]
        if unknown:
            raise ValueError(f"Unknown terminal metric(s): {', '.join(unknown)}")
        if not self.metrics:
            raise ValueError('terminal.metrics must contain at least one metric')
        self.progress = bool(cfg.get('progress', True)) and self._is_tty()
        self.resume_history = int(cfg.get('resume_history', 5))
        self.epochs = int(epochs)
        self.start_epoch = int(start_epoch)
        self._status_len = 0
        self._status_start = time.time()
        self._last_status = 0.0
        self._print_header()
        if self.start_epoch > 0 and self.resume_history > 0:
            self._print_history(Path(results_path), self.start_epoch)

    def _is_tty(self) -> bool:
        """Return whether the output stream is interactive."""
        try:
            return bool(self.stream.isatty())
        except Exception:
            return False

    def _write(self, text: str) -> None:
        """Write and flush to the output stream."""
        self.stream.write(text)
        self.stream.flush()

    def _columns(self):
        """Return (name, format, width) for selected columns."""
        return [(name, *COLUMN_SPECS[name][1:]) for name in self.metrics]

    def _header_line(self) -> str:
        """Build the table header line."""
        parts = [f'{"Epoch":<8}']
        for name, _, width in self._columns():
            parts.append(f'{name:>{width}}')
        return '  '.join(parts)

    def _print_header(self) -> None:
        """Print the table header once."""
        self._write(self._header_line() + '\n')

    def _row_line(self, epoch: int, values: dict, star: bool = False) -> str:
        """Build one completed table row from alias/value pairs."""
        parts = [f'{epoch}/{self.epochs}'.ljust(8)]
        for name, fmt, width in self._columns():
            value = values.get(name)
            if name in ('time', 'val_time', 'total_time'):
                text = _fmt_seconds(value)
            elif value in (None, ''):
                text = '-'
            elif fmt is not None:
                try:
                    text = fmt.format(float(value))
                except (TypeError, ValueError):
                    text = '-'
            else:
                text = str(value)
            if name == 'best_fit' and star and text != '-':
                text = text + '*'
            parts.append(f'{text:>{width}}')
        return '  '.join(parts)

    def _clear_status(self) -> None:
        """Clear the current live status line."""
        if self._status_len and self.progress:
            self._write('\r' + ' ' * self._status_len + '\r')
            self._status_len = 0

    def _status(self, text: str, force: bool = False) -> None:
        """Render or update the live status line."""
        if not self.progress:
            return
        now = time.time()
        if not force and now - self._last_status < 0.2:
            return
        self._last_status = now
        self._write('\r' + text + ' ' * max(0, self._status_len - len(text)) + '\r')
        self._status_len = max(self._status_len, len(text))

    @staticmethod
    def _speed_eta(done: int, total: int, start_time: float) -> tuple[str, str]:
        """Return speed and ETA strings for a progress state."""
        elapsed = max(time.time() - start_time, 1e-9)
        speed = done / elapsed
        remaining = max(total - done, 0)
        eta = remaining / speed if speed > 0 else 0
        return f'{speed:.1f}it/s', f'ETA {_fmt_seconds(eta)}'

    def update_train(self, epoch: int, i: int, total: int, loss: float, start_time: float) -> None:
        """Update the training progress status line."""
        if not self.progress:
            return
        speed, eta = self._speed_eta(i, total, start_time)
        bar = _bar(i / max(total, 1))
        self._status(
            f'{epoch}/{self.epochs}  [{bar}]  {i}/{total}  {speed}  loss {loss:.4f}  {eta}',
        )

    def update_validation(self, done: int, total: int) -> None:
        """Update the validation progress status line."""
        if not self.progress:
            return
        if done == 1:
            self._status_start = time.time()
        speed, eta = self._speed_eta(done, total, self._status_start)
        bar = _bar(done / max(total, 1))
        self._status(
            f'{self._epoch_label()}  validating  [{bar}]  {done}/{total}  {speed}  {eta}',
            force=True,
        )

    def _epoch_label(self):
        """Return the current epoch label for validation status."""
        return f'{getattr(self, "_current_epoch", 0)}/{self.epochs}'

    def begin_epoch(self, epoch: int, epochs: int) -> None:
        """Mark the epoch currently running."""
        self._current_epoch = epoch
        self.epochs = epochs
        self._status_start = time.time()

    def complete_epoch(self, epoch: int, values: dict, star: bool = False) -> None:
        """Clear the status line and print one completed epoch row."""
        self._clear_status()
        self._write(self._row_line(epoch, values, star=star) + '\n')

    def _row_values(self, row: dict) -> dict:
        """Map a CSV row to configured terminal columns."""
        values = {}
        for name in self.metrics:
            key = COLUMN_SPECS[name][0]
            values[name] = row.get(key, '')
        if values.get('train_loss') in (None, ''):
            train_keys = [k for k in row if k.startswith('train/')]
            if train_keys:
                total = 0.0
                for k in train_keys:
                    val = _safe_float(row.get(k))
                    if val is not None:
                        total += val
                values['train_loss'] = total
        if values.get('time') in (None, ''):
            values['time'] = row.get('time', '')
        if values.get('lr') in (None, '') and 'lr/pg0' in row:
            values['lr'] = row.get('lr/pg0', '')
        return values

    def _row_fitness(self, row: dict, fallback_weights: dict) -> float | None:
        """Read or derive a row's fitness value."""
        if 'fitness' in row:
            return _safe_float(row.get('fitness'))
        total = 0.0
        present = False
        for name, weight in fallback_weights.items():
            key = FITNESS_METRIC_KEYS.get(name)
            if key is None:
                continue
            val = _safe_float(row.get(key))
            if val is not None:
                total += float(weight) * val
                present = True
        return total if present else None

    def _print_history(self, results_path: Path, upto_epoch: int) -> None:
        """Print the previous N completed rows from results.csv."""
        if not results_path.exists():
            return
        weights = self.fitness_weights
        rows = []
        with results_path.open() as f:
            for row in csv.DictReader(f):
                try:
                    epoch_num = int(float(row.get('epoch', -1)))
                except (TypeError, ValueError):
                    continue
                if epoch_num <= upto_epoch:
                    rows.append((epoch_num, row))
        if not rows:
            return
        best = None
        stars = {}
        best_at = {}
        for epoch_num, row in rows:
            fitness = self._row_fitness(row, weights)
            if fitness is not None and (best is None or fitness > best):
                best = fitness
                stars[epoch_num] = True
            else:
                stars[epoch_num] = False
            best_at[epoch_num] = best
        for epoch_num, row in rows[-self.resume_history :]:
            values = self._row_values(row)
            if values.get('best_fit') in (None, ''):
                values['best_fit'] = best_at.get(epoch_num) if best_at.get(epoch_num) is not None else ''
            self._write(self._row_line(epoch_num, values, star=stars.get(epoch_num, False)) + '\n')

    def values_from_metrics(
        self,
        metrics: dict,
        train_loss,
        train_time,
        best_fit,
        val_time=None,
        total_time=None,
        lr=None,
    ) -> dict:
        """Map validation metrics and training scalars to configured columns."""
        values = {
            'train_loss': train_loss,
            'time': train_time,
            'val_time': val_time,
            'total_time': total_time,
            'best_fit': best_fit,
            'lr': lr,
        }
        for name, spec in COLUMN_SPECS.items():
            key, _fmt, _width = spec
            if name in self.metrics and name not in values:
                values[name] = metrics.get(key, '')
        return values

    def close(self) -> None:
        """Clear any live status before exiting."""
        self._clear_status()
