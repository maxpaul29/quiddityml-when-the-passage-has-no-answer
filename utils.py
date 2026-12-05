"""Data loaders and plot helpers for this project (from QuiddityML)."""
import math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import json as _json
import math as _math

def _clean_big(values):
    """Plain floats up to the first one that is not finite (huge values are kept: a plot of an explosion should show it)."""
    out = []
    for v in values:
        v = float(v)
        if not _math.isfinite(v):
            break
        out.append(float('%.6g' % v))
    return out

def plot_lines(series, title='', xlabel='step', ylabel='', log=False, logx=False):
    """Draw one line per (label, xs, ys) triple, or (label, ys) against the step number."""
    out = []
    for item in series:
        label, xs, ys = (item[0], None, item[1]) if len(item) == 2 else item
        ys = _clean_big(ys)
        entry = {'label': label, 'ys': ys}
        if xs is not None:
            entry['xs'] = [float('%.6g' % float(v)) for v in list(xs)[:len(ys)]]
        out.append(entry)
    print('@@PLOT@@' + _json.dumps({'kind': 'curves', 'title': title, 'xlabel': xlabel, 'ylabel': ylabel, 'log': log, 'logx': logx, 'nocap': True, 'series': out}))

def plot_bars(categories, series, title='', ylabel='', log=False):
    """Draw grouped bars: one group per category, one bar per (label, values) series."""
    out = [{'label': label, 'values': [float('%.4g' % float(v)) for v in values]} for label, values in series]
    print('@@PLOT@@' + _json.dumps({'kind': 'bars', 'title': title, 'ylabel': ylabel, 'log': log, 'categories': [str(c) for c in categories], 'series': out}))

def running_mean(values, k=20):
    """Each value replaced by the mean of the last k values up to it, so a noisy loss curve shows its trend."""
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += float(v)
        if i >= k:
            total -= float(values[i - k])
        out.append(total / min(i + 1, k))
    return out

def _set(module):
    """Fixed weights chosen by each parameter's name, so a test does not depend on the seed or the layer order."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            k = sum(ord(c) for c in name)
            p.copy_(torch.sin(torch.arange(p.numel(), dtype=torch.float32) * 0.37 + k).reshape(p.shape) * 0.5)
    return module

import random as _random
from collections import Counter

_EVENTS = ['meeting', 'party', 'lecture', 'match', 'concert', 'workshop']
_DAYS = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']
_PLACES = [['north', 'hall'], ['room', 'nine'], ['east', 'wing'], ['main', 'gym'], ['south', 'lobby'], ['blue', 'room']]
_PEOPLE = ['omar', 'anna', 'priya', 'lena', 'tom', 'ravi']
_QUESTIONS = {'when': ['when', 'is', 'it'], 'where': ['where', 'is', 'it'], 'who': ['who', 'leads', 'it'], 'cost': ['how', 'much', 'is', 'it']}
WORDS = ['<pad>', '[NONE]', '[SEP]', 'the', 'is', 'on', 'at', 'with', 'when', 'where', 'who', 'leads', 'how', 'much', 'it'] + \
    _EVENTS + _DAYS + sorted(set(w for p in _PLACES for w in p)) + _PEOPLE
stoi = {w: i for i, w in enumerate(WORDS)}
VOCAB_SIZE = len(WORDS)
MAX_LEN = 16

def _example(rng, answerable):
    event, day, place, person = rng.choice(_EVENTS), rng.choice(_DAYS), rng.choice(_PLACES), rng.choice(_PEOPLE)
    has_person = rng.random() < (0.6 if answerable else 0.4)
    when, where = ['on', day], ['at'] + place
    passage = ['the', event, 'is'] + (when + where if rng.random() < 0.5 else where + when) + (['with', person] if has_person else [])
    if answerable:
        kind = rng.choice(['when', 'where', 'who'] if has_person else ['when', 'where'])
    else:
        kind = 'cost' if has_person else rng.choice(['who', 'cost'])
    question = _QUESTIONS[kind]
    words = question + ['[SEP]'] + passage
    offset = len(question) + 1
    answer = {'when': [day], 'where': place, 'who': [person]}.get(kind) if answerable else None
    if answer is None:
        start = end = MAX_LEN - 1
    else:
        start = offset + passage.index(answer[0])
        end = start + len(answer) - 1
    return words, offset, start, end

def load_dataset(name):
    """'train', 'test', 'train_unanswerable' or 'test_unanswerable'. Returns ids (n, 16), passage_mask (n, 16),
    starts (n,), ends (n,) and the word lists. The last position always holds [NONE]; unanswerable rows have start = end = 15, that position."""
    n, seed, answerable = {'train': (400, 1, True), 'test': (200, 2, True),
                           'train_unanswerable': (150, 3, False), 'test_unanswerable': (100, 4, False)}[name]
    rng = _random.Random(seed)
    rows = [_example(rng, answerable) for _ in range(n)]
    ids = torch.tensor([[stoi[w] for w in r[0]] + [0] * (MAX_LEN - 1 - len(r[0])) + [stoi['[NONE]']] for r in rows])
    mask = torch.tensor([[r[1] <= i < len(r[0]) for i in range(MAX_LEN)] for r in rows])
    starts = torch.tensor([r[2] for r in rows])
    ends = torch.tensor([r[3] for r in rows])
    return ids, mask, starts, ends, [r[0] for r in rows]



# ---- Plotting outside QuiddityML: matplotlib versions of the plot helpers above ----
import matplotlib.pyplot as plt

_COLORS = ['#e8b44a', '#6ea8fe', '#ec7c6c', '#b49cff', '#ff8fc4', '#555555']
_LABEL_COLORS = ['#6ea8fe', '#e8b44a', '#ec7c6c', '#b49cff']
# Blue where a model says 0, amber where it says 1, as in the app.
from matplotlib.colors import LinearSegmentedColormap as _LSC
_BLUE_AMBER = _LSC.from_list('blue_amber', ['#6ea8fe', '#f4f1ea', '#e8b44a'])


def _np(t):
    """A tensor or list as a NumPy array."""
    if hasattr(t, 'detach'):
        t = t.detach()
    if hasattr(t, 'numpy'):
        return t.numpy()
    return np.asarray(t)


def _finish(ax, title):
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_points(X, y, title=''):
    X, y = _np(X), _np(y).reshape(-1)
    fig, ax = plt.subplots(figsize=(5, 4))
    for k in sorted(set(int(v) for v in y)):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=14, color=_LABEL_COLORS[k % 4], label=f'label {k}')
    ax.legend()
    _finish(ax, title)


def plot_boundary(model, X, y, title='', features=None, n=200):
    Xn, yn = _np(X), _np(y).reshape(-1)
    x0, x1 = Xn[:, 0].min() - 0.3, Xn[:, 0].max() + 0.3
    y0, y1 = Xn[:, 1].min() - 0.3, Xn[:, 1].max() + 0.3
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    G = torch.tensor(np.c_[gx.ravel(), gy.ravel()], dtype=torch.float32)
    if features is not None:
        G = features(G)
    with torch.no_grad():
        p = _np(model(G)).reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.contourf(gx, gy, p, levels=20, cmap=_BLUE_AMBER, alpha=0.55)
    for k in sorted(set(int(v) for v in yn)):
        m = yn == k
        ax.scatter(Xn[m, 0], Xn[m, 1], s=14, color=_LABEL_COLORS[k % 4], edgecolor='k', linewidth=0.3, label=f'label {k}')
    ax.legend()
    _finish(ax, title)


def plot_surface(loss_at, x_range, y_range, paths=None, minimum=None, title=''):
    (a0, a1), (b0, b1) = x_range, y_range
    gx, gy = np.meshgrid(np.linspace(a0, a1, 120), np.linspace(b0, b1, 120))
    z = np.vectorize(lambda u, v: float(loss_at(u, v)))(gx, gy)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.contourf(gx, gy, np.log1p(z), levels=30, cmap='plasma')
    for k, (label, path) in enumerate(paths or []):
        P = _np(path)
        ax.plot(P[:, 0], P[:, 1], '.-', color=['white', '#7fb8ff', '#ff8fc4', '#c9b6ff'][k % 4], label=label)
    if minimum is not None:
        ax.plot([minimum[0]], [minimum[1]], '*', color='white', markersize=14)
    ax.set_xlim(a0, a1)
    ax.set_ylim(b0, b1)
    if paths:
        ax.legend()
    _finish(ax, title)


def plot_curves(curves, title='', ylabel='loss', log=True):
    fig, ax = plt.subplots(figsize=(5, 4))
    for k, (label, values) in enumerate(curves):
        ax.plot(_np(values), color=_COLORS[k % 6], label=label)
    if log:
        ax.set_yscale('log')
    ax.set_xlabel('step')
    ax.set_ylabel(ylabel)
    ax.legend()
    _finish(ax, title)


def plot_lines(series, title='', xlabel='step', ylabel='', log=False, logx=False):
    fig, ax = plt.subplots(figsize=(5, 4))
    for k, item in enumerate(series):
        if len(item) == 2:
            label, ys = item
            ax.plot(_np(ys), color=_COLORS[k % 6], label=label)
        else:
            label, xs, ys = item
            ys = _np(ys)
            ax.plot(_np(list(xs))[:len(ys)], ys, color=_COLORS[k % 6], label=label)
    if log:
        ax.set_yscale('log')
    if logx:
        ax.set_xscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    _finish(ax, title)


def plot_fit(X, y, models=None, title=''):
    Xn, yn = _np(X).reshape(-1), _np(y).reshape(-1)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(Xn, yn, s=12, color='#9a96b8')
    xs = np.linspace(Xn.min(), Xn.max(), 50)
    for k, (label, model) in enumerate(models or []):
        a, b = slope_and_intercept(model)
        ax.plot(xs, a * xs + b, color=_COLORS[k % 6], label=label)
    if models:
        ax.legend()
    _finish(ax, title)


def plot_bars(categories, series, title='', ylabel='', log=False):
    fig, ax = plt.subplots(figsize=(5, 4))
    n = max(1, len(series))
    width = 0.8 / n
    for k, (label, values) in enumerate(series):
        xs = np.arange(len(categories)) + (k - (n - 1) / 2) * width
        ax.bar(xs, [float(v) for v in values], width, color=_COLORS[k % 6], label=label)
    ax.set_xticks(np.arange(len(categories)))
    ax.set_xticklabels([str(c) for c in categories])
    if log:
        ax.set_yscale('log')
    ax.set_ylabel(ylabel)
    if n > 1:
        ax.legend()
    _finish(ax, title)


def plot_images(images, captions=None, title='', bad=None):
    imgs = _np(images)
    count = imgs.shape[0]
    side = int(round(imgs[0].size ** 0.5))
    cols = min(count, 8)
    rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(1.2 * cols, 1.4 * rows), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        ax.axis('off')
        if k < count:
            ax.imshow(imgs[k].reshape(side, side), cmap='magma')
            if captions:
                ax.set_title(str(captions[k]), fontsize=8, color='#d9534f' if bad and bad[k] else 'black')
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()
