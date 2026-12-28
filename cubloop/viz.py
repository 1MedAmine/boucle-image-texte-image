"""Figures : lignes « image d'entrée | description | image régénérée »."""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _img(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        if x.ndim == 3 and x.shape[0] == 3:
            x = x.permute(1, 2, 0)
        x = x.numpy()
    return np.asarray(x, dtype=np.uint8)


def save_loop_figure(rows, path, title=None):
    """rows : liste de dicts {input, pred_caption, gen_pred, gt_caption (optionnel), gen_gt (optionnel)}."""
    has_gt = any(r.get("gen_gt") is not None for r in rows)
    ncols = 5 if has_gt else 3
    fig, axes = plt.subplots(len(rows), ncols, figsize=(3.0 * ncols, 3.0 * len(rows)), squeeze=False)
    heads = ["image d'entrée", "description prédite", "régénérée (prédite)"]
    if has_gt:
        heads += ["description humaine", "régénérée (humaine)"]
    for r, row in enumerate(rows):
        cells = [("img", row["input"]), ("txt", row["pred_caption"]), ("img", row["gen_pred"])]
        if has_gt:
            cells += [("txt", row.get("gt_caption", "")), ("img", row.get("gen_gt"))]
        for c, (kind, val) in enumerate(cells):
            ax = axes[r, c]
            ax.axis("off")
            if r == 0:
                ax.set_title(heads[c], fontsize=10)
            if kind == "img" and val is not None:
                ax.imshow(_img(val))
            elif kind == "txt":
                ax.text(0.02, 0.5, "\n".join(textwrap.wrap(val, 28)), fontsize=9, va="center", ha="left",
                        transform=ax.transAxes)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_grid_with_captions(images, captions, path, ncols=4):
    n = len(images)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.6 * nrows), squeeze=False)
    for k in range(nrows * ncols):
        ax = axes[k // ncols, k % ncols]
        ax.axis("off")
        if k < n:
            ax.imshow(_img(images[k]))
            ax.set_title("\n".join(textwrap.wrap(captions[k], 34)[:3]), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
