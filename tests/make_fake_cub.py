"""Fabrique un faux CUB-200-2011 minuscule (mêmes fichiers, même arborescence) pour tester le pipeline.

    python tests/make_fake_cub.py --out /tmp/fake_input --classes 20 --per_class 12 --layout reed
"""

import argparse
import os
import pickle
import random

import numpy as np
from PIL import Image, ImageDraw

COLORS = {"red": (220, 40, 40), "blue": (40, 70, 220), "yellow": (235, 210, 40), "green": (40, 170, 70),
          "black": (20, 20, 20), "white": (240, 240, 240), "brown": (130, 80, 40), "grey": (128, 128, 128)}
PARTS = ["head", "wings", "belly", "tail", "crown"]
SIZES = ["small", "medium", "large"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/fake_input")
    ap.add_argument("--classes", type=int, default=20)
    ap.add_argument("--per_class", type=int, default=12)
    ap.add_argument("--layout", choices=["reed", "attngan"], default="reed")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    root = os.path.join(args.out, "cub-200-2011", "CUB_200_2011")
    text_root = os.path.join(args.out, "cub-200-2011", "text_c10" if args.layout == "reed" else "text")
    os.makedirs(os.path.join(root, "images"), exist_ok=True)
    os.makedirs(os.path.join(root, "attributes"), exist_ok=True)

    color_names = list(COLORS)
    images, labels, bboxes, classes, split, attr_lines = [], [], [], [], [], []
    keys_by_class = {}
    img_id = 0
    for c in range(args.classes):
        cname = f"{c + 1:03d}.Fake_bird_{c + 1}"
        classes.append(cname)
        body, wing = color_names[c % len(color_names)], color_names[(c * 3 + 1) % len(color_names)]
        os.makedirs(os.path.join(root, "images", cname), exist_ok=True)
        os.makedirs(os.path.join(text_root, cname), exist_ok=True)
        keys_by_class[cname] = []
        for k in range(args.per_class):
            img_id += 1
            fname = f"Fake_Bird_{c + 1}_{k:04d}_{img_id}"
            W, H = rng.randint(300, 420), rng.randint(260, 380)
            img = Image.new("RGB", (W, H), (rng.randint(150, 230), rng.randint(170, 240), rng.randint(150, 230)))
            d = ImageDraw.Draw(img)
            bw, bh = rng.randint(90, 160), rng.randint(70, 130)
            x, y = rng.randint(10, W - bw - 10), rng.randint(10, H - bh - 10)
            d.ellipse([x, y, x + bw, y + bh], fill=COLORS[body])
            d.polygon([(x + bw // 3, y + bh // 2), (x + bw // 2, y - 10), (x + 2 * bw // 3, y + bh // 2)], fill=COLORS[wing])
            d.ellipse([x + bw - 30, y - 15, x + bw + 5, y + 20], fill=COLORS[wing])
            rel = f"{cname}/{fname}.jpg"
            img.save(os.path.join(root, "images", rel), quality=92)
            images.append((img_id, rel))
            labels.append((img_id, c + 1))
            bboxes.append((img_id, x, y - 15, bw + 5, bh + 15))
            split.append((img_id, rng.randint(0, 1)))
            keys_by_class[cname].append(f"{cname}/{fname}")
            caps = []
            for _ in range(10):
                size = rng.choice(SIZES)
                part = rng.choice(PARTS)
                caps.append(f"this {size} bird has a {body} body and {wing} {part}, with a short beak.")
            with open(os.path.join(text_root, cname, fname + ".txt"), "w") as f:
                f.write("\n".join(caps) + "\n")
            for a in range(1, 313):
                attr_lines.append(f"{img_id} {a} {rng.randint(0, 1)} {rng.randint(1, 4)} {rng.randint(1, 30)}")

    def write(name, rows):
        with open(os.path.join(root, name), "w") as f:
            for r in rows:
                f.write(" ".join(str(v) for v in r) + "\n")

    write("images.txt", images)
    write("image_class_labels.txt", labels)
    write("bounding_boxes.txt", bboxes)
    write("train_test_split.txt", split)
    write("classes.txt", [(i + 1, n) for i, n in enumerate(classes)])
    with open(os.path.join(root, "attributes", "image_attribute_labels.txt"), "w") as f:
        f.write("\n".join(attr_lines) + "\n")
    with open(os.path.join(os.path.dirname(root), "attributes.txt"), "w") as f:
        for a in range(312):
            f.write(f"{a + 1} has_{PARTS[a % 5]}_color::{color_names[a % 8]}\n")

    n_test = max(1, args.classes // 4)
    test_classes = classes[-n_test:]
    if args.layout == "reed":
        with open(os.path.join(os.path.dirname(root), "testclasses.txt"), "w") as f:
            f.write("\n".join(test_classes) + "\n")
        with open(os.path.join(os.path.dirname(root), "trainvalclasses.txt"), "w") as f:
            f.write("\n".join(classes[:-n_test]) + "\n")
    else:
        for sp, cls in (("train", classes[:-n_test]), ("test", test_classes)):
            os.makedirs(os.path.join(args.out, "cub-200-2011", sp), exist_ok=True)
            with open(os.path.join(args.out, "cub-200-2011", sp, "filenames.pickle"), "wb") as f:
                pickle.dump([k for c in cls for k in keys_by_class[c]], f, protocol=2)
    print(f"faux CUB écrit dans {args.out} ({img_id} images, {args.classes} espèces, layout {args.layout})")


if __name__ == "__main__":
    np.random.seed(0)
    main()
