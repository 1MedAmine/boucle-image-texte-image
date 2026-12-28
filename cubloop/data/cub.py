"""Lecture de CUB-200-2011 et des descriptions de Reed et al., quel que soit le dataset Kaggle attaché.

On cherche automatiquement, sous un dossier racine (par défaut /kaggle/input) :
- CUB_200_2011 : images.txt, images/, bounding_boxes.txt, image_class_labels.txt, classes.txt,
  attributes/image_attribute_labels.txt (+ attributes.txt pour les noms)
- les descriptions : dossier text_c10/ (Reed) ou text/ (AttnGAN), un .txt de 10 lignes par image,
  ou à défaut captions.pickle (AttnGAN)
- le split texte -> image standard (150 espèces train / 50 test) : train/filenames.pickle et
  test/filenames.pickle (AttnGAN), ou trainvalclasses.txt / testclasses.txt (Reed)
"""

import os
import pickle
import warnings

import numpy as np
from PIL import Image

from .vocab import tokenize

N_ATTRIBUTES = 312


# ----------------------------------------------------------------------------- découverte

def _walk_find(root, predicate, max_depth=7):
    root = os.path.abspath(root)
    base_depth = root.rstrip(os.sep).count(os.sep)
    hits = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        depth = dirpath.count(os.sep) - base_depth
        if depth > max_depth:
            dirnames[:] = []
            continue
        dirnames.sort()
        if predicate(dirpath, dirnames, filenames):
            hits.append(dirpath)
    return hits


def _is_caption_dir(dirpath, dirnames, filenames):
    name = os.path.basename(dirpath)
    if name not in ("text_c10", "text"):
        return False
    class_dirs = [d for d in dirnames if len(d) > 4 and d[:3].isdigit() and d[3] == "."]
    if len(class_dirs) < 10:
        return False
    sample = os.path.join(dirpath, class_dirs[0])
    try:
        return any(f.endswith(".txt") for f in os.listdir(sample))
    except OSError:
        return False


def discover(input_root):
    """Retourne un dict de chemins. Lève une erreur claire si l'essentiel manque."""
    paths = {}
    cub_hits = _walk_find(input_root, lambda d, dn, fn: "images.txt" in fn and "images" in dn)
    if not cub_hits:
        # repli : dataset réorganisé en dossiers d'espèces (001.Xxx/*.jpg) sans les fichiers d'annotation
        img_hits = _walk_find(input_root, _is_image_class_root)
        if not img_hits:
            raise FileNotFoundError(
                f"Impossible de trouver CUB_200_2011 (images.txt + dossier images/) sous {input_root}. "
                "Attache un dataset Kaggle qui contient CUB_200_2011.")
        warnings.warn("images.txt introuvable : images lues dossier par dossier, SANS boîtes englobantes "
                      "(recadrage central) ni attributs. Ajoute si possible le CUB_200_2011 complet en input.")
        paths["cub_root"] = None
        paths["images_root"] = img_hits[0]
        for name in ("images.txt", "bounding_boxes.txt", "image_class_labels.txt", "classes.txt",
                     "train_test_split.txt", "image_attribute_labels.txt", "attributes.txt"):
            paths[name] = None
        root = None
    else:
        paths["cub_root"] = cub_hits[0]
        paths["images_root"] = os.path.join(cub_hits[0], "images")
        root = paths["cub_root"]
    if root is not None:
        _fill_cub_files(paths, root)
    _fill_text_and_split(paths, input_root)
    return paths


def _is_image_class_root(dirpath, dirnames, filenames):
    class_dirs = [d for d in dirnames if len(d) > 4 and d[:3].isdigit() and d[3] == "."]
    if len(class_dirs) < 100:
        return False
    try:
        return any(f.lower().endswith((".jpg", ".jpeg", ".png")) for f in os.listdir(os.path.join(dirpath, class_dirs[0])))
    except OSError:
        return False


def _fill_cub_files(paths, root):
    for name in ("images.txt", "bounding_boxes.txt", "image_class_labels.txt", "classes.txt",
                 "train_test_split.txt"):
        p = os.path.join(root, name)
        paths[name] = p if os.path.isfile(p) else None
    attr = os.path.join(root, "attributes", "image_attribute_labels.txt")
    paths["image_attribute_labels.txt"] = attr if os.path.isfile(attr) else None
    # attributes.txt est parfois à côté de CUB_200_2011, parfois dedans
    paths["attributes.txt"] = None
    for cand in (os.path.join(root, "attributes.txt"), os.path.join(root, "attributes", "attributes.txt"),
                 os.path.join(os.path.dirname(root), "attributes.txt")):
        if os.path.isfile(cand):
            paths["attributes.txt"] = cand
            break


def _fill_text_and_split(paths, input_root):
    cap_hits = _walk_find(input_root, _is_caption_dir)
    paths["text_dir"] = cap_hits[0] if cap_hits else None

    pk_train = _walk_find(input_root, lambda d, dn, fn: os.path.basename(d) == "train" and "filenames.pickle" in fn)
    pk_test = _walk_find(input_root, lambda d, dn, fn: os.path.basename(d) == "test" and "filenames.pickle" in fn)
    paths["filenames_train"] = os.path.join(pk_train[0], "filenames.pickle") if pk_train else None
    paths["filenames_test"] = os.path.join(pk_test[0], "filenames.pickle") if pk_test else None

    cls_hits = _walk_find(input_root, lambda d, dn, fn: "testclasses.txt" in fn and
                          ("trainvalclasses.txt" in fn or "trainclasses.txt" in fn))
    if cls_hits:
        d = cls_hits[0]
        paths["testclasses.txt"] = os.path.join(d, "testclasses.txt")
        tv = os.path.join(d, "trainvalclasses.txt")
        paths["trainvalclasses.txt"] = tv if os.path.isfile(tv) else os.path.join(d, "trainclasses.txt")
    else:
        paths["testclasses.txt"] = paths["trainvalclasses.txt"] = None

    cp_hits = _walk_find(input_root, lambda d, dn, fn: "captions.pickle" in fn)
    paths["captions.pickle"] = os.path.join(cp_hits[0], "captions.pickle") if cp_hits else None


# ----------------------------------------------------------------------------- métadonnées

def _read_table(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                rows.append(parts)
    return rows


def load_records(paths):
    """Une entrée par image : clé, chemin, espèce, boîte englobante, attributs."""
    if paths.get("images.txt") is None:
        return _records_from_folders(paths["images_root"])
    root = paths["cub_root"]
    images = {int(r[0]): r[1] for r in _read_table(paths["images.txt"])}
    labels = {int(r[0]): int(r[1]) - 1 for r in _read_table(paths["image_class_labels.txt"])} \
        if paths.get("image_class_labels.txt") else {}
    bboxes = {int(r[0]): tuple(float(x) for x in r[1:5]) for r in _read_table(paths["bounding_boxes.txt"])} \
        if paths.get("bounding_boxes.txt") else {}
    classes = {int(r[0]) - 1: r[1] for r in _read_table(paths["classes.txt"])} if paths.get("classes.txt") else {}

    attrs = cert = None
    if paths.get("image_attribute_labels.txt"):
        n_img = max(images)
        attrs = np.zeros((n_img + 1, N_ATTRIBUTES), dtype=np.uint8)
        cert = np.zeros((n_img + 1, N_ATTRIBUTES), dtype=np.uint8)
        with open(paths["image_attribute_labels.txt"], "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 4:
                    continue
                img_id, attr_id, present, certainty = (int(p) for p in parts[:4])
                if 1 <= attr_id <= N_ATTRIBUTES and img_id <= n_img:
                    attrs[img_id, attr_id - 1] = present
                    cert[img_id, attr_id - 1] = certainty

    records = []
    for img_id in sorted(images):
        rel = images[img_id]
        key = os.path.splitext(rel)[0]
        class_dir = rel.split("/")[0]
        cid = labels.get(img_id, int(class_dir.split(".")[0]) - 1)
        rec = {
            "img_id": img_id,
            "key": key,
            "path": os.path.join(root, "images", rel),
            "class_id": cid,
            "class_name": classes.get(cid, class_dir),
            "bbox": bboxes.get(img_id),
        }
        if attrs is not None:
            rec["attrs"] = attrs[img_id].copy()
            rec["attr_cert"] = cert[img_id].copy()
        records.append(rec)
    return records


def _records_from_folders(images_root):
    records = []
    img_id = 0
    for class_dir in sorted(d for d in os.listdir(images_root) if len(d) > 4 and d[:3].isdigit() and d[3] == "."):
        for f in sorted(os.listdir(os.path.join(images_root, class_dir))):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img_id += 1
            records.append({"img_id": img_id, "key": f"{class_dir}/{os.path.splitext(f)[0]}",
                            "path": os.path.join(images_root, class_dir, f), "class_id": int(class_dir[:3]) - 1,
                            "class_name": class_dir, "bbox": None})
    return records


def load_attribute_names(paths):
    if not paths.get("attributes.txt"):
        return [f"attr_{i + 1}" for i in range(N_ATTRIBUTES)]
    names = [r[1] for r in _read_table(paths["attributes.txt"])]
    return names if len(names) == N_ATTRIBUTES else [f"attr_{i + 1}" for i in range(N_ATTRIBUTES)]


def _pickle_load(path):
    with open(path, "rb") as f:
        try:
            return pickle.load(f, encoding="latin1")
        except TypeError:
            return pickle.load(f)


def load_captions(paths, records, max_captions=10):
    """Remplit rec['captions'] (liste de listes de mots). Source : text_c10/text ou captions.pickle."""
    missing = 0
    if paths.get("text_dir"):
        for rec in records:
            p = os.path.join(paths["text_dir"], rec["key"] + ".txt")
            caps = []
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        toks = tokenize(line)
                        if toks:
                            caps.append(toks)
                        if len(caps) >= max_captions:
                            break
            if not caps:
                missing += 1
            rec["captions"] = caps
    elif paths.get("captions.pickle") and paths.get("filenames_train") and paths.get("filenames_test"):
        data = _pickle_load(paths["captions.pickle"])
        train_caps, test_caps, ixtoword = data[0], data[1], data[2]
        by_key = {}
        for split_file, caps in ((paths["filenames_train"], train_caps), (paths["filenames_test"], test_caps)):
            names = _pickle_load(split_file)
            per = max(1, len(caps) // max(1, len(names)))
            for i, name in enumerate(names):
                lst = []
                for c in caps[i * per:(i + 1) * per]:
                    words = [ixtoword[int(w)] for w in c if int(w) != 0 and int(w) in ixtoword]
                    if words:
                        lst.append(words)
                by_key[name] = lst
        for rec in records:
            rec["captions"] = by_key.get(rec["key"], [])
            if not rec["captions"]:
                missing += 1
    else:
        raise FileNotFoundError(
            "Descriptions introuvables : il faut le dossier text_c10/ (Reed) ou text/ (AttnGAN), "
            "ou captions.pickle + filenames.pickle. Attache le dataset CUB avec descriptions.")
    if missing:
        warnings.warn(f"{missing} images n'ont aucune description : elles seront ignorées.")
    return records


def assign_split(paths, records, seed=0, val_fraction=0.05):
    """Split texte -> image standard (espèces disjointes), puis un petit val pris dans le train."""
    source = None
    if paths.get("filenames_train") and paths.get("filenames_test"):
        train_keys = set(_pickle_load(paths["filenames_train"]))
        test_keys = set(_pickle_load(paths["filenames_test"]))
        for rec in records:
            rec["split"] = "test" if rec["key"] in test_keys else ("train" if rec["key"] in train_keys else None)
        source = "attngan_filenames_pickle"
    elif paths.get("testclasses.txt") and paths.get("trainvalclasses.txt"):
        # correspondance par numéro d'espèce (001 à 200) et non par nom : 4 noms de Reed diffèrent de ceux des
        # dossiers d'images de CUB (009.Brewers_Blackbird contre 009.Brewer_Blackbird, 023, 098, 180)
        with open(paths["testclasses.txt"], encoding="utf-8-sig") as f:
            test_classes = {int(l.strip().split(".")[0]) for l in f if l.strip()}
        for rec in records:
            rec["split"] = "test" if int(rec["key"].split("/")[0].split(".")[0]) in test_classes else "train"
        found = {int(rec["key"].split("/")[0].split(".")[0]) for rec in records if rec["split"] == "test"}
        if found != test_classes:
            warnings.warn(f"{len(test_classes - found)} espèces de testclasses.txt sans image : "
                          f"{sorted(test_classes - found)}")
        source = "reed_class_lists"
    else:
        rng = np.random.RandomState(seed)
        class_ids = sorted({r["class_id"] for r in records})
        test_classes = set(rng.permutation(class_ids)[:50].tolist())
        for rec in records:
            rec["split"] = "test" if rec["class_id"] in test_classes else "train"
        source = f"random_class_split_seed{seed}"
        warnings.warn("Fichiers de split standard introuvables : split aléatoire 150/50 espèces (seed fixe). "
                      "Les FID ne seront pas strictement comparables à DF-GAN / VQ-Diffusion.")
    rng = np.random.RandomState(seed + 1)
    train_idx = [i for i, r in enumerate(records) if r["split"] == "train"]
    n_val = int(round(len(train_idx) * val_fraction))
    for i in rng.permutation(train_idx)[:n_val]:
        records[i]["split"] = "val"
    return source


# ----------------------------------------------------------------------------- images

def crop_bbox(img: Image.Image, bbox):
    """Recadrage StackGAN / AttnGAN : carré de côté 1,5 x max(w, h) centré sur l'oiseau."""
    width, height = img.size
    if bbox is None:
        s = min(width, height)
        left, top = (width - s) // 2, (height - s) // 2
        return img.crop((left, top, left + s, top + s))
    x, y, w, h = bbox
    r = int(max(w, h) * 0.75)
    cx, cy = int((2 * x + w) / 2), int((2 * y + h) / 2)
    y1, y2 = max(0, cy - r), min(height, cy + r)
    x1, x2 = max(0, cx - r), min(width, cx + r)
    return img.crop((x1, y1, x2, y2))


def load_and_crop(path, bbox, size=256):
    img = Image.open(path).convert("RGB")
    img = crop_bbox(img, bbox)
    img = img.resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def load_custom_image(path, size=256):
    """Pour des images externes (sans boîte englobante) : recadrage carré central."""
    img = Image.open(path).convert("RGB")
    img = crop_bbox(img, None).resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)
