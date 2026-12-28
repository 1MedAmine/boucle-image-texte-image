"""Lance une étape complète du projet sur Kaggle avec une seule commande.

Dans un notebook Kaggle (GPU T4 x2, Internet activé), une seule cellule suffit :

    import glob
    r = glob.glob('/kaggle/input/**/kaggle_run.py', recursive=True)[0]
    !python {r} --etape 1

Inputs à ajouter au notebook :
- toutes les étapes : le dataset du code + le dataset CUB-200-2011 avec descriptions (ex. wenewone/cub2002011).
  Les données sont préparées automatiquement au début de chaque session (environ 5 min, résultat identique).
- étape 3 : + la sortie de l'étape 1 (et, pour reprendre, la sortie de la session de diffusion précédente)
- étape 4 : + les sorties des étapes 1 et 2
- étape 5 : + les sorties des étapes 1 à 4

Étapes :
  1 : GPU 0 = CLIP-CUB, CLIP juge, classifieur d'attributs | GPU 1 = VAE puis latents
  2 : GPU 0 = captioner mini-GPT | GPU 1 = captioner LSTM (baseline)
  3 : diffusion latente sur les 2 GPU (test express du multi-GPU, repli sur 1 GPU si besoin)
  4 : GPU 0 = SCST CIDEr + CLIP | GPU 1 = SCST CIDEr seul
  5 : GPU 0 = évaluation des captioners, boucle complète, puis contrôles | GPU 1 = évaluation du générateur
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.environ.get("CUBLOOP_KAGGLE_INPUT", "/kaggle/input")
WORK = os.environ.get("CUBLOOP_KAGGLE_WORKING", "/kaggle/working")
LOGS = os.path.join(WORK, "logs")
PY = os.environ.get("CUBLOOP_PYTHON", sys.executable)   # surchargeable pour les tests locaux
REQUIRED_GPUS = {1: 2, 2: 2, 3: 1, 4: 2, 5: 2}


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find(pattern, required=True, roots=(WORK, INPUT)):
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
        hits = [h for h in hits if "/code/" not in h.replace(os.sep, "/")]   # pas la copie du code
        if hits:
            say(f"trouvé {pattern} -> {hits[0]}")
            return hits[0]
    if required:
        raise SystemExit(f"ERREUR : {pattern} introuvable. Ajoute en input la sortie de l'étape qui le produit.")
    say(f"{pattern} : absent")
    return ""


def script(name):
    return os.path.join(CODE, "scripts", name)


def tail(path, n=3):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = [l.rstrip() for l in f if l.strip() and "Warning" not in l and "warn(" not in l]
        return lines[-n:]
    except OSError:
        return []


class Lane(threading.Thread):
    """Une file de commandes exécutées l'une après l'autre sur un GPU donné."""

    def __init__(self, gpu, jobs):
        super().__init__(daemon=True)
        self.gpu, self.jobs = gpu, jobs
        self.current, self.results = None, []

    def run(self):
        for name, cmd in self.jobs:
            self.current = name
            log = os.path.join(LOGS, f"{name}.log")
            env = dict(os.environ)
            if self.gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
            t0 = time.time()
            say(f"GPU {self.gpu} : début de {name} (log : {log})")
            with open(log, "w") as f:
                code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=CODE)
            dt = (time.time() - t0) / 60
            self.results.append((name, code, dt))
            if code == 0:
                say(f"GPU {self.gpu} : {name} terminé en {dt:.0f} min")
            else:
                say(f"GPU {self.gpu} : ÉCHEC de {name} (code {code}) après {dt:.0f} min. Fin du log :")
                for line in tail(log, 25):
                    print("    " + line, flush=True)
        self.current = None


def run_lanes(lanes, report_every_min=15):
    for lane in lanes:
        lane.start()
    last = time.time()
    while any(l.is_alive() for l in lanes):
        time.sleep(20)
        if time.time() - last > report_every_min * 60:
            last = time.time()
            for l in lanes:
                if l.current:
                    lines = tail(os.path.join(LOGS, f"{l.current}.log"), 2)
                    say(f"GPU {l.gpu} / {l.current} : " + (" | ".join(lines) if lines else "(démarrage)"))
    return [r for l in lanes for r in l.results]


def ensure_data():
    existing = find("cub_data/meta.pkl", required=False)
    if existing:
        return os.path.dirname(existing)
    out = os.path.join(WORK, "cub_data")
    say("préparation des données CUB (environ 5 min)")
    code = subprocess.call([PY, script("prepare_data.py"), "--input_root", INPUT, "--out_dir", out, "--workers", "4"],
                           cwd=CODE)
    if code != 0:
        raise SystemExit("ERREUR pendant la préparation des données : vérifie que le dataset CUB est bien en input.")
    with open(os.path.join(out, "summary.json")) as f:
        s = json.load(f)
    say(f"données prêtes : {s['splits']} | split {s['split_source']} | attributs {s['has_attributes']}")
    if s["split_source"].startswith("random"):
        say("ATTENTION : split standard introuvable (split aléatoire). Ajoute le dataset AttnGAN pour des FID comparables.")
    return out


def latest_ldm(required):
    prog = sorted(glob.glob(os.path.join(INPUT, "**", "ldm", "progress.json"), recursive=True),
                  key=lambda p: json.load(open(p))["step"])
    if not prog:
        if required:
            raise SystemExit("ERREUR : ajoute en input la dernière sortie de l'étape 3 (dossier ldm/).")
        return ""
    say(f"diffusion précédente : {prog[-1]} {json.load(open(prog[-1]))}")
    return os.path.dirname(prog[-1])


def etape1(D):
    w = WORK
    return [
        Lane(0, [("clip_main", [PY, script("train_clip.py"), "--data_dir", D, "--out_dir", f"{w}/clip_main",
                                "--variant", "main", "--workers", "2"]),
                 ("clip_judge", [PY, script("train_clip.py"), "--data_dir", D, "--out_dir", f"{w}/clip_judge",
                                 "--variant", "judge", "--seed", "1", "--workers", "2"]),
                 ("attr_clf", [PY, script("train_attr_classifier.py"), "--data_dir", D, "--out_dir",
                               f"{w}/attr_clf", "--workers", "2"])]),
        Lane(1, [("vae", [PY, script("train_vae.py"), "--data_dir", D, "--out_dir", f"{w}/vae", "--workers", "2"]),
                 ("latents", [PY, script("cache_latents.py"), "--data_dir", D, "--vae_ckpt", f"{w}/vae/vae.pt",
                              "--out", f"{w}/latents/latents.pt"])]),
    ]


def etape2(D):
    w = WORK
    return [
        Lane(0, [("cap_tf", [PY, script("train_captioner.py"), "--data_dir", D, "--out_dir", f"{w}/cap_tf",
                             "--arch", "transformer", "--workers", "2"])]),
        Lane(1, [("cap_lstm", [PY, script("train_captioner.py"), "--data_dir", D, "--out_dir", f"{w}/cap_lstm",
                               "--arch", "lstm", "--workers", "2"])]),
    ]


def etape3(D, n_gpu):
    clip, vae, lat = find("clip_main/best.pt"), find("vae/vae.pt"), find("latents/latents.pt")
    prev = latest_ldm(required=False)
    common = [script("train_ldm.py"), "--data_dir", D, "--latents", lat, "--clip_ckpt", clip, "--vae_ckpt", vae,
              "--workers", "2"]
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")   # réglage habituel pour 2 T4 sur Kaggle
    nproc = 1
    if n_gpu >= 2:
        say("test express du multi-GPU (2 à 3 min)")
        check = [PY, "-m", "torch.distributed.run", "--nproc_per_node=2"] + common + [
            "--out_dir", f"{WORK}/ddp_check", "--steps", "30", "--log_every", "10", "--sample_every", "1000000",
            "--snapshot_every", "0"]
        try:
            with open(os.path.join(LOGS, "ddp_check.log"), "w") as f:
                ok = subprocess.call(check, stdout=f, stderr=subprocess.STDOUT, cwd=CODE, timeout=900) == 0
        except subprocess.TimeoutExpired:
            ok = False
        nproc = 2 if ok else 1
        say("multi-GPU OK : entraînement sur 2 GPU" if ok else
            "multi-GPU indisponible : entraînement sur 1 GPU (voir logs/ddp_check.log)")
        shutil.rmtree(f"{WORK}/ddp_check", ignore_errors=True)
    cmd = [PY, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}"] + common + ["--out_dir", f"{WORK}/ldm"]
    if prev:
        cmd += ["--init_from", os.path.join(prev, "last.pt")]
    return [Lane(None, [("ldm", cmd)])]


def etape4(D):
    clip, cap = find("clip_main/best.pt"), find("cap_tf/best.pt")
    w = WORK
    return [
        Lane(0, [("scst_clip", [PY, script("train_scst.py"), "--data_dir", D, "--init_ckpt", cap, "--clip_ckpt", clip,
                                "--clip_weight", "5", "--out_dir", f"{w}/cap_scst", "--workers", "2"])]),
        Lane(1, [("scst_cider", [PY, script("train_scst.py"), "--data_dir", D, "--init_ckpt", cap, "--clip_weight",
                                 "0", "--out_dir", f"{w}/cap_scst_cider", "--workers", "2"])]),
    ]


def etape5(D, guidance_loop):
    clip, judge = find("clip_main/best.pt"), find("clip_judge/best.pt")
    attr, vae = find("attr_clf/best.pt"), find("vae/vae.pt")
    ldm = os.path.join(latest_ldm(required=True), "ldm_ema.pt")
    caps = {"lstm": find("cap_lstm/best.pt", False), "xe": find("cap_tf/best.pt", False),
            "scst": find("cap_scst_cider/best.pt", False), "scst_clip": find("cap_scst/best.pt", False)}
    caps = {k: v for k, v in caps.items() if v}
    if not caps:
        raise SystemExit("ERREUR : aucun captioner trouvé en input (sorties des étapes 2 et 4).")
    best = caps.get("scst_clip") or caps.get("scst") or caps.get("xe") or caps.get("lstm")
    w = WORK
    pick_w = (f"import json; r=json.load(open('{w}/eval_generator/metrics.json')); "
              "print(min(r, key=lambda x: x.get('FID', 1e9))['guidance'])")
    final_gen = ["bash", "-c",
                 f"W=$({PY} -c \"{pick_w}\") && echo \"meilleure guidance : $W\" && "
                 f"{PY} {script('eval_generator.py')} --data_dir {D} --ldm_ckpt {ldm} --vae_ckpt {vae} "
                 f"--clip_ckpt {clip} --judge_ckpt {judge} --guidance $W --num_images 10000 "
                 f"--out_dir {w}/eval_generator_final"]
    return [
        Lane(0, [("eval_captioner", [PY, script("eval_captioner.py"), "--data_dir", D, "--ckpts",
                                     ",".join(f"{k}={v}" for k, v in caps.items()), "--clip_ckpt", clip,
                                     "--out_dir", f"{w}/eval_captioner"]),
                 ("loop", [PY, script("run_loop.py"), "--data_dir", D, "--captioner_ckpt", best, "--clip_ckpt", clip,
                           "--ldm_ckpt", ldm, "--vae_ckpt", vae, "--judge_ckpt", judge, "--attr_ckpt", attr,
                           "--guidance", str(guidance_loop), "--max_images", "500", "--out_dir", f"{w}/loop"]),
                 ("reperes", [PY, script("reperes_boucle.py"), "--data_dir", D, "--judge_ckpt", judge, "--attr_ckpt",
                              attr, "--vae_ckpt", vae, "--loop_images", f"{w}/loop/images", "--out_dir", f"{w}/reperes"]),
                 ("memorisation", [PY, script("verifie_memorisation.py"), "--data_dir", D, "--images_dir",
                                   f"{w}/loop/images", "--judge_ckpt", judge, "--out_dir", f"{w}/memorisation"]),
                 ("analyse", [PY, script("analyse_boucle.py"), "--loop_dir", f"{w}/loop", "--captions_dir",
                              f"{w}/eval_captioner", "--out_dir", f"{w}/analyse"])]),
        Lane(1, [("eval_generator", [PY, script("eval_generator.py"), "--data_dir", D, "--ldm_ckpt", ldm,
                                     "--vae_ckpt", vae, "--clip_ckpt", clip, "--judge_ckpt", judge,
                                     "--guidance", "2,3,4,5", "--num_images", "3000",
                                     "--out_dir", f"{w}/eval_generator"]),
                 ("eval_generator_final", final_gen)]),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etape", type=int, required=True, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--guidance_loop", type=float, default=4.0)
    ap.add_argument("--skip_install", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("CUBLOOP_SESSION_START", str(time.time()))   # budget de 11 h 20 pour toute la session
    os.makedirs(LOGS, exist_ok=True)
    say(f"étape {args.etape} | code : {CODE}")

    try:
        import torch
        n_gpu = torch.cuda.device_count()
    except ImportError:
        n_gpu = 0
    say(f"{n_gpu} GPU détecté(s)")
    if os.environ.get("CUBLOOP_ALLOW_CPU") == "1":   # tests locaux uniquement
        n_gpu = max(n_gpu, REQUIRED_GPUS[args.etape])
    if n_gpu < REQUIRED_GPUS[args.etape]:
        raise SystemExit("ERREUR : il faut l'accélérateur « GPU T4 x2 » (Settings > Accelerator), "
                         "sinon un entraînement tournerait sur CPU et ne finirait jamais.")
    if not args.skip_install:
        say("installation des dépendances")
        subprocess.call([PY, "-m", "pip", "install", "-q", "-r", os.path.join(CODE, "requirements.txt")])

    D = ensure_data()
    lanes = {1: lambda: etape1(D), 2: lambda: etape2(D), 3: lambda: etape3(D, n_gpu), 4: lambda: etape4(D),
             5: lambda: etape5(D, args.guidance_loop)}[args.etape]()
    results = run_lanes(lanes)

    say("bilan :")
    for name, code, dt in results:
        print(f"    {name:22s} {'OK' if code == 0 else 'ÉCHEC (code ' + str(code) + ')'} en {dt:.0f} min", flush=True)
    for pattern in ("*/metrics.json", "ldm/progress.json", "loop/summary.json", "reperes/reperes.json",
                    "memorisation/memorisation.json", "analyse/analyse.json"):
        for p in sorted(glob.glob(os.path.join(WORK, pattern))):
            try:
                print(f"--- {os.path.relpath(p, WORK)}\n{open(p).read()[:1500]}", flush=True)
            except OSError:
                pass
    say("terminé. Pour l'étape suivante : ajoute la sortie de ce notebook en input (Add Input > Your Work > Notebooks).")


if __name__ == "__main__":
    main()
