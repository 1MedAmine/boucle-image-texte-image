"""Aide pour l'entraînement distribué (DDP) sur les 2 T4 de Kaggle, lancé avec torchrun."""

import datetime
import os

import torch
import torch.distributed as dist


def init_distributed():
    """Retourne (rank, world_size, local_rank, device). Fonctionne aussi sans torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        # délai court : si la communication entre les 2 GPU bloque, on échoue vite au lieu d'attendre 30 min
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=10))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def is_dist():
    return dist.is_available() and dist.is_initialized()


def is_main():
    return (not is_dist()) or dist.get_rank() == 0


def barrier():
    if is_dist():
        dist.barrier()


def cleanup():
    if is_dist():
        dist.destroy_process_group()


def all_reduce_mean(value, device):
    t = torch.tensor(float(value), device=device)
    if is_dist():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= dist.get_world_size()
    return t.item()


def broadcast_flag(flag, device):
    """Partage une décision (ex. : budget de temps dépassé) entre les processus."""
    t = torch.tensor(1 if flag else 0, device=device)
    if is_dist():
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def check_communication(device):
    """Petit all_reduce au démarrage : vérifie tout de suite que les 2 GPU communiquent."""
    if is_dist():
        t = torch.ones(1, device=device)
        dist.all_reduce(t)
        return int(t.item())
    return 1


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def print0(*args, **kwargs):
    if is_main():
        kwargs.setdefault("flush", True)
        print(*args, **kwargs)
