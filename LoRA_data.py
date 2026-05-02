import contextlib
import os
import random
import warnings
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import torch
from munch import Munch
from pandas import DataFrame
from torch import nn
from torchvision.models import googlenet

from fedlab.contrib.algorithm.basic_clien_v2 import LoRASerialClientTrainer
from fedlab.contrib.algorithm.basic_server import SyncServerHandler_LoRA
from fedlab.contrib.dataset.pathological_mnist import PathologicalCIFAR10_v1
from fedlab.models.GoogleNet import GoogleNetLoss
from fedlab.models.GoogleNet_Feature import CIFARFeatureExtractor
from fedlab.models.LeNet import LeNet5
from fedlab.utils.functional import evaluate, setup_seed


PRETRAINED_GOOGLE_NET = (
    "/home/kemove/ymx_versions/Fed_LoRA_training_final_0207/"
    "datasets/CINIC10/googlenet_cinic10.pth"
)


def build_args() -> Munch:
    args = Munch()
    args.total_client = 20
    args.com_round = 200
    args.sample_ratio = 0.2
    args.batch_size = 200
    args.epochs = 2
    args.lr = 0.0005
    args.alg = "fedavg"

    args.seed = 0
    args.local_epochs = 3
    args.local_lr = 0.001

    args.use_googlenet_loss = True
    args.aux_weight = 0.2

    args.min_rank = 6
    args.max_rank = 12
    args.lora_alpha = 12
    args.lora_strategy = "factorized"
    return args


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def fuse_lora_into_model(
    model: nn.Module,
    lora_ab_dict: dict | None,
    *,
    include_conv: bool = True,
    allow_autotranspose: bool = True,
    device: torch.device | None = None,
    clone: bool = True,
) -> nn.Module:
    if lora_ab_dict is None or len(lora_ab_dict) == 0:
        return deepcopy(model.module if isinstance(model, nn.DataParallel) else model) if clone else model

    base = model.module if isinstance(model, nn.DataParallel) else model
    fused = deepcopy(base) if clone else base
    if device is not None:
        fused = fused.to(device)

    modules = dict(fused.named_modules())

    def pick_key(k: str) -> str | None:
        if k in lora_ab_dict:
            return k
        alt = k.replace(".", "_")
        return alt if alt in lora_ab_dict else None

    with torch.no_grad():
        for name, m in modules.items():
            is_linear = isinstance(m, nn.Linear)
            is_conv = include_conv and isinstance(m, nn.Conv2d)
            if not (is_linear or is_conv) or not hasattr(m, "weight"):
                continue

            key = pick_key(name)
            if key is None:
                continue

            payload = lora_ab_dict.get(key)
            if not isinstance(payload, dict) or "AB" not in payload or payload["AB"] is None:
                continue

            weight = m.weight
            delta = payload["AB"].to(device=weight.device, dtype=weight.dtype)
            if is_linear:
                if delta.shape != weight.shape and allow_autotranspose and delta.ndim == 2 and delta.t().shape == weight.shape:
                    delta = delta.t().contiguous()
            elif is_conv:
                if delta.shape != weight.shape and allow_autotranspose and delta.ndim == 4:
                    if delta.permute(1, 0, 2, 3).shape == weight.shape:
                        delta = delta.permute(1, 0, 2, 3).contiguous()

            if delta.shape != weight.shape:
                warnings.warn(f"[fuse_lora] shape mismatch at {name}: delta{tuple(delta.shape)} vs W{tuple(weight.shape)}; skip.")
                continue

            weight.add_(delta)

    return fused


@contextlib.contextmanager
def apply_lora_ab_temporarily(
    model: nn.Module,
    lora_ab_dict: dict | None,
    include_conv: bool = True,
    allow_autotranspose: bool = True,
):
    if not lora_ab_dict:
        yield
        return

    mdl = model.module if isinstance(model, nn.DataParallel) else model
    modules = dict(mdl.named_modules())
    backups = {}

    def pick_key(k):
        return k if k in lora_ab_dict else k.replace(".", "_")

    try:
        with torch.no_grad():
            for name, m in modules.items():
                is_linear = isinstance(m, nn.Linear)
                is_conv = include_conv and isinstance(m, nn.Conv2d)
                if not (is_linear or is_conv) or not hasattr(m, "weight"):
                    continue

                key = pick_key(name)
                if key not in lora_ab_dict:
                    continue
                payload = lora_ab_dict[key]
                if not isinstance(payload, dict) or "AB" not in payload or payload["AB"] is None:
                    continue

                weight = m.weight
                delta = payload["AB"].to(device=weight.device, dtype=weight.dtype)
                if is_linear:
                    if delta.shape != weight.shape and allow_autotranspose and delta.ndim == 2 and delta.t().shape == weight.shape:
                        delta = delta.t().contiguous()
                elif is_conv:
                    if delta.shape != weight.shape and allow_autotranspose and delta.ndim == 4:
                        if delta.permute(1, 0, 2, 3).shape == weight.shape:
                            delta = delta.permute(1, 0, 2, 3).contiguous()

                if delta.shape != weight.shape:
                    warnings.warn(f"[apply_lora] shape mismatch at {name}: delta{tuple(delta.shape)} vs W{tuple(weight.shape)}; skip.")
                    continue

                backups[name] = (
                    weight.data.clone(),
                    m.bias.data.clone() if getattr(m, "bias", None) is not None else None,
                )
                weight.data.add_(delta)

        yield

    finally:
        with torch.no_grad():
            for name, m in modules.items():
                if name not in backups:
                    continue
                weight_backup, bias_backup = backups[name]
                m.weight.data.copy_(weight_backup)
                if getattr(m, "bias", None) is not None and bias_backup is not None:
                    m.bias.data.copy_(bias_backup)


def evaluate_multiple_clients(client_ids, trainer, criterion, cifar):
    accuracies = []
    losses = []
    for client_id in client_ids:
        client_test_loader = cifar.get_dataloader(id=client_id, type="test", batch_size=256, shuffle=False)
        local_model = trainer._client_local_models.get(client_id)
        loss_local, acc_local = evaluate(local_model, criterion, client_test_loader)
        accuracies.append(acc_local)
        losses.append(loss_local)

    average_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0
    average_loss = sum(losses) / len(losses) if losses else 0
    return average_accuracy, average_loss, accuracies, losses


def reset_linear_layer(layer: nn.Linear) -> None:
    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def build_models(device: torch.device) -> tuple[nn.Module, nn.Module]:
    local_model = LeNet5().to(device)

    global_model = googlenet(weights=None, aux_logits=True)
    global_model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    global_model.transform_input = False
    global_model.fc = nn.Linear(1024, 10)
    if global_model.aux1 is not None:
        global_model.aux1.fc2 = nn.Linear(1024, 10)
    if global_model.aux2 is not None:
        global_model.aux2.fc2 = nn.Linear(1024, 10)

    state_dict = torch.load(PRETRAINED_GOOGLE_NET, map_location="cpu")
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    global_model.load_state_dict(state_dict, strict=True)

    reset_linear_layer(global_model.fc)
    if global_model.aux1 is not None:
        reset_linear_layer(global_model.aux1.fc2)
    if global_model.aux2 is not None:
        reset_linear_layer(global_model.aux2.fc2)

    return global_model.to(device), local_model


def build_trainer(args, device, global_model, local_model, extractor):
    handler = SyncServerHandler_LoRA(
        model=global_model,
        num_clients=args.total_client,
        global_round=args.com_round,
        sample_ratio=args.sample_ratio,
    )

    trainer = LoRASerialClientTrainer(
        global_model=global_model,
        local_model=local_model,
        num_clients=args.total_client,
        cuda=True,
        device=device,
        extractor=extractor,
        min_rank=args.min_rank,
        max_rank=args.max_rank,
        lora_alpha=args.lora_alpha,
        param_strategy=args.lora_strategy,
        use_googlenet_loss=args.use_googlenet_loss,
        aux_weight=args.aux_weight,
    )
    trainer.setup_optim(args.epochs, args.batch_size, args.lr)
    trainer.setup_optim_local(args.local_epochs, args.batch_size, args.local_lr)

    generator = torch.Generator(device="cpu").manual_seed(2025)
    trainer.client_resources = {
        cid: int(torch.randint(1, 6, (1,), generator=generator).item())
        for cid in range(args.total_client)
    }
    return handler, trainer


def build_cifar(args, extractor):
    cifar = PathologicalCIFAR10_v1(
        root="./datasets/CIFAR10/",
        path="./datasets/CIFAR10/pathcifar10",
        num_clients=args.total_client,
        enhancer=extractor,
        partition="dirichlet",
        alpha=10.0,
        global_frac=0.03,
        preprocess=True,
        personal_expand=5.0,
        personal_min=2500,
        extras_replace=True,
        balance_extras=True,
    )
    cifar.preprocess(download=True)
    return cifar


def prepare_extractor(device, current_global):
    extractor = CIFARFeatureExtractor(pretrained_path=PRETRAINED_GOOGLE_NET).to(device)
    dev = next(current_global.parameters()).device
    extractor.teacher_model = current_global
    extractor.teacher_device = dev
    extractor.to(dev)
    extractor.eval()
    return extractor, dev


def train(args, handler, trainer, cifar, extractor, dev):
    google_test_loader = cifar.get_dataloader(type="global_test", batch_size=256, shuffle=False)
    global_criterion = GoogleNetLoss(aux_weight=args.aux_weight)
    local_criterion = nn.CrossEntropyLoss()

    metrics = {
        "round": [],
        "global_acc": [],
        "global_loss": [],
        "local_acc": [],
        "local_loss": [],
    }

    for round_num in range(args.com_round):
        print(f"\n=== Round {round_num} ===")

        sampled_clients = handler.sample_clients(round_num)
        trainer.local_process(
            handler.downlink_package,
            sampled_clients,
            local_id_list=list(range(handler.num_clients)),
        )

        for pack in trainer.uplink_package:
            handler.load(pack)

        current_global = handler._model.module if isinstance(handler._model, nn.DataParallel) else handler._model
        new_teacher = fuse_lora_into_model(
            current_global,
            getattr(handler, "_agg_lora", None),
            device=dev,
            clone=True,
        )
        extractor.sync_from_teacher(new_teacher, device=dev, freeze=True)

        with apply_lora_ab_temporarily(current_global, getattr(handler, "_agg_lora", None)):
            loss_global, acc_global = evaluate(current_global, global_criterion, google_test_loader)

        local_ids = list(range(handler.num_clients))
        acc_local, loss_local, _, _ = evaluate_multiple_clients(local_ids, trainer, local_criterion, cifar)

        metrics["round"].append(round_num)
        metrics["global_acc"].append(acc_global)
        metrics["global_loss"].append(loss_global)
        metrics["local_acc"].append(acc_local)
        metrics["local_loss"].append(loss_local)

        print(f"Global Model Accuracy: {acc_global:.4f}")
        print(f"Local Model Accuracy: {acc_local:.4f}")
        print(f"Local test Loss: {loss_local:.4f}")

    return metrics


def save_metrics(metrics):
    plot_specs = [
        ("global_acc2.png", "global_acc", "red", "global_acc_2"),
        ("global_loss2.png", "global_loss", "red", "global_loss_2"),
        ("local_acc2.png", "local_acc", "blue", "local_acc_2"),
        ("local_loss2.png", "local_loss", "red", "local_loss_2"),
    ]
    for filename, key, color, label in plot_specs:
        plt.figure()
        plt.plot(metrics["round"], metrics[key], color=color, label=label)
        plt.legend()
        plt.savefig(filename, dpi=300)

    DataFrame(
        {
            "number": metrics["round"],
            "value1": metrics["global_acc"],
            "value2": metrics["global_loss"],
            "value3": metrics["local_acc"],
            "value4": metrics["local_loss"],
        }
    ).to_excel("acc_loss_v2.xlsx", index=False)


def main():
    args = build_args()
    set_all_seeds(42)
    setup_seed(args.seed)

    device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
    global_model, local_model = build_models(device)
    extractor, dev = prepare_extractor(device, global_model)
    handler, trainer = build_trainer(args, device, global_model, local_model, extractor)
    cifar = build_cifar(args, extractor)
    trainer.setup_dataset(cifar)

    metrics = train(args, handler, trainer, cifar, extractor, dev)
    save_metrics(metrics)


if __name__ == "__main__":
    main()
