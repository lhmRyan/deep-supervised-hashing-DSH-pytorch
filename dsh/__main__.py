import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import BalancedBatchSampler, SIZES, load_dataset
from .model import DSH, hashing_loss
from .retrieval import retrieval_metrics


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def device_for(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    cuda_available = torch.cuda.is_available()
    device = torch.device(("cuda" if cuda_available else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda" and not cuda_available:
        raise ValueError("CUDA was requested but is unavailable; check the GPU, driver and PyTorch build")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {device.index} is not visible to PyTorch")
    return device


def image_batch(images, device, channels_last):
    memory_format = torch.channels_last if channels_last else torch.contiguous_format
    return images.to(device, non_blocking=True, memory_format=memory_format)


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = DSH(bits=state["bits"], image_size=SIZES[state["dataset"]])
    model.load_state_dict(state["model"])
    return model.to(device), state["dataset"]


def save_model(path, model, dataset, step):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "dataset": dataset,
                "bits": model.bits, "step": step}, path)


def learning_rate(dataset, finetune, base, step):
    if finetune:
        return base * 0.6 ** (step // 4000)
    if dataset == "nuswide":
        return base * 0.6 ** (step // 20000)
    return base * 0.1 ** (int(step >= 60000) + int(step >= 65000))


@torch.inference_mode()
def test_loss(model, loader, device, args):
    model.eval()
    losses = []
    try:
        for images, labels in loader:
            images = image_batch(images, device, args.channels_last)
            labels = labels.to(device, non_blocking=True)
            losses.append(hashing_loss(model(images), labels, args.margin, args.tradeoff))
        return torch.stack(losses).mean().item()
    finally:
        model.train()


def train(args):
    if args.batch_size < 2 or args.workers < 0 or min(args.save_every, args.test_interval) < 0:
        raise ValueError("training needs batch size >= 2 and nonnegative workers/save/test intervals")
    if args.balance_classes and args.dataset != "cifar10":
        raise ValueError("class-balanced sampling is only available for CIFAR-10")
    for value, name in ((args.lr, "lr"), (args.margin, "margin"), (args.tradeoff, "tradeoff")):
        if value is not None and (not np.isfinite(value) or value < 0 or (name != "tradeoff" and value == 0)):
            raise ValueError(f"invalid --{name}: {value}")
    device = device_for(args)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    dataset = load_dataset(args.dataset, args.root, args.train_list,
                           split="train", training=True, download=args.download)
    loader_options = {"num_workers": args.workers, "pin_memory": device.type == "cuda",
                      "persistent_workers": args.workers > 0}
    if args.balance_classes:
        sampler = BalancedBatchSampler(dataset.targets, args.batch_size, args.balance_classes, args.seed)
        loader = DataLoader(dataset, batch_sampler=sampler, **loader_options)
    else:
        sampler = None
        if args.dataset == "nuswide":
            # convert_imageset --shuffle shuffled once, before writing the training LMDB.
            generator = torch.Generator().manual_seed(args.seed)
            sampler = torch.randperm(len(dataset), generator=generator).tolist()
        loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                            drop_last=True, **loader_options)
    if not len(loader):
        raise ValueError("dataset is smaller than a full batch; reduce --batch-size")
    test_loader = None
    if args.test_interval:
        test_set = load_dataset(args.dataset, args.test_root or args.root, args.test_list,
                                split="test", download=args.download)
        test_loader = DataLoader(test_set, batch_size=100, drop_last=True, num_workers=0,
                                 pin_memory=device.type == "cuda")
        if not len(test_loader):
            raise ValueError("periodic testing requires at least one full batch of 100 test images")
    finetune = args.init is not None
    bits = args.bits or (24 if finetune else 12)
    model = DSH(bits, SIZES[args.dataset]).to(device)
    if args.channels_last:
        model.to(memory_format=torch.channels_last)
    if finetune:
        source, source_dataset = load_model(args.init, "cpu")
        if SIZES[source_dataset] != SIZES[args.dataset]:
            raise ValueError("fine tuning requires a checkpoint with the same input size")
        backbone = {key: value for key, value in source.state_dict().items() if not key.startswith("ip1.")}
        model.load_state_dict(backbone, strict=False)
    base = args.lr if args.lr is not None else (0.0001 if finetune else 0.001)
    steps = args.steps or (30000 if finetune else {"cifar10": 70000, "nuswide": 150000}[args.dataset])
    groups = []
    for name, param in model.named_parameters():
        bias = name.endswith(".bias")
        mult = 2 if bias else 1
        if finetune and name.startswith("ip1."):
            mult *= 10
        groups.append({"params": [param], "lr": base * mult, "lr_mult": mult,
                       "weight_decay": 0.0 if bias else 0.004})
    optimizer = torch.optim.SGD(groups, lr=base, momentum=0.9)
    it = iter(loader)
    running = 0.0
    logged = 0
    model.train()
    for step in range(1, steps + 1):
        try:
            images, labels = next(it)
        except StopIteration:
            it = iter(loader)
            images, labels = next(it)
        images = image_batch(images, device, args.channels_last)
        labels = labels.to(device, non_blocking=True)
        rate = learning_rate(args.dataset, finetune, base, step - 1)
        for group in optimizer.param_groups:
            new_rate = rate * group["lr_mult"]
            if group["lr"] != new_rate:
                # Caffe's momentum accumulates updates already multiplied by their step LR.
                for param in group["params"]:
                    buf = optimizer.state[param].get("momentum_buffer")
                    if buf is not None and new_rate > 0:
                        buf.mul_(group["lr"] / new_rate)
                group["lr"] = new_rate
        optimizer.zero_grad(set_to_none=True)
        loss = hashing_loss(model(images), labels, args.margin, args.tradeoff,
                            caffe_gradient=not args.autograd_loss)
        loss.backward()
        optimizer.step()
        running += loss.detach().item()
        logged += 1
        if step % args.log_every == 0 or step == steps:
            print(f"step {step}/{steps}  loss={running / logged:.6f}  lr={rate:g}", flush=True)
            running = 0.0
            logged = 0
        if args.save_every and step % args.save_every == 0 and step < steps:
            name = f"{args.output.stem}_step{step}{args.output.suffix}"
            save_model(args.output.with_name(name), model, args.dataset, step)
        if test_loader is not None and step % args.test_interval == 0:
            print(f"test step {step}/{steps}  loss={test_loss(model, test_loader, device, args):.6f}  "
                  f"batches={len(test_loader)}", flush=True)
    save_model(args.output, model, args.dataset, steps)
    print(f"Checkpoint: {args.output}")


@torch.inference_mode()
def extract(args):
    if args.workers < 0:
        raise ValueError("--workers must be nonnegative")
    device = device_for(args)
    model, kind = load_model(args.checkpoint, device)
    if args.channels_last:
        model.to(memory_format=torch.channels_last)
    dataset = load_dataset(kind, args.root, args.list, split=args.split, download=args.download)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
    model.eval()
    codes, labels = [], []
    for images, target in loader:
        codes.append(model(image_batch(images, device, args.channels_last)).cpu().numpy())
        labels.append(target.numpy())
    codes, labels = np.concatenate(codes), np.concatenate(labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez_compressed(stream, codes=codes, binary=(codes >= 0).astype(np.uint8), labels=labels)
    if args.legacy_dir:
        args.legacy_dir.mkdir(parents=True, exist_ok=True)
        codes.astype("<f4").tofile(args.legacy_dir / "code.dat")
        labels.astype("<f4").tofile(args.legacy_dir / "label.dat")
    print(f"Exported {len(codes)} images × {model.bits} bits: {args.output}")


def evaluate(args):
    with np.load(args.query, allow_pickle=False) as query:
        options = {"exclude_self": args.exclude_self, "top_k": args.top_k,
                   "chunk_size": args.chunk_size}
        if args.database is None:
            metrics = retrieval_metrics(query, **options)
        else:
            with np.load(args.database, allow_pickle=False) as database:
                metrics = retrieval_metrics(query, database, **options)
    result = json.dumps(metrics, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


def add_data_options(parser, batch_size):
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true", help="download torchvision CIFAR-10")
    parser.add_argument("--batch-size", type=positive, default=batch_size)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--threads", type=positive, help="PyTorch CPU thread count")
    parser.add_argument("--channels-last", action="store_true", help="use channels-last memory layout")


def main():
    parser = argparse.ArgumentParser(description="Deep Supervised Hashing in PyTorch")
    commands = parser.add_subparsers(required=True)
    training = commands.add_parser("train", help="train or fine tune")
    add_data_options(training, 200)
    training.add_argument("--dataset", choices=SIZES, default="cifar10")
    training.add_argument("--train-list", type=Path)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--init", type=Path, help="PyTorch checkpoint; reinitialize the hash head")
    training.add_argument("--bits", type=positive)
    training.add_argument("--steps", type=positive)
    training.add_argument("--lr", type=float)
    training.add_argument("--margin", type=float)
    training.add_argument("--tradeoff", type=float, default=0.01)
    training.add_argument("--autograd-loss", action="store_true", help="differentiate the forward value directly")
    training.add_argument("--balance-classes", type=positive)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--log-every", type=positive, default=100)
    training.add_argument("--save-every", type=int, default=10000, help="0 saves only the final checkpoint")
    training.add_argument("--test-interval", type=int, default=0, help="report test loss every N steps (0 disables)")
    training.add_argument("--test-root", type=Path, help="defaults to --root")
    training.add_argument("--test-list", type=Path, help="test image manifest, when using image lists")
    training.set_defaults(func=train)

    extraction = commands.add_parser("extract", help="extract real and binary hash codes")
    add_data_options(extraction, 100)
    extraction.add_argument("--checkpoint", type=Path, required=True)
    extraction.add_argument("--list", type=Path, help="manifest listing image paths relative to --root")
    extraction.add_argument("--split", choices=("train", "test"), default="test")
    extraction.add_argument("--output", type=Path, required=True)
    extraction.add_argument("--legacy-dir", type=Path, help="also export Caffe-style raw .dat files")
    extraction.set_defaults(func=extract)

    evaluation = commands.add_parser("eval", help="evaluate Hamming retrieval")
    evaluation.add_argument("--query", type=Path, required=True)
    evaluation.add_argument("--database", type=Path)
    evaluation.add_argument("--exclude-self", action="store_true")
    evaluation.add_argument("--top-k", type=positive, default=10)
    evaluation.add_argument("--chunk-size", type=positive, default=64)
    evaluation.add_argument("--output", type=Path)
    evaluation.set_defaults(func=evaluate)
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
