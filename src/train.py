"""Train a sliceable ResNet-50.

    python -m src.train --dataset xray --out experiments/results/xray_paper

The default settings are those of the paper. The output folder gets log.csv (test accuracy of every sub-model after
every epoch), config.json, the predictions for the test set and the weights last.pt and best_on_test.pt.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # needed for deterministic training
import numpy as np
import torch
from torch.nn import functional as F

from .data import load_dataset, test_tensors, train_loader
from .networks import RATES, build
from .slicing import set_rate, sliced_backward

SETTINGS = {
    "xray": dict(epochs=300, batch=64, lr=0.1, steps=(0.3, 0.6, 0.9)),       # lr / 10 after these parts of the epochs
    "cifar10": dict(epochs=100, batch=128, lr=0.1, steps=(0.5, 0.75)),
}


@torch.inference_mode()
def predict_all(model, images, n_rates, batch=128):
    """Predicted class of every image for every sub-model: array [sub-model, image]."""
    model.eval()
    predictions = []
    for index in range(n_rates):
        set_rate(model, index)
        classes = [model(x.cuda(non_blocking=True)).argmax(1) for x in images.split(batch)]
        predictions.append(torch.cat(classes).cpu())
    return torch.stack(predictions).numpy()


def train_epoch(model, loader, optimizer, n_rates, rng, max_steps=None):
    """One pass over the training data; returns the mean loss of the trained sub-models."""
    model.train()
    loss_sum, count = 0.0, 0
    for step, (x, y) in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        optimizer.zero_grad(set_to_none=True)
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        for loss in sliced_backward(model, x, y, F.cross_entropy, n_rates, rng):
            loss_sum += loss
            count += 1
        optimizer.step()
    mean = float(loss_sum) / count
    if not np.isfinite(mean):
        raise RuntimeError("the training loss is not finite")
    return mean


def save_atomically(state, path):
    """An interrupted run never leaves half a file."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=SETTINGS, required=True)
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--rates", type=float, nargs="+", default=RATES, help="slice rates, largest first")
    parser.add_argument("--pretrained", action="store_true", help="start from ImageNet weights (X-ray)")
    parser.add_argument("--epochs", type=int, help="default: as in the paper")
    parser.add_argument("--lr", type=float, help="learning rate; default: as in the paper")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6, help="processes that load the data")
    parser.add_argument("--max-steps", type=int, help="end every epoch early, for a quick test")
    return parser.parse_args()


def main():
    args = parse_arguments()
    settings = dict(SETTINGS[args.dataset])
    settings["epochs"] = args.epochs or settings["epochs"]
    settings["lr"] = args.lr or settings["lr"]
    rates, epochs = args.rates, settings["epochs"]
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(args.seed)

    train_set, test_set = load_dataset(args.dataset, "train"), load_dataset(args.dataset, "test")
    loader = train_loader(train_set, settings["batch"], args.seed, args.workers)
    images, labels, order = test_tensors(test_set)
    images, labels = images.pin_memory(), labels.numpy()

    model = build(args.dataset, rates, pretrained=args.pretrained).cuda()
    optimizer = torch.optim.SGD(model.parameters(), settings["lr"], momentum=0.9, weight_decay=1e-4, nesterov=True)
    milestones = [int(epochs * part) for part in settings["steps"]]
    lr_schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)

    config = dict(dataset=args.dataset, seed=args.seed, rates=rates, pretrained=args.pretrained, **settings,
                  max_steps=args.max_steps, train_images=len(train_set), test_images=len(test_set),
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  parameters=sum(p.numel() for p in model.parameters()))
    (args.out / "config.json").write_text(json.dumps(config, indent=1))

    best = -1.0
    with open(args.out / "log.csv", "w", buffering=1) as log:
        log.write("epoch,lr,train_loss," + ",".join(f"test_acc_{rate}" for rate in rates) + ",seconds\n")
        for epoch in range(epochs):
            start, lr = time.time(), optimizer.param_groups[0]["lr"]
            loss = train_epoch(model, loader, optimizer, len(rates), rng, args.max_steps)
            lr_schedule.step()
            predictions = predict_all(model, images, len(rates))
            accuracy = (predictions == labels).mean(1)
            columns = ",".join(f"{a:.6f}" for a in accuracy)
            log.write(f"{epoch},{lr:.6g},{loss:.6f},{columns},{time.time() - start:.1f}\n")

            state = dict(model=model.state_dict(), epoch=epoch, acc=accuracy.tolist(), config=config)
            is_best, is_last = accuracy[0] >= best, epoch == epochs - 1
            best = max(best, accuracy[0])
            for name in ["last", "best_on_test"] if is_best else ["last"]:
                if name == "best_on_test" or is_last or epoch % 10 == 9:
                    save_atomically(state, args.out / f"{name}.pt")
                np.savez_compressed(args.out / f"pred_{name}.npz", pred=predictions, label=labels, image=order,
                                    epoch=epoch, part=np.array(test_set.part)[order])
    print("done", args.out, "last epoch:", dict(zip(rates, accuracy.round(4).tolist())))


if __name__ == "__main__":
    main()
