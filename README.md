# SINGA-Easy: An Easy-to-Use Framework for MultiModal Analysis

ACM Multimedia 2021 · [Paper](https://doi.org/10.1145/3474085.3475176) · [arXiv](https://arxiv.org/abs/2108.02572) ·
[Try it in the browser](https://nlgithubwp.github.io/singa-easy/)

SINGA-Easy trains a deep learning model once and serves it at several sizes. When many requests arrive, it answers part of
them with smaller, faster versions of the same model, so that the answers fit into the time budget.

<p align="center">
  <img src="docs/overview.png" width="760" alt="Train once, slice on demand, plan for the time budget, serve">
</p>

1. **Train once.** With [model slicing](https://arxiv.org/abs/1904.01831), one set of weights holds several sub-models. A
   sub-model with slice rate 0.5 uses the first half of the channels of every layer.
2. **Slice on demand.** Switching to another sub-model takes no loading and no training. Each one has its own accuracy and speed.
3. **Schedule for the time budget.** For a request of $N$ mini-batches and a time budget $B$, the scheduler chooses how many
   mini-batches each sub-model processes, so that as many images as possible are answered correctly in time. It plans again before
   every mini-batch, with the time that is left.
4. **Correct the uncertain answers.** With [scheduling by image](docs/reproduce.md#7-appendix-scheduling-by-image), a small sub-model
   answers all images first. A larger one then corrects the least certain answers in the time that is left.

On the [web page](https://nlgithubwp.github.io/singa-easy/), you can change the size of the network for a chest X-ray, look at the
explanation of its answer, find objects in a picture, and serve a request within a time budget.

## Quick start

One GPU is enough, and only Miniconda has to be installed.

```bash
git clone https://github.com/NLGithubWP/singa-easy.git && cd singa-easy
scripts/setup_env.sh                 # Python environment in env/
scripts/get_data.sh                  # chest X-rays, CIFAR-10 and weights in data/
GPUS="0 1" experiments/run_all.sh    # training and serving tests
env/bin/python experiments/plot.py   # tables and figures
```

[`docs/reproduce.md`](docs/reproduce.md) describes the data, the training, the tests and the results.

The web page also runs on your own computer, with a trained network behind it. Then you can upload an X-ray or a picture,
and serve requests on your GPU. Requests that arrive at the same time wait in a [queue](src/request_queue.py) and share the GPU, and the
time in the queue counts:

```bash
env/bin/python -m src.server --run experiments/results/xray_wide      # http://localhost:8000
```

Slice your own network:

```python
from src.slicing import make_sliceable, set_rate, sliced_backward

rates = [1, 0.75, 0.5, 0.25]
model = make_sliceable(torchvision.models.resnet50(), rates)
sliced_backward(model, x, y, loss_function, len(rates), rng)      # gradients of one training step for all sub-models
set_rate(model, 2)                                                # from now on the model uses half of its channels
```

Choose the sub-models for a request:

```python
from src.scheduler import schedule

plan, effective_accuracy = schedule(accuracy, seconds, n_batches=500, budget=8)
```

## Repository

| Folder | Content |
|---|---|
| [`src/`](src) | the library: `slicing` (one network, several sizes), `scheduler`, `train`, `serve`, `request_queue` (many users at the same time), `server` (web interface), `explain/` (Grad-CAM, LIME, occlusion), `detect` (object detection), `methods/` (regularisation, uncertainty, label drift, self-paced learning) |
| [`examples/`](examples) | image classification with each of the methods, question answering with BERT |
| [`experiments/`](experiments) | the experiments, their results and figures |
| [`docs/`](docs) | the web page and [`reproduce.md`](docs/reproduce.md) |
| [`scripts/`](scripts) | environment, data, resource limits |
| [`tests/`](tests) | `env/bin/python -m unittest discover tests` |

## Citation

```bibtex
@inproceedings{xing2021singaeasy,
  title     = {SINGA-Easy: An Easy-to-Use Framework for MultiModal Analysis},
  author    = {Xing, Naili and Yeung, Sai Ho and Cai, Cheng-Hao and Ng, Teck Khim and Wang, Wei and Yang, Kaiyuan and Yang, Nan and Zhang, Meihui and Chen, Gang and Ooi, Beng Chin},
  booktitle = {Proceedings of the 29th ACM International Conference on Multimedia},
  pages     = {1293--1302},
  year      = {2021},
  doi       = {10.1145/3474085.3475176}
}
```

## License

[Apache License 2.0](LICENSE). Copyright 2017 NUS DBSystem Group.
