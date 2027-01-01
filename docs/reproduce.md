# Reproducing the experiments

We have released a new version of SINGA-Easy, based on the latest PyTorch, and ran the experiments again on a newer GPU (NVIDIA RTX 3090).
The results therefore differ from the numbers in the paper, but the main conclusions are the same.

This page covers the experiments of the [SINGA-Easy paper](https://arxiv.org/abs/2108.02572) (ACM MM 2021): elastic serving on X-ray and
CIFAR-10 (Table 3, Figures 7 and 8), explanations and object detection (Figure 9), and scalability (Figure 10). A ResNet-50 is trained once with model slicing, and a scheduler
chooses which sub-models answer a request within its time budget. Everything runs with local scripts; neither Kubernetes nor
the SINGA-Auto platform is needed.

Contents: [1. Setup](#1-setup) · [2. Run everything](#2-run-everything) · [3. Step by step](#3-step-by-step) ·
[4. The online scheduler](#4-the-online-scheduler) · [5. Results](#5-results) · [6. Notes](#6-notes) ·
[7. Appendix: scheduling by image](#7-appendix-scheduling-by-image) ·
[8. Appendix: comparison with other systems](#8-appendix-comparison-with-other-systems) · [9. Appendix: several models](#9-appendix-several-models) ·
[10. Appendix: distributed tuning](#10-appendix-distributed-tuning)

## 1. Setup

You need Linux, one NVIDIA GPU with 10 GB of memory, 24 GB of free main memory, about 8 GB of disk, and
[Miniconda](https://docs.anaconda.com/miniconda/).

```bash
git clone https://github.com/NLGithubWP/singa-easy.git && cd singa-easy
scripts/setup_env.sh        # Python environment in env/ (6 GB)
scripts/get_data.sh         # data/: the two datasets and the weights (1.7 GB)
```

`get_data.sh` downloads these files and checks their SHA-256 or MD5 sums:

| Data | Content | Source | Folder |
|---|---|---|---|
| Chest X-ray | 5,216 training images; 624 test and 16 validation images, used together for testing (640) | [Hugging Face](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia), fixed revision | `data/xray_raw/` |
| CIFAR-10 | 50,000 training and 10,000 test images | [cs.toronto.edu](https://www.cs.toronto.edu/~kriz/cifar.html) | `data/cifar10/` |
| ResNet-50 weights | trained on ImageNet, `resnet50-0676ba61.pth` | torchvision | `data/resnet50/` |
| Faster R-CNN weights | trained on COCO, for object detection | torchvision | `data/detector/` |

Another folder can be given with `DATA_DIR=<folder>`. The files are used as they are;
[`src/data.py`](../src/data.py) reads them and does the preprocessing:

| | Training | Test |
|---|---|---|
| Chest X-ray | random crop to 224 × 224, random horizontal flip | resize to 256, centre crop 224 × 224 |
| CIFAR-10 | 4 pixels of padding, random crop to 32 × 32, random horizontal flip | none |

Load a dataset in Python:

```python
from src.data import load_dataset, test_tensors
train = load_dataset("xray", "train")         # a PyTorch Dataset; also "cifar10"
image, label = train[0]                       # 3 x 224 x 224 tensor, 0 = normal, 1 = pneumonia
x, y, order = test_tensors(load_dataset("xray", "test"))
```

## 2. Run everything

```bash
GPUS="0 1" experiments/run_all.sh    # all training runs and measurements, one job per GPU at a time
env/bin/python experiments/plot.py   # tables and figures, in experiments/results/summary/
```

On one RTX 3090, training takes about 2 hours for X-ray with the paper's settings, 40 minutes for each of the two other X-ray
models and 1.6 hours for CIFAR-10. The serving tests take 15 to 60 minutes per model, the scalability tests 12 minutes.

Finished jobs are skipped, so the script can be started again after an interruption. Every job runs through
`scripts/limited.sh`, which gives it 8 CPU cores at the lowest priority, 24 GB of memory and one idle GPU. Timing jobs
start only when the load of the machine is low.

**Skip the training.** The [trained weights](https://github.com/NLGithubWP/singa-easy/releases/tag/weights) can be downloaded (264 MB).
`run_all.sh` then starts with the serving tests.

```bash
curl -LO https://github.com/NLGithubWP/singa-easy/releases/download/weights/singa-easy-weights.tar.gz
tar -xzf singa-easy-weights.tar.gz
```

## 3. Step by step

**Train.** One run trains all sub-models. Every step adds the gradients of the largest, the smallest and one random
sub-model in between.

```bash
# settings of the paper
env/bin/python -m src.train --dataset xray    --out experiments/results/xray_paper       # 300 epochs, batch 64, lr 0.1
env/bin/python -m src.train --dataset cifar10 --out experiments/results/cifar10          # 100 epochs, batch 128, lr 0.1
# start from ImageNet weights
env/bin/python -m src.train --dataset xray --pretrained --lr 0.01 --epochs 100 --out experiments/results/xray_pretrained
# slice rates that lie further apart
env/bin/python -m src.train --dataset xray --pretrained --lr 0.01 --epochs 100 --rates 1 0.5 0.25 0.125 --out experiments/results/xray_wide
```

SGD with Nesterov momentum 0.9 and weight decay 1e-4; the learning rate is divided by 10 after 30, 60 and 90 % of the
epochs (X-ray) or 50 and 75 % (CIFAR-10). Each run writes `log.csv` (test accuracy of every sub-model after every epoch),
`config.json`, the predictions, and the weights `last.pt` and `best_on_test.pt`.

**Test and serve.** This measures the accuracy $p_i$ and the time $t_i$ of each sub-model, then sends requests of
different sizes, each with a time budget of 8 s.

```bash
env/bin/python -m src.serve --run experiments/results/xray_paper --out experiments/results/serving_xray_paper
env/bin/python -m src.serve --run experiments/results/xray_wide  --out experiments/results/serving_xray_wide --batch 64 --no-forward --loads 50 100 200 300 400 600 800
```

| File | Content |
|---|---|
| `info.json` | accuracy and time of each sub-model |
| `model.csv`, `schedule.csv` | forward time of the sub-models and of the scheduler's mix (Fig. 8) |
| `budget.csv` | requests served with a real time budget: every sub-model alone, `scheduler` (one plan for the whole request), `online` (section 4) and `image` (section 7) (Fig. 7b) |

*Effective accuracy* is the metric of the paper: the share of all images of a request that are answered correctly before
the time budget. An image that is late counts as wrong.

**Other experiments.** Several workers for training jobs (Fig. 10), several models on several GPUs, and the comparison with Clipper and Model-Switching:

```bash
env/bin/python experiments/scalability_training.py --workers 1 2 4 8 16
env/bin/python experiments/scalability_serving.py --run experiments/results/xray_wide --serving experiments/results/serving_xray_wide --gpus 1 2
env/bin/python experiments/baselines.py --run experiments/results/xray_wide --serving experiments/results/serving_xray_wide
```

**Web page.** `src.server` serves the page with a trained network behind it. With `--export` it writes the recorded answers that the
[public page](https://nlgithubwp.github.io/singa-easy/) and Figure 5 use:

```bash
env/bin/python -m src.server --run experiments/results/xray_wide            # http://localhost:8000
env/bin/python -m src.server --run experiments/results/xray_wide --export   # writes docs/app/data.json
```

**Check the code.** Slicing, the schedulers (against brute force and in simulated requests), the classifier, the explanations and the
page:

```bash
env/bin/python -m unittest discover tests
```

## 4. The online scheduler

For a request of $N$ mini-batches and a time budget $B$ (the deadline $D$ of the paper), the scheduler solves the
problem of the paper:

$$\max \frac{1}{N}\sum_i n_i p_i \quad \text{s.t.} \quad \sum_i n_i t_i \le B,\; \sum_i n_i \le N$$

where $n_i$ is the number of mini-batches for sub-model $i$, $p_i$ its accuracy and $t_i$ its time per mini-batch.
`OnlineScheduler` in [`src/scheduler.py`](../src/scheduler.py) extends it, so that the plan follows the real
speed of the GPU while the request is served:

1. **Measured speed.** A factor $c$ corrects the times $t_i$: $c \leftarrow (1-\alpha)\,c + \alpha\, t^{\text{measured}}/t_i$, with
   $\alpha = 0.1$.
2. **New plan before every mini-batch**, for the mini-batches and the time that are left, less a reserve of 0.5 % of the
   budget. An optimal plan uses at most two sub-models, so all pairs are tried; this takes about 10 µs.
3. **Small sub-models first**, so that large ones are still left at the end and can be replaced by small ones.

## 5. Results

**Sub-models.** Accuracy after the last epoch, and time of the forward pass for one mini-batch of 32 images on an RTX 3090.

<table align="center">
<tr><th><sub>Slice rate</sub></th><th><sub>X-ray accuracy</sub></th><th><sub>X-ray time</sub></th><th><sub>CIFAR-10 accuracy</sub></th><th><sub>CIFAR-10 time</sub></th><th><sub>CIFAR-10 time, batch 512</sub></th></tr>
<tr><td align="center"><sub>1</sub></td><td align="center"><sub>86.72 %</sub></td><td align="center"><sub>24.15 ms</sub></td><td align="center"><sub>89.84 %</sub></td><td align="center"><sub>6.35 ms</sub></td><td align="center"><sub>26.24 ms</sub></td></tr>
<tr><td align="center"><sub>0.75</sub></td><td align="center"><sub>86.56 %</sub></td><td align="center"><sub>16.91 ms</sub></td><td align="center"><sub>89.30 %</sub></td><td align="center"><sub>7.13 ms</sub></td><td align="center"><sub>20.29 ms</sub></td></tr>
<tr><td align="center"><sub>0.5</sub></td><td align="center"><sub>84.84 %</sub></td><td align="center"><sub>10.56 ms</sub></td><td align="center"><sub>87.34 %</sub></td><td align="center"><sub>7.28 ms</sub></td><td align="center"><sub>13.97 ms</sub></td></tr>
<tr><td align="center"><sub>0.25</sub></td><td align="center"><sub>83.75 %</sub></td><td align="center"><sub>5.61 ms</sub></td><td align="center"><sub>82.85 %</sub></td><td align="center"><sub>6.86 ms</sub></td><td align="center"><sub>7.51 ms</sub></td></tr>
</table>
<p align="center"><sub><b>Table 1.</b> Accuracy and inference time of the sliced ResNet-50 (<code>experiments/results/summary/table3.csv</code>).</sub></p>

On X-ray, the smallest sub-model is 4.3 times as fast as the full one and loses 3 points of accuracy. The CIFAR-10 network is so
small that 32 images do not fill the GPU; with 512 images per mini-batch the time falls with the slice rate.

**Scheduling.** X-ray requests of 32 to 64,000 images with a time budget of 8 s.

<p align="center">
  <img src="../experiments/results/summary/serving.png" width="680" alt="Inference time, throughput and total time of the sub-models and of the scheduler">
  <br><sub><b>Figure 1.</b> Time per mini-batch, throughput and total time. The scheduler raises the throughput with the size of the request, so that the total time stays within the budget.</sub>
</p>

<p align="center">
  <img src="../experiments/results/summary/plan.png" width="440" alt="Mini-batches per sub-model for each request size">
  <br><sub><b>Figure 2.</b> Sub-models chosen by the scheduler. Small requests use the full model; larger ones use smaller sub-models.</sub>
</p>

**Effective accuracy with a real time budget.** Each request really runs on the GPU for up to 8 s, once with every sub-model alone and once
with the scheduler of section 4. The network in (a) uses the paper's settings; (b) starts from ImageNet weights; (c) also has slice
rates that lie further apart.

<p align="center">
  <img src="../experiments/results/summary/budget.png" width="760" alt="Effective accuracy of every sub-model and of the scheduler for three networks">
  <br><sub><b>Figure 3.</b> Share of all images that are answered correctly within 8 s.</sub>
</p>

The table shows the mean over the request sizes for which the full network is too slow and the smallest sub-model is not. "Best single"
picks the best sub-model for every size separately.

<table align="center">
<tr><th><sub>Network</sub></th><th><sub>Sizes</sub></th><th><sub>Best single</sub></th><th><sub>Scheduler</sub></th><th><sub>Gain (points)</sub></th></tr>
<tr><td align="center"><sub>(a) Trained from scratch</sub></td><td align="center"><sub>10</sub></td><td align="center"><sub>84.69 %</sub></td><td align="center"><sub>85.09 %</sub></td><td align="center"><sub>+0.41</sub></td></tr>
<tr><td align="center"><sub>(b) From ImageNet weights</sub></td><td align="center"><sub>9</sub></td><td align="center"><sub>87.52 %</sub></td><td align="center"><sub>87.89 %</sub></td><td align="center"><sub>+0.37</sub></td></tr>
<tr><td align="center"><sub>(c) Wider slice rates</sub></td><td align="center"><sub>14</sub></td><td align="center"><sub>87.65 %</sub></td><td align="center"><sub>89.65 %</sub></td><td align="center"><sub>+2.00</sub></td></tr>
</table>
<p align="center"><sub><b>Table 2.</b> Mean effective accuracy of the best single sub-model and of the scheduler (<code>experiments/results/summary/summary.csv</code>).</sub></p>

In this range, the scheduler is as good as the best single sub-model or better, for every request size (within 0.02 points). It gains up to
1.2, 0.9 and 5.2 points in (a), (b) and (c). The gain is largest in (c), where the full network is almost 6 points more accurate than every
smaller sub-model. For small requests, the full network or the most accurate sub-model is fast enough, and there is nothing to gain. For
the largest requests, even the smallest sub-model is too slow. The scheduler then uses only this one, and the differences to it, between
−1.1 and +3.0 points, come from the varying speed of the machine.

[Section 7](#7-appendix-scheduling-by-image) extends the scheduler and raises the effective accuracy further.

**Several workers.** 64 training jobs with random hyper-parameters (a multi-layer perceptron on 1,000 images of 50 × 50 pixels) are shared
by 1 to 16 workers with one CPU core each. [Section 10](#10-appendix-distributed-tuning) describes how the workers tune together.

<p align="center">
  <img src="../experiments/results/summary/scalability.png" width="380" alt="Time for 64 training jobs on 1 to 16 workers">
  <br><sub><b>Figure 4.</b> Time for all training jobs, and how many times faster than one worker.</sub>
</p>

Eight workers finish the jobs in 40 s instead of 218 s, 5.5 times as fast as one worker. With 16 workers the time only falls to 37 s.

**Explanations and object detection.** For an X-ray, Grad-CAM and LIME mark the regions behind the answer. For food pictures, a Faster
R-CNN finds the objects. The [web page](https://nlgithubwp.github.io/singa-easy/) shows more examples.

<p align="center">
  <img src="../experiments/results/summary/explain.png" width="760" alt="X-ray with Grad-CAM and LIME, and food pictures with detected objects">
  <br><sub><b>Figure 5.</b> Explanations of the X-ray network, and detected objects.</sub>
</p>

## 6. Notes

- **One run.** Every model was trained once with seed 0 and every request was served once. The X-ray test set has 640
  images, so one point of accuracy is about 6 images.
- **Accuracy $p_i$** and the curves of section 7 are taken from the test set.
- **Left out.** Other programs were running on the machine during some of the measurements. Request sizes with mini-batches that took over 10 %
  longer than usual were served again with all methods, or left out: 3,840 images in (a); 3,200, 20,800, 24,000, 28,800, 35,200 and 44,800
  images in (b).
- **Dataset.** The X-ray images are the paediatric pneumonia set of Kermany et al.
- **Versions.** The results were measured with PyTorch 2.7.1 and CUDA 11.8 on an RTX 3090. `setup_env.sh` installs the newest versions; the tests
  also pass with PyTorch 2.16. An older GPU driver may need an [older PyTorch](https://pytorch.org/get-started/previous-versions/).
- **Explanations** show what the network used, not where a disease is. The network and the page are for research only.
- **Weights.** With the paper's settings the network is trained from scratch; `--pretrained` starts from ImageNet weights.

## 7. Appendix: scheduling by image

The scheduler of the paper decides how many mini-batches each sub-model gets, but not which images. All images of a request count the same.
A small sub-model, however, is sure about most images and unsure about a few, and its probabilities show which ones. `ImageScheduler`
uses this:

1. **Draft.** A small sub-model $j$ answers all $N$ mini-batches. From then on, every image has an answer.
2. **Sort.** The images are sorted by the probability of their predicted class. This needs no extra computation.
3. **Correct.** Until the time budget is used up, a larger sub-model $i$ answers the least certain images again and replaces the first answer.

There is no threshold to tune: the time that is left determines how many images are corrected. If the GPU is slower than expected, fewer
images are corrected, but none is lost. The pair $(i, j)$ is chosen from curves measured once on calibration images: the accuracy after a share
of the least certain images has been corrected. If no pair is expected to beat the online scheduler, the request is served with that one.

### Analysis

**Two sub-models are enough.** Without the integer condition, the problem in section 4 is a linear program with two constraints, so it has an optimal
solution with at most two $n_i > 0$. Rounding the number of mini-batches of the larger one down keeps the plan within the budget and costs less than
$(p_i - p_j)/N$. This is why the online scheduler only compares pairs of
sub-models and needs no integer solver.

**Which images to correct.** Let $g(x)$ be the probability that sub-model $i$ is right about image $x$ minus the probability that $j$ is right. Correcting a
set of images raises the expected number of correct answers by the sum of their $g(x)$. If there is time for $k$ images, the best choice is
the $k$ images with the largest $g(x)$. When $g$ falls with the confidence of $j$, these are the $k$ least certain ones. Figure 6 shows this
for the trained networks: correcting the least certain 20 % brings most of the possible gain in (a) and (b), and more than half of it in (c).

<p align="center">
  <img src="../experiments/results/summary/corrections.png" width="760" alt="Accuracy over the share of corrected images, least certain first and in any order">
  <br><sub><b>Figure 6.</b> Accuracy when the smallest sub-model answers all test images and the full network corrects a part of them.</sub>
</p>

**When it beats a mix.** Let $\bar g = p_i - p_j$ be the mean gain over all images. Within the budget $B$, a mix can give the share
$s = (B/N - t_j)/(t_i - t_j)$ of the images to sub-model $i$ and gains $s\,\bar g$. Scheduling by image spends $t_j$ on every image first, so it can correct only the
share $r = (B/N - t_j)/t_i$, and gains $r\,\bar g_r$, where $\bar g_r$ is the mean gain over the corrected images. As long as
$r < 1$, it is better exactly if

$$\frac{\bar g_r}{\bar g} > \frac{t_i}{t_i - t_j}.$$

With the times of the network in Figure 3 (c), slice rates 1 and 0.125, the right side is 1.24. The corrected images must gain only
1.24 times as much as an average image.

### Results

| Setting | |
|---|---|
| Networks | sliced ResNet-50: (a) trained from scratch, (b) from ImageNet weights, both with slice rates 1, 0.75, 0.5, 0.25; (c) from ImageNet weights, 1, 0.5, 0.25, 0.125 |
| Requests | chest X-rays (the 640 test images, repeated); 3,200 to 64,000 images in (a), 6,400 to 51,200 in (b), 6,400 to 76,800 in (c); one request at a time |
| Time budget | 8 s |
| Hardware | one RTX 3090; mini-batches of 32 images in (a) and (b), 64 in (c) |
| Compared | every sub-model alone, the scheduler of section 4, scheduling by image |

<p align="center">
  <img src="../experiments/results/summary/gain.png" width="760" alt="Gain of the scheduler and of scheduling by image over the best single sub-model">
  <br><sub><b>Figure 7.</b> Gain in effective accuracy over the best single sub-model of each request size: the scheduler of section 4 and scheduling by image.</sub>
</p>

<table align="center">
<tr><th><sub>Network</sub></th><th><sub>Sizes</sub></th><th><sub>Scheduler</sub></th><th><sub>Scheduling by image</sub></th><th><sub>Difference (points)</sub></th></tr>
<tr><td align="center"><sub>(a) Trained from scratch</sub></td><td align="center"><sub>10</sub></td><td align="center"><sub>85.09 %</sub></td><td align="center"><sub>86.38 %</sub></td><td align="center"><sub>+1.29</sub></td></tr>
<tr><td align="center"><sub>(b) From ImageNet weights</sub></td><td align="center"><sub>9</sub></td><td align="center"><sub>87.89 %</sub></td><td align="center"><sub>88.57 %</sub></td><td align="center"><sub>+0.68</sub></td></tr>
<tr><td align="center"><sub>(c) Wider slice rates</sub></td><td align="center"><sub>14</sub></td><td align="center"><sub>89.65 %</sub></td><td align="center"><sub>91.18 %</sub></td><td align="center"><sub>+1.53</sub></td></tr>
</table>
<p align="center"><sub><b>Table 3.</b> Mean effective accuracy of the scheduler and of scheduling by image, for the request sizes of Table 2 (<code>experiments/results/summary/summary.csv</code>).</sub></p>

For these sizes, scheduling by image was better than the best single sub-model by up to 3.0, 2.5 and 5.8 points in (a), (b) and (c). With
network (c) and 12,800 images, the best single sub-model reaches 87.66 %, the scheduler 91.98 %, and scheduling by image 93.44 %. This is
the accuracy of the full network, which alone would finish only 80 % of these images in time. For the largest requests there is no time
to correct anything: both methods use only the smallest sub-model, and the differences come from the varying speed of the machine.

<p align="center">
  <img src="../experiments/results/summary/corrected_share.png" width="760" alt="Share of the images that a larger sub-model corrected for each request size">
  <br><sub><b>Figure 8.</b> Share of the images that were corrected in time, and the sub-model that corrected them. Without a bar, the request was served by the online scheduler.</sub>
</p>

The larger the request, the less time is left for corrections (Figure 8). The share rises again where a smaller sub-model takes over the draft:
at 14,400 images in (a) and at 19,200 in (b).

The pair of sub-models is chosen with the test images. To see how much this matters, we computed the plans from one half of the images and
evaluated them on the other half (60 random splits, 8 request sizes, no GPU involved). The mean gain over the scheduler of section 4 changes
from 1.21 to 1.11 points in (a), from 0.83 to 0.72 in (b) and from 1.21 to 1.14 in (c).

### Related work

Small models that pass uncertain inputs on to larger ones are known as cascades, for example
[IDK Cascades](https://arxiv.org/abs/1706.00885) and [Wisdom of Committees](https://arxiv.org/abs/2012.01988). They compare the confidence with a threshold that is fixed beforehand;
[CascadeServe](https://arxiv.org/abs/2406.14424) plans such cascades for changing load. [Dynamic slimmable networks](https://arxiv.org/abs/2103.13258) choose the width of the network for each image with a
trained gate. Here, the time budget of the request replaces the threshold, and all sub-models share one set of weights.

## 8. Appendix: comparison with other systems

Two other systems also serve several models within a time limit. We compare with their main algorithms, written from the papers in
[`experiments/baselines.py`](../experiments/baselines.py). These are not the original systems: containers, the cache, ensembles and the number of
threads are left out.

- **[Clipper](https://arxiv.org/abs/1612.03079)** (Crankshaw et al., NSDI 2017) has a different goal. It learns from feedback which of several independent
  models is the most accurate, and drops requests that would be late. It does not look at the load.
- **[Model-Switching](https://www.usenix.org/conference/hotcloud20/presentation/zhang)** (Zhang et al., HotCloud 2020) runs on top of Clipper and proposed the
  effective accuracy as a metric. It estimates the load every second, and uses the one model that is best for it.

```text
Clipper, when a request arrives:
    choose a model i with probability p_i = s_i / sum(s)          # model selection with Exp3
    put the images into the queue of model i
Clipper, whenever the GPU is free:
    take up to b_i images from the queue with the oldest image    # adaptive batching
    drop the images whose time is over, answer the others
    b_i = b_i + a fixed step, or 0.9 b_i if the batch took too long
    s_i = s_i exp(-eta * loss / p_i)                              # loss: share of wrong answers

Model-Switching, every second:
    Q = images per second that arrived in the last few seconds
    use the model with the highest effective accuracy at load Q   # from a profile made beforehand
```

Clipper does not notice that a model is too slow. A second version therefore also counts dropped and late images as wrong.

| Setting | |
|---|---|
| Network | (c) from Figure 3, slice rates 1, 0.5, 0.25, 0.125; the same sub-models for all systems |
| Requests | arrive at random times (Poisson process) for 15 s; 500 to 8,000 images per second; 640, 1,280 or 1,920 images in one request; 3 to 94 requests per load, the same ones for every method; one run |
| Time budget | 2 s for every request, from its arrival; late answers count as wrong |
| Hardware | one RTX 3090 |
| SINGA-Easy | [request queue](../src/request_queue.py), mini-batches of 64 images |
| Clipper | $\eta$ = 0.1; the batch size grows by 64 images and shrinks by 10 %; a batch may take 0.2 s; warm-up with 2,000 mini-batches. The second version sees the whole stream once before it is measured |
| Model-Switching | a new choice every second; the load of the last 1, 2 or 4 s; shown is 1 s, the best of the three on average |

<p align="center">
  <img src="../experiments/results/summary/baselines.png" width="720" alt="Effective accuracy over the number of arriving images for Clipper, Model-Switching, the best fixed sub-model and SINGA-Easy">
  <br><sub><b>Figure 9.</b> Share of all arriving images that are answered correctly within 2 s: (a) whole range, (b) upper part.</sub>
</p>

<table align="center">
<tr><th><sub>Images per second</sub></th><th><sub>500</sub></th><th><sub>1,000</sub></th><th><sub>2,000</sub></th><th><sub>3,000</sub></th><th><sub>4,000</sub></th><th><sub>5,000</sub></th><th><sub>6,000</sub></th><th><sub>8,000</sub></th></tr>
<tr><td><sub>Best fixed sub-model</sub></td><td align="center"><sub><b>93.4</b></sub></td><td align="center"><sub>87.7</sub></td><td align="center"><sub>87.7</sub></td><td align="center"><sub>87.7</sub></td><td align="center"><sub>87.7</sub></td><td align="center"><sub>87.7</sub></td><td align="center"><sub><b>87.7</b></sub></td><td align="center"><sub>74.1</sub></td></tr>
<tr><td><sub>Clipper</sub></td><td align="center"><sub><b>93.4</b></sub></td><td align="center"><sub>84.0</sub></td><td align="center"><sub>40.1</sub></td><td align="center"><sub>27.8</sub></td><td align="center"><sub>17.6</sub></td><td align="center"><sub>16.8</sub></td><td align="center"><sub>10.7</sub></td><td align="center"><sub>6.6</sub></td></tr>
<tr><td><sub>Clipper, late = wrong</sub></td><td align="center"><sub>93.3</sub></td><td align="center"><sub>85.3</sub></td><td align="center"><sub>87.3</sub></td><td align="center"><sub>58.6</sub></td><td align="center"><sub>68.3</sub></td><td align="center"><sub>87.5</sub></td><td align="center"><sub>82.7</sub></td><td align="center"><sub>40.2</sub></td></tr>
<tr><td><sub>Model-Switching</sub></td><td align="center"><sub>87.7</sub></td><td align="center"><sub>87.7</sub></td><td align="center"><sub>87.7</sub></td><td align="center"><sub>87.7</sub></td><td align="center"><sub>87.7</sub></td><td align="center"><sub>87.7</sub></td><td align="center"><sub><b>87.7</b></sub></td><td align="center"><sub>67.3</sub></td></tr>
<tr><td><sub>SINGA-Easy, scheduler</sub></td><td align="center"><sub>92.7</sub></td><td align="center"><sub>92.1</sub></td><td align="center"><sub>89.8</sub></td><td align="center"><sub>89.0</sub></td><td align="center"><sub>88.4</sub></td><td align="center"><sub>88.5</sub></td><td align="center"><sub>84.2</sub></td><td align="center"><sub><b>74.4</b></sub></td></tr>
<tr><td><sub>SINGA-Easy, by image</sub></td><td align="center"><sub><b>93.4</b></sub></td><td align="center"><sub><b>93.2</b></sub></td><td align="center"><sub><b>91.3</b></sub></td><td align="center"><sub><b>89.4</b></sub></td><td align="center"><sub><b>89.1</b></sub></td><td align="center"><sub><b>89.8</b></sub></td><td align="center"><sub>84.5</sub></td><td align="center"><sub>73.0</sub></td></tr>
</table>
<p align="center"><sub><b>Table 4.</b> Effective accuracy in %, the best value in bold (<code>experiments/results/summary/baselines.csv</code>). "Best fixed" is the sub-model that turned out best at this load.</sub></p>

**Low load.** At 500 images per second, the full network is fast enough. Clipper and scheduling by image both reach its accuracy, 93.4 %.

**Medium load.** From 1,000 to 5,000 images per second, scheduling by image is the best method, 1.4 to 5.5 points above the best fixed sub-model;
the scheduler of the paper is 0.8 to 4.5 points above it. Slice rates 0.5, 0.25 and 0.125 are almost equally accurate on these images (87.2 to 87.7 %).
A system that uses one model at a time can therefore only choose between the accurate full network and the fast smallest sub-model, and
Model-Switching stays with the smallest one. SINGA-Easy combines both within a request.

**High load.** At 6,000 images per second, the smallest sub-model alone and Model-Switching are about 3 points better than SINGA-Easy. Our schedulers
plan only for the requests that have already arrived, so time spent on the full network can be missing for the next ones. At 8,000, the GPU is
at its limit, and the results depend strongly on the run: Model-Switching reaches 67.3 % with a window of 1 s, but 87.7 % with 2 s.

**Clipper** keeps choosing the most accurate model, as it is designed to, and drops the images that this model cannot finish. When late images count as
wrong, it moves to faster sub-models, but its random choice still sends some requests to slow ones.

## 9. Appendix: several models

In the second scenario of the paper (Multiple Model Serving), several workers hold a copy of the model. The images of a request are divided among their
queues, and every worker runs the scheduler for its own part, with the same time budget. The effective accuracy of the request is
the mean over the workers.

| Setting | |
|---|---|
| Network | (c) from Figure 3; every worker has a copy |
| Requests | 6,400 to 128,000 images, one request at a time, divided equally among the workers |
| Time budget | 8 s |
| Hardware | one RTX 3090 for every worker; mini-batches of 64 images |

<p align="center">
  <img src="../experiments/results/summary/several_models.png" width="400" alt="Effective accuracy with one and with two workers">
  <br><sub><b>Figure 10.</b> Effective accuracy with one and with two workers.</sub>
</p>

One worker serves 51,200 images with an effective accuracy of 87.8 %. Two workers reach the same accuracy for 102,400 images, twice as many.
For 25,600 images, the second worker raises the effective accuracy from 89.2 to 92.1 %, because each scheduler has more time per image.

## 10. Appendix: distributed tuning

The training side of the paper runs on [SINGA-Auto](https://github.com/nusdbsystem/singa-auto), the platform of our group for distributed tuning. This repository
does not contain it, and its experiments are not repeated here. It works as follows:

1. **Propose.** An *advisor* suggests hyper-parameters, for example the learning rate. It uses Bayesian optimisation with a Gaussian process.
2. **Train.** Several *training workers* run at the same time. Each one takes the next proposal, trains a model with it, and measures its accuracy.
3. **Share.** The workers store the accuracy in an in-memory cache (Redis), and the advisor uses it for the next proposals. If a model
   allows it, the weights of the best trial so far are stored there as well, and later trials can start from them instead of from random
   weights. The probability of this grows during the tuning, so that the first trials explore and the later ones improve the best model.

The workers exchange results between trials, not gradients in every training step. The adaptive regularisation of the paper takes the
strength of the regularisation out of the search: it follows from the weights during the training
([`src/methods/gm_regularizer.py`](../src/methods/gm_regularizer.py)).
