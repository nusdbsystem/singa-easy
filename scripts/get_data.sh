#!/usr/bin/env bash
# Download the two public datasets and the weights into data/ and check their SHA-256 / MD5 sums.
#   chest X-ray: Kermany et al., paediatric pneumonia, 5,216 train + 16 validation + 624 test images (CC BY 4.0)
#   CIFAR-10:    Krizhevsky, 50,000 train + 10,000 test images
#   weights of torchvision: ResNet-50 (ImageNet) and Faster R-CNN (COCO)
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR=${DATA_DIR:-$PWD/data}
REV=c1a67c18df1a52ec332ffc00418f4eaa61a9f2bc
URL=https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/resolve/$REV/data
mkdir -p "$DATA_DIR/xray_raw" "$DATA_DIR/cifar10" "$DATA_DIR/resnet50" "$DATA_DIR/detector"
get() { curl -fsSL --retry 5 -C - -A python-client -o "$2" "$1"; }
while read -r sum name; do
  f="$DATA_DIR/xray_raw/$name"
  if ! echo "$sum  $f" | sha256sum -c --status 2>/dev/null; then get "$URL/$name" "$f"; fi
  echo "$sum  $f" | sha256sum -c
done <<'S'
56c173b527abda58ca851a3ecfc094174b5ac9a0181204bcab4f66e999c65cfc test-00000-of-00001.parquet
4bbf00eaae44862bedfbf9b5a315834143aa87caa6f0a4be122d711d041ad436 validation-00000-of-00001.parquet
227b73ef3790c32ecbb2efaaf78839f8c0b1267e4ed2e64a86a1b1abceea074e train-00000-of-00007.parquet
ba92095c5f4a7b5dded8d8b61d2e7a6480ad330f1cacb2cbe600e3a0b46bfe42 train-00001-of-00007.parquet
5e40f14714c5126bb272d9d796a19d9c9bfa7cca51ec62322a3ea6606dd9743f train-00002-of-00007.parquet
d2142f869242235c1093734c532a84e3ff881a2e78d5b55fabd69dc00f49531a train-00003-of-00007.parquet
7168809cc22643a8426372c28b425fbc8c1a1018ef3582faa199d57141b9abf4 train-00004-of-00007.parquet
011149292c7dce14150342b7c20d08f2878d123c2dcc467db956c13d1359636d train-00005-of-00007.parquet
492c6ff395ef1254d37b2d537c7f91031ce2d1d755854b7ca6350907d0d8e1df train-00006-of-00007.parquet
S
f="$DATA_DIR/cifar10/cifar-10-python.tar.gz"
if ! echo "c58f30108f718f92721af3b95e74349a  $f" | md5sum -c --status 2>/dev/null; then get https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz "$f"; fi
echo "c58f30108f718f92721af3b95e74349a  $f" | md5sum -c
while read -r sum name; do
  f="$DATA_DIR/$name"
  if ! echo "$sum  $f" | sha256sum -c --status 2>/dev/null; then get "https://download.pytorch.org/models/$(basename "$name")" "$f"; fi
  echo "$sum  $f" | sha256sum -c
done <<'S'
0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a resnet50/resnet50-0676ba61.pth
dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf detector/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth
S
echo "data ready in $DATA_DIR"
