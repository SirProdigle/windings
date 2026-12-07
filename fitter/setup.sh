#!/bin/bash
# setup.sh : everything the PHerc0332 runs need, on Ubuntu 24.04 with an NVIDIA GPU, in one folder (default ./0332).
#
#   bash fitter/setup.sh [DIR]
#
# DIR/villa      ScrollPrize/villa at 0bddf2757 (the commit WC21 was fitted with), its env in spiral-fitting/.venv, with
#                this package and DINOvol installed in it
# DIR/dataset    the organisers' PHerc0332 spiral dataset from dl.ash2txt.org: store, settings, scorer, truth (about 23 GB)
# DIR/lasagna    the Lasagna L2 prediction the fit reads, from the open-data bucket (7 GB in 224,501 small files)
# Needs sudo for the system packages, about 40 GB of disk and an hour or two. What is already there is kept.
# Prints the three exports arm.sh and gate.sh read.
set -euo pipefail
DIR=$(realpath -m "${1:-0332}"); REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VILLA_COMMIT=0bddf2757ea1e97572e86d06d448d8e4a7e207b3 DINOVOL_COMMIT=f05d1c52784fff342df1ce7dd9d35b397fac2e0e
DS=https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505
LAS=s3://vesuvius-challenge-open-data/PHerc0332/representations/predictions/lasagna/20251211183505-lasagna-20260419180421-L2/
VILLA=$DIR/villa DEPS=$DIR/deps
mkdir -p "$DIR"; export PATH=$HOME/.local/bin:$PATH
step() { echo "== $*"; }

step "system packages"
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends build-essential cmake ninja-build pkg-config \
  git curl wget ca-certificates zstd libboost-dev libblosc-dev libtiff-dev libpng-dev libjpeg-dev nlohmann-json3-dev libopencv-dev \
  libcurl4-openssl-dev libssl-dev libsqlite3-dev liblz4-dev libzstd-dev zlib1g-dev libjemalloc2 > /dev/null
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null
command -v aws > /dev/null || uv tool install -q awscli

step "the dataset (in the background)"
(
  mkdir -p "$DIR/dataset" && cd "$DIR/dataset"
  wget -q -N "$DS/spiral-scroll.json"
  for d in wc21 umbilicus anchors slice_lines eval repro labels outer_shell; do   # repro/ without the organisers' own runs
    wget -q -r -N -np -nH --cut-dirs=4 -R 'index.html*' -e robots=off \
      -X "/datasets/spiral_datasets/PHerc0332/20251211183505/repro/runs,/datasets/spiral_datasets/PHerc0332/20251211183505/repro/delta,/datasets/spiral_datasets/PHerc0332/20251211183505/repro/arms" \
      "$DS/$d/"
  done
) > "$DIR/dataset.log" 2>&1 & dataset=$!
step "Lasagna (in the background)"
aws s3 sync --quiet --no-sign-request "$LAS" "$DIR/lasagna/" > "$DIR/lasagna.log" 2>&1 & lasagna=$!

step "villa ${VILLA_COMMIT:0:9}"
if [ ! -d "$VILLA/.git" ]; then
  git init -q "$VILLA" && git -C "$VILLA" remote add origin https://github.com/ScrollPrize/villa.git
  git -C "$VILLA" sparse-checkout set spiral-fitting vc_reader vc_object_store
  git -C "$VILLA" fetch -q --depth 1 --filter=blob:none origin "$VILLA_COMMIT" && git -C "$VILLA" checkout -q FETCH_HEAD
fi

step "blosc2 and concurrentqueue (static, for the build)"
if [ ! -f "$DEPS/lib/libblosc2.a" ]; then
  T=$(mktemp -d)
  git clone -q --depth 1 --branch v2.22.0 https://github.com/Blosc/c-blosc2 "$T/blosc2"
  cmake -S "$T/blosc2" -B "$T/b1" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$DEPS" -DCMAKE_INSTALL_LIBDIR=lib \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_SHARED=OFF -DBUILD_STATIC=ON -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DBUILD_BENCHMARKS=OFF -DBUILD_FUZZERS=OFF -DPREFER_EXTERNAL_LZ4=ON -DPREFER_EXTERNAL_ZSTD=ON -DPREFER_EXTERNAL_ZLIB=ON > /dev/null
  cmake --build "$T/b1" -j 8 > /dev/null && cmake --install "$T/b1" > /dev/null
  sed -i -E 's|^Libs:.*|Libs: -L${libdir} -lblosc2 -lzstd -llz4 -lz -ldl -lpthread -lm|' "$DEPS/lib/pkgconfig/blosc2.pc"
  git clone -q --depth 1 --branch v1.0.4 https://github.com/cameron314/concurrentqueue "$T/cq"
  cmake -S "$T/cq" -B "$T/b2" -G Ninja -DCMAKE_INSTALL_PREFIX="$DEPS" -DCMAKE_INSTALL_LIBDIR=lib > /dev/null && cmake --install "$T/b2" > /dev/null
  rm -rf "$T"
fi

step "the fitter's env"
ENV=$VILLA/spiral-fitting/.venv
if [ ! -f "$ENV/.built" ]; then
  UV_PROJECT_ENVIRONMENT=$ENV CMAKE_GENERATOR=Ninja CMAKE_BUILD_PARALLEL_LEVEL=8 UV_CONCURRENT_BUILDS=2 CMAKE_PREFIX_PATH=$DEPS \
    PKG_CONFIG_PATH=$DEPS/lib/pkgconfig CMAKE_ARGS="-DCMAKE_INSTALL_LIBDIR=lib -DVC_READER_ENABLE_CUDA=OFF" \
    uv sync -q --frozen --project "$VILLA/spiral-fitting" --python 3.14
  uv pip install -q -p "$ENV/bin/python" --no-deps \
    "dinovol-2 @ git+https://github.com/ScrollPrize/villa@$DINOVOL_COMMIT#subdirectory=dinovol" -e "$REPO"
  touch "$ENV/.built"
fi
"$ENV/bin/python" -c "import torch, vc_object_store, windings.field; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

step "waiting for the downloads"
wait $dataset || { tail -5 "$DIR/dataset.log"; exit 1; }
wait $lasagna || { tail -5 "$DIR/lasagna.log"; exit 1; }
( cd "$DIR/dataset/wc21" && grep 'vcobj$' SHA256SUMS | sha256sum -c --quiet ) && echo "WC21 store checksum ok"
echo
echo "export DATA=$DIR/dataset VILLA=$VILLA LASAGNA=$DIR/lasagna"
