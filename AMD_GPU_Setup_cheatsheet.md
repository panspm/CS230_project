# AMD GPU / ROCm Cheat Sheet

**Environment:** Ubuntu 22.04.5 | AMD Instinct MI250X/MI250 | `gfx90a` | ROCm 6.3.1 | Python 3.12

## 1. Software Stack

```text
TensorFlow / PyTorch
        ↓
ROCm Libraries (rocBLAS, MIOpen, RCCL)
        ↓
HIP — Heterogeneous-compute Interface for Portability
        ↓
HSA — Heterogeneous System Architecture
        ↓
AMD GPU Hardware (MI250, gfx90a)
```

- **HSA:** Low-level GPU discovery, memory, and compute queues.
- **HIP:** GPU programming and runtime interface (AMD's CUDA equivalent).
- **ROCm libraries:** GPU-accelerated math, deep learning, and communication.
- **TensorFlow/PyTorch:** ML frameworks that use ROCm to execute GPU operations.

## 2. Check GPU Hardware and HSA

```bash
# List GPU devices and architectures
rocminfo | grep -E 'Marketing Name|gfx'

# Check ROCm version
cat /opt/rocm/.info/version

# Check GPU activity and memory
rocm-smi

# Check installed HSA runtime
dpkg -l | grep hsa-rocr

# Locate HSA runtime library
find /opt/rocm-6.3.1 -name 'libhsa-runtime64.so*'
```

**Expected:** 8 `gfx90a` GPU compute devices.

## 3. Configure ROCm / HIP

```bash
export ROCM_PATH=/opt/rocm-6.3.1
export HIP_PATH=$ROCM_PATH
export PATH=$ROCM_PATH/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

Check HIP:

```bash
hipconfig --version
```

If `hipconfig` is unavailable:

```bash
dpkg -l | grep -E 'hip-runtime-amd|hip-rocclr'
```

Check important ROCm libraries:

```bash
for lib in \
  libhsa-runtime64.so.1 \
  libamdhip64.so.6 \
  librccl.so.1 \
  libMIOpen.so.1 \
  librocblas.so.4
do
    echo "=== $lib ==="
    find "$ROCM_PATH" -name "$lib"
done
```

Check installed ROCm packages:

```bash
dpkg -l | grep -E 'rocm|hip|miopen|rocblas|rccl'
```

Install missing components, ensuring APT selects ROCm 6.3.1-compatible versions:

```bash
sudo apt install hip-runtime-amd rccl rocm-ml-libraries
```

## 4. TensorFlow — GPU Visibility

**Known working:** TensorFlow-ROCm 2.17.0 + ROCm 6.3.1.

Activate the TensorFlow virtual environment:

```bash
source .venv/bin/activate
```

Verify TensorFlow version and ROCm support:

```bash
python -c "import tensorflow as tf; print(tf.__version__); print(tf.test.is_built_with_rocm())"
```

Expected:

```text
2.17.0
True
```

List GPUs:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

**Expected:** 8 GPU devices.

Run an actual GPU calculation:

```python
import tensorflow as tf

with tf.device('/GPU:0'):
    a = tf.random.normal([2000, 2000])
    b = tf.random.normal([2000, 2000])
    c = tf.matmul(a, b)

print(c.device)
```

Expected output contains:

```text
/device:GPU:0
```

Suppress informational logs:

```bash
export TF_CPP_MIN_LOG_LEVEL=1
```

## 5. PyTorch — GPU Visibility

Activate the PyTorch virtual environment:

```bash
source .venv/bin/activate
```

Verify PyTorch and ROCm:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.hip)"
```

List GPUs:

```bash
python -c "import torch; print(torch.cuda.device_count()); print(torch.cuda.get_device_name(0))"
```

**Expected:** 8 devices, AMD Instinct MI250X/MI250.

Run an actual GPU calculation:

```python
import torch

device = 'cuda:0'  # PyTorch uses cuda naming on AMD ROCm

a = torch.randn(2000, 2000, device=device)
b = torch.randn(2000, 2000, device=device)
c = torch.matmul(a, b)

torch.cuda.synchronize()
print(c.device)
```

Expected:

```text
cuda:0
```

**Note:** `torch.cuda` is also the PyTorch interface for AMD ROCm GPUs.

## 6. GPU JIT Compilation / opencl.bc

TensorFlow may discover GPUs and successfully execute matrix multiplication but fail during JIT compilation.

Typical error:

```text
bitcode module is required by this HLO module
but was not found at ./opencl.bc
Failure when generating HSACO
```

Locate GPU device bitcode:

```bash
find "$ROCM_PATH" -name 'opencl.bc'
```

Configure the device-library directory using the actual location returned:

```bash
export ROCM_DEVICE_LIB_PATH=$ROCM_PATH/amdgcn/bitcode
export HIP_DEVICE_LIB_PATH=$ROCM_DEVICE_LIB_PATH
```

Check the device libraries package:

```bash
dpkg -l | grep rocm-device-libs
```

If missing, install the ROCm 6.3.1-compatible package:

```bash
sudo apt install rocm-device-libs
```

For XLA compilation, an additional setting may be necessary:

```bash
export XLA_FLAGS="--xla_gpu_rocm_data_dir=$ROCM_PATH"
```

This points XLA to the ROCm installation root; verify the flag is supported by your TensorFlow build.

## 7. Troubleshooting Reference

| Error | Likely cause | Action |
|---|---|---|
| `rocminfo` fails | HSA/driver/device access | Check HSA runtime and GPU driver |
| `libhsa-runtime64.so.1` missing | HSA library path | Check `LD_LIBRARY_PATH` |
| `libamdhip64.so.6` missing | HIP runtime | Install `hip-runtime-amd` |
| `librccl.so.1` missing | RCCL library | Install `rccl` |
| TensorFlow returns `[]` | Missing GPU libraries | Check `rocm-ml-libraries` |
| `opencl.bc` missing | GPU compiler bitcode | Check device libraries and XLA paths |
| `hipconfig` not found | HIP tools missing or PATH | Check `$ROCM_PATH/bin` |
| PyTorch sees zero GPUs | Wrong PyTorch build or ROCm setup | Check `torch.version.hip` |

Identify missing dynamic libraries:

```bash
ldconfig -p | grep -E 'libhsa|libamdhip|librccl'
```

Inspect a library's dependencies:

```bash
ldd /path/to/library.so | grep 'not found'
```

## 8. Quick Health Check

Run these whenever you log into the GPU server:

```bash
# ROCm environment
export ROCM_PATH=/opt/rocm-6.3.1
export LD_LIBRARY_PATH=$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# Hardware
rocminfo | grep gfx | sort -u

# ROCm version
cat $ROCM_PATH/.info/version

# TensorFlow (activate its venv first)
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# PyTorch (activate its venv separately)
python -c "import torch; print(torch.cuda.device_count())"
```

**Remember:** GPU discovery, GPU execution, and GPU JIT compilation are three different levels of validation. Passing one does not guarantee the others work.

