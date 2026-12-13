# Local Neural Network Studio

Design sequential PyTorch networks, inspect tensor shapes and compare real training runs locally on Windows x64.

![Network builder](studio.png)

## Quick start

Extract the ZIP into a short writable path. Run LocalNeuralNetworkStudio.exe and leave the console open. Select Basic MLP, validate, then train. Compare Basic CNN with the same seed. Choose Exit studio before closing the browser.

## Pipeline

```mermaid
flowchart LR
 A[Layer whitelist] --> B[Shape probe]
 B --> C[Train on 70%]
 C --> D[Select on 15% validation]
 D --> E[15% held-out test]
 D --> F[Safetensors and ONNX]
 F --> G[CPU parity check]
```

Digits uses grayscale 8×8 samples. For Iris and Diabetes remove convolutional layers. CSV accepts numeric columns with one header row and the target last. Image folders use grayscale 28×28. MNIST and Fashion-MNIST require network access on first use and split the training corpus locally. Respect dataset terms. Tabular normalization learns statistics on training rows only. For binary logits choose two classes. Regression and reconstruction use MSE or L1. Layer widths and dropout probability are editable. The output head is inferred.

Runs contain the split indices, configuration, last optimizer checkpoint, best weights and a dynamically batched ONNX model. Resume uses a larger total epoch count and begins a new selection window. Grid/random trials exclude test evaluation. Compare validation losses only on matched tasks and splits. Activation and weight summaries give mean, standard deviation, minimum and maximum on up to 2048 values. Near-zero or very large gradient norms and widening validation gaps require investigation. RAM is sampled process memory. Latency is the median of 50 warm CPU calls at batch two. Portable runtime uses CPU. For CUDA install matching PyTorch and torchvision builds in a separate source environment.

## Development

Use CPython 3.12 and requirements.txt. Run `python test.py` or add `--cuda`. To package, extract Python 3.12 x64 embedded into rt, enable site, add Lib/site-packages and .. in python312._pth, install dependencies there and run `.\build.ps1 -Runtime .\rt` with the .NET Framework compiler installed.

![Training monitor](results.png)

## Reference measurements

Windows 11 Pro, i7-12700H, RTX 3060 Laptop 6 GiB. Digits, seed 42, Adam 0.003, batch 32, eight epochs. Numbers use the checkpoint selected on validation loss. Full measurements and layer lists are in the four cpu/cuda JSON files. Cold-start and export are included in overall elapsed time. Timings are sensitive to concurrent workloads.

Training device | Network | Parameters | Train loss | Validation accuracy | Test accuracy | CPU ORT median ms
---|---|---:|---:|---:|---:|---:
CPU | MLP | 4810 | 0.15138 | 93.70% | 95.56% | 0.0243
CPU | CNN | 6626 | 0.14622 | 93.70% | 96.30% | 0.1003
CUDA | MLP | 4810 | 0.15138 | 93.70% | 95.56% | 0.0204
CUDA | CNN | 6626 | 0.14622 | 93.70% | 96.30% | 0.0708

## Scope

Sequential graphs only. No residual branches. CPU is the default runtime. Use the PyTorch CPU wheel index as an extra index when installing the pinned requirements. User uploads must fit in a 32 MB JSON request. Live monitoring samples RAM at epoch boundaries, while GPU load is a hardware snapshot. The time limit is cooperative. Each search uses one worker and at most twelve configurations. Training logs and exports stay under runs. Checkpoints must originate in this application.
