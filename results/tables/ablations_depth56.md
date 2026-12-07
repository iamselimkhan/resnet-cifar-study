| setting | net | status | train_err | val_err | test_err |
|---|---|---|---|---|---|
| default: BN, ReLU, He init | plain | finished (3 seeds) | 21.98 | 23.00 | 23.23 |
| GroupNorm | plain | finished (1 seed) | 47.96 | 46.28 | 46.89 |
| LayerNorm | plain | finished (1 seed) | 53.96 | 51.88 | 52.59 |
| no normalisation | plain | finished (1 seed) | 90.35 | 90.00 | 90.00 |
| Xavier init | plain | finished (1 seed) | 32.06 | 31.96 | 31.69 |
| orthogonal init | plain | finished (1 seed) | 20.19 | 20.66 | 21.42 |
| zero-init last BN of block | plain | not applicable (ResNet only) | – | – | – |
| gradient clipping 1.0 | plain | finished (1 seed) | 28.72 | 28.72 | 29.25 |
| GELU | plain | finished (1 seed) | 16.12 | 18.04 | 18.01 |
| tanh | plain | finished (1 seed) | 34.20 | 32.98 | 33.30 |
| learning rate 0.01 | plain | finished (1 seed) | 32.02 | 31.96 | 32.60 |
| default: BN, ReLU, He init | ResNet | finished (3 seeds) | 3.93 | 9.75 | 9.90 |
| GroupNorm | ResNet | finished (1 seed) | 18.57 | 20.38 | 20.76 |
| LayerNorm | ResNet | finished (1 seed) | 16.70 | 18.28 | 18.36 |
| no normalisation | ResNet | diverged | – | – | – |
| Xavier init | ResNet | finished (1 seed) | 3.89 | 9.06 | 9.84 |
| orthogonal init | ResNet | finished (1 seed) | 3.53 | 9.74 | 9.96 |
| zero-init last BN of block | ResNet | finished (1 seed) | 6.58 | 10.02 | 11.64 |
| gradient clipping 1.0 | ResNet | finished (1 seed) | 3.75 | 8.84 | 9.41 |
| GELU | ResNet | finished (1 seed) | 3.52 | 9.20 | 9.44 |
| tanh | ResNet | finished (1 seed) | 17.08 | 18.74 | 18.99 |
| learning rate 0.01 | ResNet | finished (1 seed) | 10.12 | 14.08 | 14.42 |
