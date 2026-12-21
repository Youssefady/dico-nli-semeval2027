| System | Split | Inference | W-F1 | SoftCons | HardCons | Ens. W-F1 | Ens. HardCons |
|---|---|---|---|---|---|---|---|
| A: cross-encoder (given instances) | dev | equivariant | 70.6 ± 0.8 | 90.9 ± 1.2 | 76.4 ± 0.5 | 69.6 | 76.5 |
| A: cross-encoder (given instances) | dev | independent | 68.2 ± 0.4 | 80.9 ± 3.0 | 70.3 ± 2.0 | 69.7 | 73.3 |
| A: cross-encoder (given instances) | val | equivariant | 73.6 ± 0.8 | 94.8 ± 1.0 | 79.8 ± 1.5 | 74.4 | 81.3 |
| A: cross-encoder (given instances) | val | independent | 72.0 ± 0.5 | 82.5 ± 0.9 | 73.1 ± 0.2 | 73.7 | 78.3 |
| B: + pair (both-direction) training | dev | equivariant | 72.0 ± 1.7 | 89.5 ± 0.5 | 76.1 ± 1.0 | 73.5 | 77.6 |
| B: + pair (both-direction) training | dev | independent | 70.1 ± 1.9 | 78.8 ± 1.5 | 69.4 ± 0.9 | 71.4 | 70.8 |
| B: + pair (both-direction) training | val | equivariant | 73.5 ± 1.4 | 92.1 ± 1.0 | 77.1 ± 0.9 | 74.7 | 78.8 |
| B: + pair (both-direction) training | val | independent | 71.7 ± 1.8 | 79.8 ± 2.6 | 70.2 ± 2.1 | 73.4 | 74.7 |
| C: + consistency loss | dev | equivariant | 67.5 ± 1.6 | 87.2 ± 0.7 | 71.2 ± 1.9 | 67.4 | 71.5 |
| C: + consistency loss | dev | independent | 66.6 ± 2.6 | 75.6 ± 3.2 | 64.9 ± 3.4 | 67.5 | 66.4 |
| C: + consistency loss | val | equivariant | 69.4 ± 1.1 | 89.6 ± 1.0 | 72.9 ± 1.3 | 69.1 | 72.2 |
| C: + consistency loss | val | independent | 68.2 ± 1.2 | 79.6 ± 3.1 | 67.7 ± 1.8 | 70.0 | 70.7 |
| D: + lexical/WordNet feature fusion | dev | equivariant | 63.6 ± 0.5 | 77.0 ± 1.0 | 62.8 ± 0.6 | 64.1 | 63.2 |
| D: + lexical/WordNet feature fusion | dev | independent | 62.7 ± 0.9 | 68.5 ± 0.7 | 58.2 ± 1.2 | 63.0 | 59.2 |
| D: + lexical/WordNet feature fusion | val | equivariant | 66.3 ± 0.9 | 80.0 ± 1.9 | 66.2 ± 1.2 | 65.9 | 65.7 |
| D: + lexical/WordNet feature fusion | val | independent | 65.7 ± 1.6 | 72.6 ± 1.9 | 62.0 ± 2.4 | 65.4 | 62.6 |
