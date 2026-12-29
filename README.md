# CL_Regularization_SI

**PAI-SG Phase 11 `Synaptic Intelligence` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| Synaptic Intelligence | no function code (learning algorithm); trained model: `perception.observed_attribute` | supervised (continual) | from_scratch, S budget | pass | 0.920 | 5 / 5 |

## Method

Path-integral importance per weight + quadratic penalty. Reference with the same seed, network and epochs: plain sequential fine-tuning; minimum = reference + 0.01.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Zenke, Poole & Ganguli, Continual learning through synaptic intelligence, ICML 2017

## Results

Data: FashionLetters36 object crops (36 classes, 14,400 train / 3,600 test), 6 tasks of 6 classes, class order = seed permutation.

Value: final average accuracy over the 6 tasks, task identity known (task-incremental).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cl_si` | 0.920 | 0.907 | 0.917 | 0.768 -> 0.192 | pass |
| 778 | `cl_si_s778` | 0.946 | 0.899 | 0.909 | 0.724 -> 0.115 | pass |
| 779 | `cl_si_s779` | 0.934 | 0.897 | 0.907 | 0.778 -> 0.156 | pass |
| 780 | `cl_si_s780` | 0.941 | 0.874 | 0.884 | 0.731 -> 0.134 | pass |
| 781 | `cl_si_s781` | 0.895 | 0.839 | 0.849 | 0.842 -> 0.208 | pass |

All 5 finished seeds: mean 0.927, range 0.895 - 0.946 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| til | [0.9482, 0.9581, 0.8524, 0.9513, 0.8997, 0.9122] |
| cil | [0.3913, 0.8057, 0.4149, 0.5682, 0.408, 0.3967] |
| forgetting | 0.0102 |
| ref_forgetting | 0.0824 |
| scenario | TIL |
| ref_sequential | 0.9074 |
| epochs | 15 |
| train_min | 0.5 |
| peak_vram_gb | 0.68 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs. For the task sequence the loss curve is averaged over the 6 tasks position by position, because every new task starts with a high loss.

## Weights

No weights are released: the run did not store a checkpoint.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_cl.py --model si --name cl_si
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
