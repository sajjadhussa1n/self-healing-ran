<div align="center">

# Self-Healing RAN

### Deep Reinforcement Learning for Concurrent Cell Outage Compensation with Neighbourhood-Relative Strategies

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-2.2+-green.svg)](https://stable-baselines3.readthedocs.io)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29+-purple.svg)](https://gymnasium.farama.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2606.30031-b31b1b.svg)](https://arxiv.org/abs/2606.30031)
[![Open in Colab](https://img.shields.io/badge/Run_in-Google_Colab-F9AB00.svg?logo=googlecolab)](https://colab.research.google.com/github/sajjadhussa1n/self-healing-ran/blob/main/notebooks/self_healing_ran_reproduction.ipynb)

Sajjad Hussain and Conor Brennan

*Under review at IEEE Access (manuscript Access-2026-48216)*

<img src="docs/figures/fig1_system_model.png" width="480" alt="Seven-cell network with one failed base station under 8 dB shadowing">

</div>

This repository contains the simulator, the agents and every experiment behind the paper. One notebook, `notebooks/self_healing_ran_reproduction.ipynb`, defines the complete model and reproduces every table and figure.

## What the paper does

When a base station fails, the users it served are left in outage, and nearby cells have to cover the hole by raising their transmit power or changing their antenna tilt. Failures can also happen together, for example when sites share a power supply or backhaul link.

The paper formulates cell outage compensation as a choice among six parameterised **strategies**, each defined relative to the neighbourhood of a failed cell. Because a strategy is applied around every failed cell, one policy with seven actions (six strategies and a null action) can act on any number of simultaneous failures, and the number of actions does not grow with the network.

The evaluation uses a seven-cell network with spatially correlated log-normal shadowing (σ_SF = 8 dB) and compares

* a DQN and a PPO agent that choose among the strategies,
* the six strategies applied as fixed policies, and a uniformly random choice among them,
* a greedy one-step oracle over the same strategies,
* BASE-PT, a continuous controller that sets the power and tilt of every cell directly, in four versions (the DQN's reward, a cost-aware reward, the cost-aware reward with the strategies' power caps, and the concurrency curriculum) and with two higher handover costs,

and tests robustness to small-scale fading the agents never saw in training and to errors in outage detection.

## Main results

All results use σ_SF = 8 dB shadowing and the same 500 test episodes for every method. Coverage is the share of the 100 users above 0 dB SINR. Sustained resolution is the share of episodes in which no user is left in outage for three consecutive steps.

**Single failure (K = 1)**

| Method | Mean coverage | 5th-percentile coverage | Sustained resolution |
|---|---|---|---|
| No action | 94.0% | 90.0% | 0.0% |
| Best fixed strategy (S6, joint power and tilt) | 95.5% | 90.0% | 3.4% |
| Random choice among the strategies | 95.7% | 92.0% | 5.2% |
| PPO | 96.9% | 93.0% | 12.8% |
| DQN | 97.6% | 94.0% | 8.6% |

**Three simultaneous failures (K = 3)**

| Method | Mean coverage | 5th-percentile coverage | Sustained resolution |
|---|---|---|---|
| No action | 90.2% | 86.0% | 0.0% |
| Best fixed strategy | 93.3% | 88.0% | 1.2% |
| Random choice among the strategies | 93.4% | 87.0% | 4.4% |
| DQN trained on single failures (zero-shot) | 94.8% | 89.0% | 4.8% |
| PPO trained on single failures (zero-shot) | 95.4% | 90.0% | 12.6% |
| DQN trained with concurrent failures | 97.0% | 92.0% | 18.2% |

The best fixed strategy differs by metric at K = 3. S3 gives the highest coverage and S6 the highest sustained resolution.

**What the comparisons show**

* Learning adds coverage over random selection at every K. It also adds resolution for PPO at every K and for the concurrency-trained DQN at K = 2 and 3 (p < 0.001, exact McNemar test on the same episodes).
* A greedy one-step oracle over the same strategies first resolves only 17.4%, 17.6% and 22.2% of episodes at K = 1, 2 and 3. PPO cannot be told apart from it at K = 1 and 2, and the best agent is 4.0 points short at K = 3.
* Continuous per-cell control resolves far more episodes, 96.0% under a single failure with a cost-aware reward and 74.2% when limited to the strategies' power caps. It needs at least 3.5 times as many handovers per user restored (at least 2.46 against 0.70 for the DQN), most of them for users the failure never stranded, and this holds with a handover cost raised four and eight times.
* Across three training runs, the concurrency-trained DQN sustains 18.67 ± 0.42% at K = 3 against 5.67 ± 3.00% for the DQN trained on single failures.

The full tables are in `results/summary/`, and the section below says which file gives each table of the paper.

## Repository contents

```
self-healing-ran/
├── README.md
├── LICENSE
├── requirements.txt
├── notebooks/
│   └── self_healing_ran_reproduction.ipynb   complete model and every experiment (E1 to E11)
├── results/
│   └── summary/                              every table of the paper as CSV
├── models/
│   └── seed_42/                              trained agents used in the paper
└── docs/
    └── figures/                              Figs. 1 to 4 of the paper (PDF and PNG)
```

## How to reproduce

1. Open the notebook in Google Colab with the badge above, or in any Python 3.10+ environment with `pip install -r requirements.txt`. A CPU runtime is enough.
2. In the **CONTROL** cell, set `QUICK = True` and switch every experiment on, then run all cells. This checks the whole notebook end to end at toy sizes. The numbers it prints are not meaningful.
3. Set `QUICK = False` and run the experiments in the sessions listed in the notebook's first cell, switching on only the cells listed for each session. Every experiment resumes after a disconnect, evaluations from their per-episode files and training from 5,000-step checkpoints.

Results are written to `MyDrive/self-healing-ran-results/` on Colab, or to `./results/` elsewhere. To skip training, copy the files in `models/seed_42/` to `<results folder>/models/seed_42/` before running the evaluation cells.

| Cell | Experiment | Paper |
|---|---|---|
| E1 | train DQN, PPO and the concurrency-trained DQN (seed 42), with training logs | Fig. 2, all agents |
| E2 | the same agents with two further seeds | Table 4 |
| E3 | every method at K = 1, 2, 3; executed handovers; agents without the hold rule | Table 3, Fig. 3, Table 7, Section IV-A |
| E4 | the DQN's actions by failure geometry | Fig. 4, Section IV-C |
| E5 | greedy oracle on the same episodes as the agents, paired test | Table 5, Sections IV-C and IV-E |
| E6 | BASE-PT with the DQN's reward, a cost-aware reward and the concurrency curriculum | Tables 6 and 7 |
| E6b | BASE-PT limited to the strategies' power caps, and with handover cost 1.0 and 2.0 | Tables 6 and 7, Section IV-F |
| E7 | every method under multipath (N_f = 10 and 1), never seen in training | Table 8, Section IV-G |
| E8 | outage detector at σ_SF = 8, and every method on its labels | Section III-A |
| E8b | injected detection errors (missed, false and wrong failed cell) | Section III-A |
| E9 | spread over the training seeds | Table 4 |
| E10 | figures and export of every table | Figs. 2 to 4 |
| E11 | random choice among the seven actions, paired with the agents | Table 3, Fig. 3, Sections IV-B and IV-D |

## Where each number in the paper comes from

| Paper | File in `results/summary/` |
|---|---|
| Table 3, Fig. 3 | `table3_recovery.csv`, random-choice row from `table_random_policy.csv` |
| Table 4 | `table4_seeds.csv`, `table4_seeds_per_seed.csv` |
| Table 5 | `table5_oracle.csv`, `table5_oracle_paired.csv`, `oracle_by_geometry.csv` |
| Table 6 | `table6_basept.csv`, `table6b_basept_controls.csv` |
| Table 7 | `table7_handovers.csv`, `table7_handovers_with_basept.csv`, `table7_handovers_basept_controls.csv` |
| Table 8 | `table8_multipath_N10.csv`, `table8_multipath_N1.csv`, `handover_sweep_N1.csv`, `handover_sweep_N10.csv` |
| Fig. 4 | `fig4_action_distribution.csv` |
| Section III-A | `detector_report_*.csv`, `detector_feature_importance.csv`, `detector_in_the_loop_detection.csv`, `detector_vs_true_labels.csv`, `table3_recovery_detector_in_loop.csv`, `table_misdetection.csv` |
| Section IV-A (no hold rule) | `stability_without_hold_rule.csv` |
| Sections IV-B and IV-D (agents against random choice) | `table_random_policy_paired.csv` |

Fig. 2 is drawn from the training logs that E1 writes to `models/seed_42/logs/`. The figures in `docs/figures/` are the versions printed in the paper, restyled from the same data as the notebook's E10 output.

## Simulation setup

| Item | Value |
|---|---|
| Layout | 7 hexagonal cells, 350 m inter-site distance, 100 users in Gaussian clusters (60 m) |
| Heights | base station 25 m, user 1.5 m |
| Radio | 2.1 GHz, 10 MHz, 43 dBm, noise −104 dBm, path-loss exponent 3.5 |
| Antenna | 3GPP vertical pattern (TR 36.814), 15° beamwidth, 20 dB side-lobe attenuation, tilt 6° to 25° (nominal 15°) |
| Shadowing | log-normal, σ_SF = 8 dB, Gudmundson correlation with 50 m decorrelation, 0.5 inter-site correlation |
| Multipath (robustness test only) | per-step gain from Γ(N_f, 1/N_f), N_f = 10 and 1 |
| Outage | SINR below 0 dB |
| Handovers | counted when another cell exceeds the serving cell by a 3 dB A3 offset |
| Agents | MLP with layers of 256, 256 and 128 units, 50,000 training steps, Stable-Baselines3 |

## Earlier version

An earlier version of this work is available as the preprint [*Joint Outage Detection and Compensation for Self-Healing 5G RAN via Deep Reinforcement Learning*](https://arxiv.org/abs/2606.30031) (arXiv:2606.30031, June 2026). The code that accompanied it used a channel without shadowing and is kept in the repository history under the release `v1.0-arxiv`. Its results are superseded by the ones above.

## Citation

```bibtex
@article{hussain2026concurrent,
  title   = {Deep Reinforcement Learning for Concurrent Cell Outage Compensation with Neighbourhood-Relative Strategies},
  author  = {Hussain, Sajjad and Brennan, Conor},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Under review}
}
```

The earlier preprint:

```bibtex
@misc{hussain2026joint,
  title         = {Joint Outage Detection and Compensation for Self-Healing 5G RAN via Deep Reinforcement Learning},
  author        = {Hussain, Sajjad},
  year          = {2026},
  eprint        = {2606.30031},
  archivePrefix = {arXiv},
  primaryClass  = {eess.SP}
}
```

## Contact

Sajjad Hussain, School of Electrical Engineering and Computer Science (SEECS), National University of Sciences and Technology (NUST), Islamabad, Pakistan. sajjad.hussain2@seecs.edu.pk

Conor Brennan, School of Electronic Engineering, Dublin City University, Dublin, Ireland. conor.brennan@dcu.ie

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
