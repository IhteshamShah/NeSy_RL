# Ablation study

Separate copies of the Attempt2 code. Nothing in `Attempt2/` itself is changed.

Each ablation turns on **one** of the three realistic features and leaves the other two off.
That shows how much of NeSy_RL's gain over the myopic BIP each feature creates on its own.

| Folder | Bed types (point 1) | Realistic stays (point 2) | Urgent hospital waiting (point 4) |
|---|---|---|---|
| `A1_bed_types_only` | on | off | off |
| `A2_realistic_stays_only` | off | on | off |
| `A4_urgent_hospital_only` | off | off | on |
| reference: `../_backup_v17` | off | off | off |
| reference: `..` (Attempt2) | on | on | on |

What each switch means when it is **off** (in `config.py` of each folder):

- `ENABLE_BED_TYPES = False`: every bed is flexible, so care type doesn't matter.
- `ENABLE_REALISTIC_LOS = False`: memoryless (exponential) stays with the same mean per home.
  The daily discharge chance is 1 − e^(−1/mean stay), and there are no planned rehab discharge dates.
- `ENABLE_URGENT_HOSPITAL = False`: 10% high urgency, waiting at 5 per day (instead of 20% at 25 per day).

`_template/` holds the code with all switches on. With all on, it reproduces Attempt2 exactly.

Run everything with `zsh run_ablations.sh`:

1. Train the three ablations in parallel, each with its own `main.py` 14-day comparison.
2. Run each 40-world `evaluate.py`.
3. Write `ablation_summary.txt`.

Results per folder are in `run_log.txt`, `eval_log.txt`, `evaluation_results.csv` and `nesy_policy.pt`.
