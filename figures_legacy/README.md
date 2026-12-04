# Figures: legacy reward

These figures come from the grid run with the **earlier reward table**,
`domains/RDM_legacy.POMDP`. Its data is `experiments/results.csv` and `experiments/cells/`.

Under that table the learners converge to near always-MST. MON1 (active links) therefore
fails on average at every threshold level. See `docs/THRESHOLD-INVESTIGATION.md` §1–6.

The current figures are in [`../figures/`](../figures/). They use the joint-satisfaction
reward in `domains/RDM.POMDP` (§7 of the investigation). The reading guide in
[`../figures/README.md`](../figures/README.md) applies to both sets: the families, the
conventions and the time-average judging are the same.

Regenerate with:

```bash
python createCharts.py --grid --reward legacy
```
