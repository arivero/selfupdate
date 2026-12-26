# Help for computers with an older driver

One file, used in July 2026 on the L40S nodes of the cluster. Their graphics driver was too old for the PyTorch version of this repository,
so `scripts/l40s_exec.sh` runs the trainer with an older PyTorch from another project. One package there, `causal_conv1d`, had been compiled
for a newer system library than the nodes have.

[`l40s/sitecustomize.py`](l40s/sitecustomize.py) is loaded by Python at every start when `l40s_exec.sh` puts its folder on the path. If
`SELFUPDATE_DISABLE_CAUSAL_CONV1D=1` is set, it hides that package, and the Transformers library takes its slower replacement in PyTorch.
Otherwise it does nothing.

Nobody needs this on another computer. The wrapper also expects that other project's Python environment beside this repository. The whole
story is in [AGENTS.md](../AGENTS.md), section "L40S Cluster Environment".
