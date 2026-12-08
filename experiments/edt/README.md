# EDT-loss experiments

The experiments for PR #291 (EDT loss, distance modulation) and the point-cloud work (#292–#295) run on the integration branch `claude/exp/edt-pointcloud-experiments`. That branch merges #295 (which already contains #291, #292 and #293) and #294.

The specification is in [`HANDOFF.md`](HANDOFF.md).

## Decisions taken for the handoff's open questions
- **Compute.** The machine is a 4-core CPU with 15 GB RAM and **no GPU**. Every benchmark is CPU-only, with the thread count fixed and recorded in each result file. GPU-only methods (KeOps, pytorch3d knn) are replaced by nitorch's chunked exact `nearest_neighbours` (torch) and scipy's `cKDTree`. The GPU numbers in the handoff remain to be measured on a GPU machine.
- **Point-to-plane and local-Jacobian modulation.** These are experiment-only code under `experiments/edt/common/`, not library options, until the results justify adding them.
- **Real data.** Only hosts allowed by the session's network policy are used: zenodo.org (TopCoW, Lung250M-4B) and projects.ics.forth.gr (FIRE). DIR-Lab requires registration and is not used. Learn2Reg NLST is used only if it is mirrored on zenodo.
- **Library bugs.** An experiment that reveals a bug adds a failing test in `nitorch/tests/`, marked `xfail(strict=True)` with the reason. The library is not changed on this branch; the fix goes to the PR that owns the code.

## Layout
`expN_<name>/` contains `run.py` (with seeds and configuration), `results/` (CSV/JSON and PNG plots) and `SUMMARY.md` (expected vs observed). Large data and downloads stay outside the repository, under `/home/user/data`.
