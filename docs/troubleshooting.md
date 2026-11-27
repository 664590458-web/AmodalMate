# Troubleshooting and configuration

For installation and launch commands, start with the [README](../README.md#installation).

- **GPU unavailable:** Use the physical indices from `nvidia-smi`. At launch, each selected card must report at least 39,000 MiB total memory, at most 100 MiB in use and at most 5% utilization. Set the indices before preparing the task. An unavailable or locked card is not replaced with another card. MM and TRELLIS can share an index; per-job loading trades startup time for memory. Solidification still runs on the MM device and applies the same resource checks.
- **Setup refuses to overwrite a task:** Preparation binds the task to this checkout and its inputs. Use a fresh writable checkout for a fresh start; do not reuse a partially prepared task.
- **Controller connection:** `main.py` reads the checkout’s `.env`; exported variables take precedence. If you invoke the low-level controller directly, export the variables in its shell. The optional `AMODAL_MATE_MODEL` overrides the default model and changes the experiment. See the [configuration template](../.env.example).
- **Solid worker stops on memory:** Check host RAM as well as GPU memory. The solid stage enforces a 128 GiB host-memory limit.
- **Budget stop:** The example has ceilings of 600 model requests, 24 million reported tokens and 12 active hours. The operator limits can stop it earlier at 150 requests or 7 million tokens. Do not automatically replay a failed paid run.

### Custom experience library

To supply your own frozen library, pass `--initial-library DIRECTORY` during task preparation. The directory needs `snapshot/` and a sibling `manifest.json`. To inspect the expected format without preparing a GPU run, use `python tools/prepare_memory.py --output work/new-case-memory`. Use only trusted libraries: methods may reference executable attachments. The controller copies the snapshot into the case; new notes stay there.

### If a candidate review stops the run

For `review_stage` at the `candidates` stage, attach `candidate_review` only when accepting the candidate. If `verdicts.target_identity` is `false`, omit `candidate_review` and give the supporting observations in `reason`. This records a negative verdict; it does not approve a pose. Two identical controller rejections at the same decision point can stop the run with `ControllerContractStall`. Preserve the failed run and its usage records. Do not change the verdict to `true`, edit the ledger, or treat the candidate file as a final assembly.
