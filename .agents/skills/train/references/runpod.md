# Training on RunPod

A RunPod run trains on a rented GPU (a Pod) that bills by the hour. Kura creates the Pod,
sends the inputs (the dataset itself is copied to the Pod; say so with the price), follows the training, brings the outputs back, and deletes the Pod. The
user decides every cost.

## Before the yes

- Run `kura run plan` while the run is still a draft: it shows each requested GPU's stock and
  hourly price. Choose `compute.gpu` (a list, in order of preference) with the user, then
  compile and show the final plan.
- Show the **cost ceiling** with the hourly price: the most the Pod's GPU time can bill from when its
  container starts until its lease ends it. The image download before that, and disk storage,
  bill outside it; say so. When Kura says the ceiling is unknown, say why; do not estimate one.
- By default a run waits for its GPU when none is free (nothing bills while waiting); the plan
  says so. Prices may change while it waits.
- The Pod bills while the dataset uploads. The plan's `upload_time` gives the time at two
  example speeds; on a slow link a large dataset can take an hour or more, so say so with the price.
- Moving a run from this machine to RunPod, or to a dearer GPU, is a new cost decision, never a
  fix for a local failure.

## While it runs

- The upload is never cut for taking long. `upload` in `kura run status` shows how much was sent;
  a Pod that stops answering for about five minutes ends it, and the runner then deletes the Pod.
- The lease deletes the Pod 12 hours after its container starts, whatever happens here; the
  image download before that bills too. `kura run execute --max-lease <duration>` sets another
  length; the plan's cost ceiling is for 12 hours, so pass it only on the user's word. If Kura
  warns that training looks longer than the lease, tell the user and ask before
  `kura run lease <run-id> <duration>`; a longer lease is their billing decision.
- After training, if the outputs were not collected, the Pod waits (`--unattended-wait`, by
  default the longer of 2 hours and the job time) and then deletes itself.
- Kura's runner keeps following if your session ends. `kura run execute <run-id>` follows it
  again; it never creates a second Pod.
- Follow and collect a run on the machine that launched it. Kura's key for the Pod is kept on
  that machine only (WSL and Windows on one PC count as two), so another machine usually
  cannot reach the Pod.

## After it runs

- `pod_stopped_at` in `kura run status`: Kura deleted the Pod; it no longer bills.
  `pod_missing_at`: RunPod said the Pod no longer exists (it deleted itself or was deleted
  elsewhere); outputs it had not sent back are gone.
- The Pod's cost is `pod_gpu_cost` in `kura run status`; quote it, do not compute one.

## When something goes wrong

```sh
kura doctor runpod                    # the account, the key, Pods Kura knows about
kura run reconcile <run-id>           # look at the Pod and record what is true
kura run download <run-id>            # collect the outputs by hand (--force only when its refusal names it and the user agrees)
kura run stop <run-id>                # delete the Pod, only after the user's yes
```

`kura run stop` ends the training. Tell the user what stops and what is kept, and run it only
on their word. It refuses while the Pod holds work not collected yet and says how to collect
it; tell the user what would be lost, and add `--yes` only on their word. Report the cause
`runs/<run-id>/logs/runner.log` names. A missing or refused `RUNPOD_API_KEY` is the user's to
set with `kura secrets set RUNPOD_API_KEY`. If a request fails with a permission error before
it reaches RunPod, the agent may lack network access: see `.kura/reference/external-access.md`.
