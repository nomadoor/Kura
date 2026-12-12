# A RunPod run without its controller waits as long as the training took

Status: accepted owner decision.

Date: 2026-10-02

Updated: 2026-10-22 — the job runner no longer keeps a Pod for a person after
failed collections; it retries collection while the Pod exists. See "No Pod is
kept for a person".

Updated: 2026-10-10 — a training Pod arms its maximum lease when the Pod
starts, like a render session Pod, instead of when Kura first reaches it.

Updated: 2026-10-08 — a person or agent can move the lease deadline of a running
Pod, and Kura warns when training looks unlikely to finish inside it; see
"Changing the lease".

Updated: 2026-10-07 — the maximum lease starts when Kura first reaches the Pod,
not when the job starts.

Updated: 2026-10-05 — keeping outputs past the wait by stopping the Pod, or by
writing them to other storage, was evaluated and not adopted; see "Alternatives
measured".

## Context

Today only the local Kura controller collects a RunPod run's outputs and then
deletes the Pod. If the controller is gone when training ends, the Pod keeps
billing until its maximum lease, 12 hours by default. The controller can be
gone because of a closed session, a sleeping PC, or a stopped job runner. This
has happened.

The Pod cannot simply delete itself when training ends. Its disk is
disposable, so deleting it before collection destroys the trained outputs.
What is lost grows with the training time: deleting after a 30-minute run
loses little, while losing a 24-hour run is severe.

## Decision

**After training ends, the Pod waits for collection, then deletes itself.**

- By default the wait is the longer of 2 hours and the time the training took.
  `--unattended-wait <duration>` sets it explicitly, and `0` disables the
  post-training timer.
- The training time is measured from the remote job start, so it includes
  input transfer and model download.
- The maximum lease starts when the Pod starts: the start command Kura gives
  every training Pod sets the deadline and starts the guard before anything
  else, and the lease still ends everything. The start command runs when the
  Pod's container starts, so the time RunPod spends downloading the image
  before that bills outside the lease and the cost ceiling (amended 2026-10-10: it used to
  start when Kura first reached the Pod over SSH, so a Pod whose controller or
  job runner stopped before that contact had no timer; amended 2026-10-07: a
  Pod that failed before its job started used to have no timer at all). The
  start command's guard is the only one (amended 2026-10-19: a second guard
  Kura also started over SSH ran only on Pods this same Kura had just created,
  which already had the first), and the run records the deadline the Pod holds.
  The wait therefore never outlasts the lease time remaining when training
  ends: the lease can end the Pod before the wait finishes, so a run expected
  to take longer than the lease needs a lease covering training plus the wait.
- The billing confirmation shows the wait and the lease before launch, and the
  user can change both (`--unattended-wait`, `--max-lease`).
- A controller that starts collecting marks the Pod, so the timer waits for an
  in-progress download instead of deleting the Pod under it. The download
  re-touches the mark every minute while it works, and the timer honours only a
  mark touched within the last ten minutes (amended 2026-10-22): a downloader
  that dies mid-way (the PC sleeps, the runner is killed) leaves a stale mark,
  which counts as no collection, so the timer still deletes the Pod instead of
  leaving it to the lease.
- A copy from the Pod while training still runs (the checkpoint and
  training-state mirror) holds the same mark (amended 2026-12-13), so training
  that ends during a long copy does not start a wait that deletes the Pod under
  it. The copy stops touching the mark when it ends; the mark then protects the
  Pod for ten more minutes, which covers the follower noticing the exit and the
  terminal collection marking the Pod again.
- Elapsed time never ends a transfer to or from the Pod (amended 2026-12-13):
  a slow link is not a dead one. ssh keepalives end a connection the Pod stopped
  answering (about five minutes), the lease bounds the rest, and a stop request
  ends an upload to the Pod but lets a copy from it finish, since a stop deletes
  the Pod. Commands that move no data keep their own short limit.

**Optional relay storage: not adopted (2026-10-08)**

The job runner (`files-only-state-and-job-runner.md`) collects outputs when the
command that launched a run is gone, and the Pod waits at least two hours for
it, so only a PC that stays off longer loses outputs; the user accepts that.
The relay below was weighed against that remaining case and found too complex
for its return. The original design is kept for reference:

- When it is enabled, the Pod uploads its outputs to a relay destination
  after training and deletes itself immediately.
- Destinations are pluggable. A private Hugging Face repository comes first,
  using a write-scoped token; other storage follows.
- The controller downloads from the relay, verifies the files, and then
  deletes the relay copy. The relay is temporary transfer storage, not an
  archive.

## Changing the lease (2026-10-07)

The Pod keeps its lease deadline in a file and deletes itself once that time
passes. `kura run lease <run-id> <duration>` sets the deadline to that long from
now, after showing the current and the new deadline and taking the same
confirmation a launch takes; it is recorded in the run. Kura never moves the
deadline on its own: a longer lease is a billing decision.

A render session Pod keeps its deadline in the same file (2026-10-08), so the
same command changes it. Its lease starts when the Pod starts, as a training
Pod's does (2026-10-10): the Pod sets the deadline itself from the same start
command guard, the only one it runs.

While it follows a job, Kura estimates the time left from the training
progress. When training plus collection looks unlikely to finish before the
deadline, it warns once in the run's log and by notification, naming the
command that extends the lease.

## No Pod is kept for a person (2026-10-22)

A Pod is disposable: the job runner creates it, follows it, collects its
outputs, and deletes it, and when the runner is gone the Pod's own unattended
wait and lease delete it. One rule contradicted this. After three failed
collections of a job that had exited (about an hour), the runner recorded the
run as `recovery_required`, notified, stopped following, and left the Pod
alone for a person to collect and stop. That hold saved nothing: the Pod's
wait started when the job exited and its lease when the Pod started, so the
person had the same window with or without it, and the runner's hour-long
count ran against the Pod's own timers. What it did change is that a failure
that would clear (an edge error, a local reserve freed, a key re-read after
the runner restarts) was retried only by hand.

- A failed collection of a job that has exited is retried by the runner with
  its usual backoff, uncounted, while the Pod exists. The first failure
  notifies once, naming the reason's log, the bound, and `kura run download
  --force` to collect by hand; one helper notifies once for this and for a
  failed Pod delete. The lease is the bound that always holds: the unattended
  wait usually ends the Pod earlier, but it waits for, and gives way to, a
  collection that keeps its mark on the Pod fresh, so retried collections can
  leave only the lease to end it. When RunPod
  answers that the Pod is gone, the run ends `interrupted`: outputs not
  collected before it went are gone.
- A RunPod API key RunPod refuses (401 or 403, or `RUNPOD_API_KEY` not set)
  while the runner follows a launched Pod is retried the same way and notifies
  once through the same helper, naming the fix: set the key; each follower
  reads the secrets files when it starts, so the next try uses it. Without it
  the runner could never learn that the Pod's lease deleted it, so the run
  stayed `running`, unseen. `runpod_key_refused` is the one test for it, and a
  render's Pod delete that fails notifies once through the same helper as a
  training run's (2026-10-22).
- A failed collection never makes a run `recovery_required`. The state keeps one meaning:
  a collected run whose outputs or required training state cannot be
  published; its outputs are local and its Pod is deleted.
- Every run Pod still listed as billing is the runner's to delete once the
  run has finished; none is set aside for a person.
- A launch that fails before it records a Pod ends `launch_failed` on its
  first failure, as a Docker launch does: no Pod exists, so nothing bills or
  is lost. One cut short after its create intent waits for the lookup by
  name first, and one cut short in a capacity wait continues the wait when
  that lookup finds no Pod (`run-records-and-external-effects.md`). It used to be counted
  with the collection failures.
- Records: no reader is kept for a run an older Kura held (`recovery_required`
  with nothing downloaded). No workspace holds one, and its Pod is long gone
  at its lease; such a run is treated like any other finished run whose Pod
  may still bill.

Rejected: keeping the hold (it saves no outputs and stops the only automatic
retry while outputs can still be collected); extending the lease
automatically while held (a longer lease is a billing decision Kura never
makes, "Changing the lease"); a higher count (below the Pod's lifetime it
stops retrying while retrying costs nothing extra, above it it is never
reached).

## Consequences

- With the default wait, a short run left unattended now costs at most about
  two hours of idle Pod time instead of twelve.
- A long run keeps its outputs for at least as long as it took to produce
  them, unless the maximum lease expires first.
- The remote job script gains a post-exit timer. With the controller present,
  transfer, training, collection, and Pod stop are unchanged, so existing RunPod
  evidence carries over through a behavior-preserving identity migration; the
  unattended path is proven by its own real smokes.
- Implementing this showed that the previous Pod-side maximum lease had never
  worked: it called `runpodctl pod delete`, which the `runpodctl` RunPod
  preinstalls does not understand, and Python's default User-Agent is rejected
  by RunPod's edge. Pod-side deletion now reads the Pod-scoped
  `RUNPOD_API_KEY` from the init process and calls `podTerminate` (then
  `podStop`) with its own User-Agent; the maximum lease uses the same path.
- RunPod's `terminateAfter` create field was tried as a RunPod-side deadline;
  it was accepted at creation but not enforced, so Kura does not rely on it.
- Render session Pods had the same broken lease guards; they now use the same
  self-delete (`container_scripts/pod_self_delete.sh`).
- A Pod that deleted itself is a normal outcome, so `kura run reconcile` records
  a missing Pod as `interrupted` instead of failing.

## Alternatives measured (2026-10-05)

The loss that prompted this review came from the controller, not the Pod: an
agent host ended `kura run execute` after two hours. That is answered by a
controller that outlives the agent (`files-only-state-and-job-runner.md`) and,
until it ships, by `kura run execute` resuming collection of a running run.
Two ways to keep outputs past the wait were tried and set aside:

- **Stop instead of delete.** A stopped Pod keeps its volume disk, but that
  disk belongs to the physical machine, and the API starts a stopped Pod only
  when that machine has a free GPU again (`podResume` with `gpuCount: 0` is
  ignored; starting without a GPU is offered only in the RunPod console). A
  real smoke was refused for that reason. Keeping the whole workspace on the
  volume also bills about $1 a day for 150 GB while stopped.
- **Upload outputs elsewhere, then delete.** RunPod network volumes survive
  deletion but pin the Pod to one Secure Cloud datacenter, which removes most
  of the GPU types and prices Kura uses. A user-owned S3-compatible bucket
  written through controller-presigned URLs avoids credentials in the Pod but
  adds an account, an upload on the billed Pod, and new failure paths; it
  stays a candidate for users who leave their machine off for longer than the
  wait.

