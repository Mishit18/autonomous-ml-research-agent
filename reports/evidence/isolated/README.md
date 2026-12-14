# Isolated worker evidence

The `task-361235-linear/` run was executed through `experimentforge execute-isolated` in the
digest-pinned Linux worker image. It used the checksum-pinned Airfoil cache, one official split,
two CPUs, 2 GB RAM, a 120-second limit, and no network. It completed with RMSE
`4.869698629539071`, exactly matching the native reference score.

`boundary-probe.json` records a separate live container probe. From inside the container it
observed UID/GID `65532`, zero effective capabilities, `NoNewPrivs=1`, a failed root-filesystem
write, and a failed external connection. Docker inspection independently confirmed network mode
`none`, a read-only root, no privilege, all capabilities dropped, IPC disabled, no published ports,
and the configured CPU, RAM, swap, PID, and file-descriptor limits.

These are development trust-boundary artifacts. The final locked policy suite must repeat and
broaden these checks before v1.0.0.
