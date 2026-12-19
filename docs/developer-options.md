# Additional options of the native verifier

The native verifier `sentryward-ptx` accepts the options below in addition to those that
`--help` lists. A normal run needs none of them.

A run that sets an option marked *budget* to a value other than its default
lists it in `internal.analysis_budgets`.

## Disk spill

Spilling is automatic; these options move or bound it.

| Option | Default | Effect |
| --- | --- | --- |
| `--spill-dir DIR` | the report's directory, else the working directory | Where the run's spill directory is made. |
| `--spill-limit-mib MIB` | the smaller of 400 GiB and the free space minus 50 GiB | The spill quota; 0 allows no spill. |

## Limits

| Option | Default | Recorded | Effect |
| --- | --- | --- | --- |
| `--max-steps-per-thread N` | 2^40 | budget | PTX instructions one thread may execute; threads that run one shared path together get 100·N steps as a group. A run that exceeds it reports `execution_step_limit_exceeded`. |
| `--smt-rlimit N` | 100,000 | budget | The first SMT resource units per address pair; an unknown is asked again with the budget doubled. At most 2^32-1. |
