# Musa's data

Failure data of 16 software systems collected by J. D. Musa and distributed by the Data and Analysis Center for Software (DACS).

> J. D. Musa, "Software Reliability Data," Technical Report, Data and Analysis Center for Software, Rome Air Development Center, Griffiss AFB, New York, 1979.

## Files

Each system has two files. The file name is the system name used in the report (`sys1` = System 1, `sys14c` = System 14C, `ss1a` = System SS1A, ...).

- `<system>.csv` — fault time data (`time,fault,indicator`): the times between failures in seconds, followed by one last row with `indicator` = 0 giving the time from the last failure to the end of the observation.
- `<system>g.csv` — grouped data (`time,fault`): the number of failures per working day.

See the [top-level README](../README.md#file-formats) for the column definitions.

## Systems

| System | Failures | Total time (s) | Days | Phase | Size (instructions) |
|---|---:|---:|---:|---|---|
| sys1 | 136 | 91,208 | 96 | System test and operations | 21,700 |
| sys2 | 54 | 118,006 | 74 | System test and operations | 27,700 |
| sys3 | 38 | 77,537 | 56 | System test and operations | 23,400 |
| sys4 | 53 | 66,647 | 72 | System test and operations | 33,500 |
| sys5 | 831 | 21,188,266 | 432 | System test | 2,445,000 |
| sys6 | 73 | 5,540 | 64 | Subsystem test | 5,700 |
| sys14c | 36 | 16,556,340 | 192 | Operations | Hundreds of thousands |
| sys17 | 38 | 282,600 | 64 | System test | 61,900 |
| sys27 | 41 | 6,477,878 | 96 | System test | 126,100 |
| sys40 | 101 | 20,960,926 | 364 | System test | 180,000 |
| ss1a | 112 | 16,780,320 | 151 | Operations | Hundreds of thousands |
| ss1b | 375 | 50,302,086 | 663 | Operations | Hundreds of thousands |
| ss1c | 277 | 29,149,700 | 472 | Operations | Hundreds of thousands |
| ss2 | 192 | 57,665,156 | 665 | Operations | Hundreds of thousands |
| ss3 | 278 | 55,734,718 | 665 | Operations | Hundreds of thousands |
| ss4 | 196 | 49,836,822 | 635 | Operations | Hundreds of thousands |

- **Failures** is the number of rows with `indicator` = 1 in `<system>.csv`; it equals the sum of `fault` in `<system>g.csv` for every system.
- **Total time** is the sum of `time` in `<system>.csv`, including the last (failure-free) interval.
- **Days** is the number of rows in `<system>g.csv`.
- **Phase** and **Size** follow the description of the same data in the R package [Rsrat](https://github.com/SwReliab/Rsrat) (data set `dacs`).

## Notes

- **Time unit.** The times are in seconds. For sys1--sys4 and sys6, the total is well under one hour per working day, which is consistent with execution (CPU) time. For the systems observed in operation (sys14c, ss1a--ss4), the total time amounts to about 17--31 hours per day of the grouped data, which suggests that these are measured in running (clock) time rather than CPU time. Check the original report before relying on the unit for these systems.
- **Relation to the metrics data.** sys2 and sys3 agree with DS4 and DS5 in [metrics](../metrics/README.md) in the number of failures (54 and 38) and in the total execution time (32.8 and 21.5 CPU hours).
- **Other public copies.** The same data are available in other collections, e.g., [Derek-Jones/Reliability-data](https://github.com/Derek-Jones/Reliability-data), which takes them from the CD-ROM of the *Handbook of Software Reliability Engineering* (M. R. Lyu, ed., 1996). The times between failures of sys1 and ss3 are identical to `SYS1.csv` and `SS3.csv` there. For ss4, one value differs: the 109th interval is 597780 here and 997780 in `SS4.csv`. In addition, `SS4.csv` counts the last interval (1347540) as a failure, whereas here it is the failure-free interval at the end.
- `SYS2.csv` and `SYS3.csv` in that collection (86 and 207 rows) are different data from sys2 and sys3 here (54 and 38 failures), despite the names.
