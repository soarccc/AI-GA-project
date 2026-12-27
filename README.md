# ENCS3340 Project 1: ED Scheduling with a Genetic Algorithm

**Students:** Sara Abu Rub 1241214 , Miral Khalil 1240722

## Requirements

Python 3 and matplotlib:

```bash
python -m pip install matplotlib
```

## How to run

From inside the project folder (so `instances/` can be found):

```bash
python ed_ga.py
```

Then choose from the menu:

- `1` run the GA once: enter the instance (`A`, `B` or `C`) and a seed
- `2` run seeds 1 to 5: enter the instance (`A`, `B` or `C`)
- `3` self-test
- `4` quit

## Output

Printed in the terminal:

- each station's schedule: patient, start and end time, sorted by start time
- the makespan, the lower bound and the gap to the lower bound
- the validity check: `Schedule is VALID`, or a list of every violation
- option 2 only: the makespan of each seed, then the best, the mean and the gap

Saved in the project folder:

- `gantt_<instance>.png`: Gantt chart, one row per station, one colour per patient
- `convergence_<instance>.png`: best and average makespan per generation, with the lower bound

## Input

Instances are JSON files in `instances/`, one line per patient with their ordered `[station, time]` pairs:

```json
{
  "P1": [["Triage", 5], ["Lab", 12], ["Physician", 15], ["Discharge", 5]]
}
```

To use another instance, type its file name instead of A/B/C (e.g. `instances/my_case.json`).

GA parameters (population size, generations, crossover and mutation rates, mutation type) are
constants at the top of `ed_ga.py`.