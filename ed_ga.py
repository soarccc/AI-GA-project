"""
ENCS3340 Project 1 - Emergency Department scheduling with a genetic algorithm

Each partner only edits the functions in their own sections.

    SECTION 0  shared   : instance file names + GA parameters
    SECTION 1  PARTNER A: input + lower bound
    SECTION 2  PARTNER A: decoder + validity check
    SECTION 3  PARTNER A: output (station schedules, Gantt chart)
    SECTION 4  PARTNER B: GA operators
    SECTION 5  PARTNER B: GA loop
    SECTION 6  PARTNER B: experiments + convergence plot
    SECTION 7  shared   : self-test + menu (main)

How the data looks (used everywhere):

    instance   = dictionary: patient ID -> list of (station, time)
                 {"P1": [("Triage", 5), ("Lab", 12), ...], "P2": [...], ...}

    chromosome = list of patient IDs, each patient once per operation
                 ["P2", "P1", "P3", "P2", ...]
                 the k-th time "P2" appears = P2's k-th operation

    schedule   = list of tuples, one per operation:
                 (patient, op_number, station, start, end)
                 e.g. ("P2", 0, "Registration", 0, 4)     op_number starts at 0

Run:  python ed_ga.py      then choose from the menu
      (instance: A, B, C, or a JSON file such as instances/A.json)
"""
import json
import random

import matplotlib.pyplot as plt

# =============================================================================
# SECTION 0 - SHARED
# =============================================================================
# The three test instances (Appendix A) are in JSON files next to this program.
# Typing A, B or C in the menu loads the matching file.
INSTANCE_FILES = {"A": "instances/A.json", "B": "instances/B.json", "C": "instances/C.json"}

# GA parameters (change these to compare settings)
POP_SIZE = 50
GENERATIONS = 300
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.2
TOURNAMENT_K = 3
ELITE = 2
MUTATION_TYPE = "swap"      # "swap" or "insert"


# =============================================================================
# SECTION 1 - PARTNER A: input + lower bound
# =============================================================================
def read_instance(filename):
    """Read a JSON file: {"P1": [["Triage", 5], ["Lab", 12], ...], "P2": [...], ...}"""
    f = open(filename)
    data = json.load(f)          # gives a dict: patient -> list of [station, time]
    f.close()

    instance = {}
    for patient in data:
        operations = []
        for station, time in data[patient]:
            operations.append((station, time))    # [station, time] -> (station, time)
        instance[patient] = operations
    return instance


def get_stations(instance):
    """All stations used by the instance, each once (taken from the operations)."""
    stations = []
    for patient in instance:
        for station, time in instance[patient]:
            if station not in stations:
                stations.append(station)
    return stations


def lower_bound(instance):
    """
    LB = max(longest patient total time, busiest station total time).
    Count every visit (a second Physician visit adds to the Physician's total).
    Expected: A = 64, B = 103, C = 272.
    """
    longest_patient = 0
    station_total = {}

    for patient in instance:
        # Start a new total for each patient.
        patient_total = 0

        for station, duration in instance[patient]:
            patient_total += duration

            # Keep adding to the same station, even on a second visit.
            if station not in station_total:
                station_total[station] = 0

            station_total[station] += duration

        if patient_total > longest_patient:
            longest_patient = patient_total

    busiest_station = 0
    for station in station_total:
        if station_total[station] > busiest_station:
            busiest_station = station_total[station]

    return max(longest_patient, busiest_station)


# =============================================================================
# SECTION 2 - PARTNER A: decoder + validity check
# =============================================================================
def decode(chromosome, instance):
    """
    Turn a chromosome into a schedule (list of tuples), reading left to right.

    Keep three dictionaries:
        next_op[patient]       -> which operation of this patient comes next (starts at 0)
        patient_ready[patient] -> time the patient's previous operation ended
        station_free[station]  -> time the station's last operation ended

    For each patient p in the chromosome:
        station, time = instance[p][next_op[p]]
        start = max(patient_ready[p], station_free[station])
        end   = start + time
        add (p, next_op[p], station, start, end) to the schedule, then update the three dicts

    Check: ["P2","P1","P3"] * 4 on instance A must give makespan 79.
    """
    next_op = {}        # Which operation comes next for each patient?
    patient_ready = {}  # When can each patient start again?
    station_free = {}   # When can each station serve another patient?
    schedule = []

    # Everyone starts at operation 0 and is ready at minute 0.
    for patient in instance:
        next_op[patient] = 0
        patient_ready[patient] = 0

    for patient in chromosome:
        # Find this patient's next station and service time.
        op_number = next_op[patient]
        station, duration = instance[patient][op_number]

        if station not in station_free:
            station_free[station] = 0

        # Wait until both the patient and the station are free.
        start = max(patient_ready[patient], station_free[station])
        end = start + duration

        operation = (patient, op_number, station, start, end)
        schedule.append(operation)

        # The patient and station are both busy until this operation ends.
        patient_ready[patient] = end
        station_free[station] = end
        next_op[patient] += 1

    return schedule


def makespan(schedule):
    """The largest end time in the schedule."""
    # The last row might finish before an earlier row.
    latest_end = 0

    for patient, op_number, station, start, end in schedule:
        if end > latest_end:
            latest_end = end

    return latest_end


def check_valid(schedule, instance):
    """
    Check the final schedule. Return a list of problems (strings); empty list = valid.
      1. every operation of every patient appears exactly once
      2. end - start equals the service time (no interruption)
      3. each patient's operation k starts at or after operation k-1 ends
      4. no two operations on the same station overlap
    """
    errors = []
    patient_times = {}
    station_visits = {}

    for patient in instance:
        patient_times[patient] = {}

    # Step 1. Check each operation against the original patient route.
    for row in schedule:
        if not isinstance(row, (list, tuple)) or len(row) != 5:
            errors.append(f"Malformed operation: {row}")
            continue

        patient, op_number, station, start, end = row

        # Skip rows we cannot look up safely.
        if not isinstance(patient, str) or patient not in instance:
            errors.append(f"Unknown patient: {patient}")
            continue

        route = instance[patient]
        if type(op_number) != int or op_number < 0 or op_number >= len(route):
            errors.append(f"{patient}: invalid operation number {op_number}")
            continue

        label = f"{patient} op {op_number}"
        correct_station, duration = route[op_number]

        if station != correct_station:
            errors.append(f"{label}: expected station {correct_station}, got {station}")

        if type(start) not in (int, float) or type(end) not in (int, float):
            errors.append(f"{label}: invalid times {start}, {end}")
            continue

        if start < 0:
            errors.append(f"{label}: negative start {start}")

        actual_duration = end - start
        if actual_duration != duration:
            errors.append(f"{label}: expected duration {duration}, got {actual_duration}")

        # Save the times by operation number so we can check the route later.
        if op_number in patient_times[patient]:
            errors.append(f"Duplicate {label}")
        else:
            patient_times[patient][op_number] = (start, end)

        # Put each station's visits together so we can check for overlaps.
        if not isinstance(station, str):
            continue

        if station not in station_visits:
            station_visits[station] = []

        station_visits[station].append((start, end, label))

    # Step 2. Read each patient's operations in order: 0, 1, 2, ...
    for patient in instance:
        previous_end = 0
        number_of_operations = len(instance[patient])

        for op_number in range(number_of_operations):
            if op_number not in patient_times[patient]:
                errors.append(f"Missing {patient} op {op_number}")
                continue

            start, end = patient_times[patient][op_number]

            if op_number > 0 and start < previous_end:
                errors.append(f"{patient} op {op_number}: out of order, ready at {previous_end}")

            previous_end = max(previous_end, end)

    # Step 3. Check one station at a time.
    for station in station_visits:
        visits = station_visits[station]
        visits.sort()  # Start time is first in each tuple.
        busy_until = 0
        current_operation = ""

        for start, end, label in visits:
            # Starting exactly when the previous visit ends is allowed.
            if current_operation != "" and start < busy_until:
                errors.append(f"{station}: {label} overlaps {current_operation} at {start}")

            if current_operation == "" or end > busy_until:
                busy_until = end
                current_operation = label

    return errors


# =============================================================================
# SECTION 3 - PARTNER A: output
# =============================================================================
def print_schedule(schedule):
    """For each station: its operations sorted by start time (patient, start, end). Then the makespan."""
    station_visits = {}

    for patient, op_number, station, start, end in schedule:
        if station not in station_visits:
            station_visits[station] = []

        station_visits[station].append((start, end, patient))

    print("Station schedules (minutes)")

    for station in station_visits:
        print()
        print(station)

        visits = station_visits[station]
        visits.sort()

        for start, end, patient in visits:
            print("  ", patient, "from", start, "to", end)

    print()
    print("Makespan:", makespan(schedule), "minutes")


def plot_gantt(schedule, title, filename):
    """One row per station, one colour per patient, label on each bar (plt.barh). Save to filename."""
    patients = []
    stations = []

    # Collect each name only once.
    for patient, op_number, station, start, end in schedule:
        if patient not in patients:
            patients.append(patient)

        if station not in stations:
            stations.append(station)

    # Use the same patient order even when the chromosome changes.
    patients.sort()
    patients.sort(key=len)  # Put P2 before P10.

    height = max(5, len(stations) + 1)
    plt.figure(figsize=(14, height))
    total_time = makespan(schedule)

    # Draw all the bars for one patient using the same color.
    palette = plt.get_cmap("tab20")
    if len(patients) > 20:
        palette = plt.get_cmap("hsv")

    for i in range(len(patients)):
        patient = patients[i]
        color = palette(i / len(patients))
        first_bar = True

        for row in schedule:
            patient_id, op_number, station, start, end = row
            if patient_id != patient:
                continue

            duration = end - start

            # Only the first bar needs a name in the legend.
            if first_bar:
                plt.barh(station, duration, left=start, color=color,
                         edgecolor="white", label=patient)
                first_bar = False
            else:
                plt.barh(station, duration, left=start, color=color,
                         edgecolor="white")

            # Skip labels on bars narrower than 4% of the timeline.
            if duration >= 0.04 * total_time:
                middle = start + duration / 2
                plt.text(middle, station, patient, ha="center", va="center",
                         fontsize=9, backgroundcolor="white")

    plt.title(f"{title} - Makespan {total_time} minutes")
    plt.xlabel("Time (minutes)")
    plt.ylabel("Station")
    plt.grid(axis="x", alpha=0.3)

    if patients:
        plt.legend(title="Patient", loc="center left", bbox_to_anchor=(1, 0.5))

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print("Saved", filename)


# =============================================================================
# SECTION 4 - PARTNER B: GA operators
# =============================================================================
def random_chromosome(instance):
    """
    Make a list with each patient repeated once per operation, e.g. [P1,P1,P1,P1,P2,...],
    then shuffle it (random.shuffle). Always a valid chromosome.
    """
    chromosome = []
    for patient in instance:
        for i in range (len(instance[patient])):
            chromosome.append(patient)
    random.shuffle(chromosome)
    return chromosome

def is_valid_chromosome(chromosome, instance):
    """True if every patient appears exactly len(instance[patient]) times and nothing else."""
    total_ops = 0
    for patient in instance:
        count = 0
        for gene in chromosome:
            if gene == patient:
                count+=1
        if count != len(instance[patient]):
            return False
        total_ops +=  len(instance[patient])
    return len(chromosome) == total_ops


def fitness(chromosome, instance):
    """Makespan of the decoded chromosome. Lower is better."""
    schedule = decode(chromosome, instance)
    return makespan(schedule)

    
def tournament_select(population, scores, k):
    """Pick k random chromosomes; return a copy of the one with the lowest score (makespan)."""
    picked = random.sample(range(len(population)), k)   # k different random indices

    best = picked[0]
    for i in picked:
        if scores[i] < scores[best]:                    # lower makespan = better
            best = i

    return population[best].copy()                      # copy, so changing the child won't change the parent
    

def pox_crossover(parent1, parent2, patients):
    """
    POX (draw.io page 2):
      1. choose a random group S of patients (not empty, not all of them)
      2. child1: start with parent1; keep S's genes where they are; fill the other
         positions, left to right, with the non-S genes in the order they appear in parent2
      3. child2: the same with parent1 and parent2 swapped (same S)
    Return child1, child2
    """
    if len(patients) < 2:
        return parent1.copy(), parent2.copy()

    # 1. random group S: at least 1 patient, at most all but one
    size = random.randint(1, len(patients) - 1)
    S = random.sample(patients, size)

    child1 = make_pox_child(parent1, parent2, S)
    child2 = make_pox_child(parent2, parent1, S)
    return child1, child2

def make_pox_child(keep_parent, fill_parent, S):    #Helper Function
    """S genes stay where they are in keep_parent; the gaps get the other genes in fill_parent's order."""
    # genes from fill_parent that are NOT in S, in their order
    fillers = []
    for gene in fill_parent:
        if gene not in S:
            fillers.append(gene)
    
    child = []
    next_filler = 0
    for gene in keep_parent:
        if gene in S:
            child.append(gene)
        else:
            child.append(fillers[next_filler])
            next_filler += 1
    return child


def swap_mutation(chromosome):
    """Return a COPY with two random positions swapped."""
    if len(chromosome) < 2: return chromosome.copy()
    pos1 = random.randint(0, len(chromosome)-1)
    pos2 = random.randint(0, len(chromosome)-1)

    while pos2 == pos1:
        pos2 = random.randint(0, len(chromosome)-1)
        
    chrom_copy= chromosome.copy()
    chrom_copy[pos1], chrom_copy[pos2] = chrom_copy[pos2], chrom_copy[pos1]
    return chrom_copy

def insert_mutation(chromosome):
    """Return a COPY with one random gene taken out and put back at another random position."""
    chrom_copy = chromosome.copy()

    old_pos = random.randint(0, len(chrom_copy)-1)
    gene = chrom_copy.pop(old_pos)

    new_pos = random.randint(0, len(chrom_copy))
    while new_pos == old_pos:                         # same spot = no change, pick again
        new_pos = random.randint(0, len(chrom_copy))
    chrom_copy.insert(new_pos, gene)                  # put it back (length is back to normal)
    return chrom_copy


# =============================================================================
# SECTION 5 - PARTNER B: GA loop
# =============================================================================
def run_ga(instance, seed):     # The GA loop algorithm
    """
    random.seed(seed)    <- once, at the start, so the same seed gives the same run
    population = POP_SIZE random chromosomes
    repeat GENERATIONS times:
        scores = fitness of each chromosome
        save best and average score of this generation in two lists
        new population = copies of the ELITE best chromosomes
        while new population is smaller than POP_SIZE:
            pick 2 parents with tournament_select
            with probability CROSSOVER_RATE: pox_crossover, else copy the parents
            with probability MUTATION_RATE: mutate each child (swap or insert, see MUTATION_TYPE)
            add the children
    Return best_chromosome, best_makespan, best_history, average_history
    """
    random.seed(seed)
    patients = list(instance.keys())

    # 1. initial population: POP_SIZE random (always valid) chromosomes
    population = []
    for i in range(POP_SIZE):
        population.append(random_chromosome(instance))

    best_chromosome = None
    best_makespan = None
    best_history = []          # best makespan of each generation (for the plot)
    average_history = []       # average makespan of each generation (for the plot)

    for generation in range(GENERATIONS):
        scores = []

        # 2. evaluate every chromosome
        for chromosome in population:
            scores.append(fitness(chromosome, instance))

        # 3. remember the best chromosome ever seen
        for i in range(len(population)):
            if best_makespan is None or scores[i] < best_makespan:
                best_makespan = scores[i]
                best_chromosome = population[i].copy()
            
        # 4. record this generation
        best_history.append(min(scores))
        average_history.append(sum(scores) / len(scores))

        # 5. elitism: rank chromosomes by score, copy the ELITE best unchanged
        ranked = []
        for i in range(len(population)):
            ranked.append((scores[i],i))    # (Makespan, index)
        ranked.sort()                       # sorts by makespan, smallest first

        new_population = []
        for _, i in ranked[:ELITE]:
            new_population.append(population[i].copy())

        # 6. fill the rest with children
        while len(new_population) < POP_SIZE:
            parent1 = tournament_select(population, scores, TOURNAMENT_K)
            parent2 = tournament_select(population, scores, TOURNAMENT_K)


            if random.random() < CROSSOVER_RATE:
                child1, child2 = pox_crossover(parent1, parent2, patients)
            else:
                child1, child2 = parent1, parent2  # tournament_select already returns copies

            if random.random() < MUTATION_RATE:
                child1 = mutate(child1)
            if random.random() < MUTATION_RATE:
                child2 = mutate(child2)

            new_population.append(child1)
            if len(new_population) < POP_SIZE:     # don't go over POP_SIZE
                new_population.append(child2)

        population = new_population

    return best_chromosome, best_makespan, best_history, average_history


def mutate(chromosome):
    """Apply the mutation chosen in MUTATION_TYPE ("swap" or "insert")."""
    if MUTATION_TYPE == "swap":
        return swap_mutation(chromosome)
    else:
        return insert_mutation(chromosome)
    

# =============================================================================
# SECTION 6 - PARTNER B: experiments
# =============================================================================
def run_five_seeds(instance, seeds):
    """Run the GA once per seed. Print each makespan, then best, mean, LB and gap %."""
    lb = lower_bound(instance)
    makespans = []
    best_result = None
    print("Seed    Makespan")
    for seed in seeds:
        result = run_ga(instance, seed)
        makespans.append(result[1])
        print(seed, "    ", result[1])

        if best_result is None or result[1] < best_result[1]:
            best_result = result                   # keep the best run, for the Gantt chart

    best = min(makespans)
    mean = sum(makespans) / len(makespans)
    gap = (best - lb) / lb * 100

    print("Best makespan:", best)
    print("Mean makespan:", round(mean, 1))
    print("Lower bound:  ", lb)
    print("Gap to LB:    ", round(gap, 1), "%")

    return best_result


def plot_convergence(best_history, average_history, lb, title, filename):
    """Best and average makespan per generation, dashed line at LB. Save to filename."""
    generations = range(1, len(best_history) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(generations, best_history, label="Best makespan")
    plt.plot(generations, average_history, label="Average makespan")
    plt.axhline(lb, linestyle="--", color="gray", label="Lower bound (" + str(lb) + ")")

    plt.xlabel("Generation")
    plt.ylabel("Makespan (minutes)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.close()
    print("Saved", filename)


# =============================================================================
# SECTION 7 - SHARED: self-test + menu
# =============================================================================
def self_test():
    """Expected values from the draw.io examples (uses the original A, B and C files)."""
    A = read_instance(INSTANCE_FILES["A"])
    B = read_instance(INSTANCE_FILES["B"])
    C = read_instance(INSTANCE_FILES["C"])
    page1 = ["P2", "P1", "P3"] * 4

    assert lower_bound(A) == 64
    assert lower_bound(B) == 103
    assert lower_bound(C) == 272
    assert makespan(decode(page1, A)) == 79

    parent_b = ["P3", "P2", "P1", "P1", "P2", "P3", "P2", "P1", "P3", "P1", "P2", "P3"]
    assert makespan(decode(parent_b, A)) == 74

    c = page1.copy()
    c[5], c[6] = c[6], c[5]
    assert makespan(decode(c, A)) == 76

    # make P1's Physician (8th operation placed) overlap P2's Physician -> must be reported
    s = decode(page1, A)
    p, k, station, start, end = s[7]
    s[7] = (p, k, station, 30, 45)
    assert len(check_valid(s, A)) > 0

    for instance in [A, B, C]:
        for i in range(100):
            x = random_chromosome(instance)
            y = random_chromosome(instance)
            before = x.copy()
            child1, child2 = pox_crossover(x, y, list(instance.keys()))
            assert is_valid_chromosome(child1, instance)
            assert is_valid_chromosome(child2, instance)
            assert is_valid_chromosome(swap_mutation(x), instance)
            assert is_valid_chromosome(insert_mutation(x), instance)
            assert x == before                                  # mutation must not change x
            assert check_valid(decode(x, instance), instance) == []
    print("All self-tests passed.")


def choose_instance():
    """Ask for A, B, C or the name of a JSON file. Returns (name, instance)."""
    answer = input("Instance (A, B, C or a JSON file name): ").strip()
    if answer.upper() in INSTANCE_FILES:
        return answer.upper(), read_instance(INSTANCE_FILES[answer.upper()])
    name = answer.replace("\\", "/").split("/")[-1].replace(".json", "")   # "instances/C.json" -> "C"
    return name, read_instance(answer)


def show_result(name, instance, best_chromosome, best_history, average_history, label):
    """Print the schedule, LB, gap and validity, then save the Gantt chart and convergence plot."""
    schedule = decode(best_chromosome, instance)
    lb = lower_bound(instance)
    best = makespan(schedule)

    print()
    print_schedule(schedule)
    print("Lower bound:", lb)
    print("Gap to LB:  ", round((best - lb) / lb * 100, 1), "%")

    errors = check_valid(schedule, instance)
    if errors == []:
        print("Schedule is VALID")
    else:
        print("Schedule is NOT valid:")
        for error in errors:
            print("  ", error)

    plot_gantt(schedule, "Instance " + name + " (" + label + ")", "gantt_" + name + ".png")
    plot_convergence(best_history, average_history, lb,
                     "Instance " + name + " (" + label + ")", "convergence_" + name + ".png")


def main():
    """
    Menu with input():
        1. run the GA once   -> ask instance and seed, show the schedule, LB, gap, validity, plots
        2. run 5 seeds       -> ask instance, run_five_seeds([1, 2, 3, 4, 5]), plots for the best run
        3. self-test         -> self_test()
        4. quit
    """
    while True:
        print()
        print("1. Run the GA once")
        print("2. Run 5 seeds (1-5)")
        print("3. Self-test")
        print("4. Quit")
        choice = input("Choose: ").strip()

        if choice == "1":
            name, instance = choose_instance()
            seed = int(input("Seed: "))
            best_chromosome, best_makespan, best_history, average_history = run_ga(instance, seed)
            show_result(name, instance, best_chromosome, best_history, average_history,
                        "seed " + str(seed))

        elif choice == "2":
            name, instance = choose_instance()
            best = run_five_seeds(instance, [1, 2, 3, 4, 5])
            show_result(name, instance, best[0], best[2], best[3], "best of 5 seeds")

        elif choice == "3":
            self_test()

        elif choice == "4":
            break

        else:
            print("Please choose 1, 2, 3 or 4.")


main()