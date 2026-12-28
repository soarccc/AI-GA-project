"""
ENCS3340 Project 1 - Emergency Department scheduling with a genetic algorithm

Name: Sara Abu Rub 1241214
Partner: Miral Khalil 1240722

Data used throughout the program:

    instance   = dict: patient ID -> ordered list of (station, service time)
                 {"P1": [("Triage", 5), ("Lab", 12), ...], "P2": [...], ...}

    chromosome = list of patient IDs, each patient once per operation
                 ["P2", "P1", "P3", "P2", ...]
                 the k-th time a patient appears is that patient's k-th operation

    schedule   = list of tuples, one per operation:
                 (patient, op_number, station, start, end), op_number starts at 0

Run:  python ed_ga.py   and choose from the menu
      (instance: A, B, C, or a JSON file such as instances/A.json)
"""
import json
import random

import matplotlib.pyplot as plt

# =============================================================================
# Instances and GA parameters
# =============================================================================
# Test instances A, B and C (Appendix A). Typing A, B or C in the menu loads the file.
INSTANCE_FILES = {"A": "instances/A.json", "B": "instances/B.json", "C": "instances/C.json"}

# GA parameters
POP_SIZE = 100
GENERATIONS = 300
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.2
TOURNAMENT_K = 3
ELITE = 2
MUTATION_TYPE = "swap"      # "swap" or "insert"


# =============================================================================
# Input and lower bound
# =============================================================================

def read_instance(filename):
    """Read an instance from a JSON file: {"P1": [["Triage", 5], ["Lab", 12], ...], ...}"""
    f = open(filename)
    data = json.load(f)
    f.close()

    instance = {}
    for patient in data:
        operations = []
        for station, time in data[patient]:
            operations.append((station, time))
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
    LB = max(longest patient total service time, busiest station total service time).
    Every visit counts, so a second Physician visit adds to the Physician's total.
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
# Decoder and validity check
# =============================================================================

def decode(chromosome, instance):
    """
    Semi-active decoder: read the chromosome left to right and start each operation
    at max(time the patient is ready, time the station is free).
    Returns the schedule as a list of (patient, op_number, station, start, end).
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
    Check a schedule independently of the decoder. Returns a list of problems;
    an empty list means the schedule is valid. Checks that:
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
# Output: station schedules and Gantt chart
# =============================================================================

def print_schedule(schedule):
    """Print each station's operations sorted by start time, then the makespan."""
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
    """Save a Gantt chart: one row per station, one colour per patient."""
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

    height = max(3.5, 0.5 * len(stations) + 1)   # 4.5 inches for 7 stations
    plt.figure(figsize=(10, height))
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
# GA operators
# =============================================================================

def random_chromosome(instance):
    """Each patient repeated once per operation, in random order (always valid)."""
    # One gene per operation, e.g. P1 with 4 operations -> P1 appears 4 times
    chromosome = []
    for patient in instance:
        for i in range(len(instance[patient])):
            chromosome.append(patient)

    # Shuffling changes the order only, not the counts, so the result is always valid
    random.shuffle(chromosome)
    return chromosome


def is_valid_chromosome(chromosome, instance):
    """True if every patient appears once per operation and nothing else is in the list."""
    total_ops = 0
    for patient in instance:
        # Count this patient's genes; it must equal the number of its operations
        count = 0
        for gene in chromosome:
            if gene == patient:
                count += 1
        if count != len(instance[patient]):
            return False
        total_ops += len(instance[patient])

    # Same total length means there are no extra or unknown IDs
    return len(chromosome) == total_ops


def fitness(chromosome, instance):
    """Makespan of the decoded chromosome (lower is better)."""
    # chromosome -> schedule -> makespan; the GA minimizes this value
    schedule = decode(chromosome, instance)
    return makespan(schedule)


def tournament_select(population, scores, k):
    """Pick k different chromosomes at random and return a copy of the one with the lowest makespan."""
    # Pick indices, not chromosomes, so we can look up each one's score:
    # scores[i] is the makespan of population[i]
    picked = random.sample(range(len(population)), k)   # k different indices

    # Find the lowest makespan among the k picked ones
    best = picked[0]
    for i in picked:
        if scores[i] < scores[best]:
            best = i

    return population[best].copy()      # a copy, so changing the child never changes the parent


def pox_crossover(parent1, parent2, patients):
    """
    Precedence Operation Crossover (POX).
    A random group S of patients (not empty, not all of them) keeps its genes at their
    positions from one parent; the other positions are filled, left to right, with the
    remaining genes in the order of the other parent. Returns two children.
    """
    # With one patient there is nothing to mix
    if len(patients) < 2:
        return parent1.copy(), parent2.copy()

    # Group S: at least 1 patient, at most all but one.
    # Empty S or all patients in S would just copy one parent.
    size = random.randint(1, len(patients) - 1)
    S = random.sample(patients, size)

    # Same S for both children, with the parents' roles swapped
    child1 = make_pox_child(parent1, parent2, S)
    child2 = make_pox_child(parent2, parent1, S)
    return child1, child2


def make_pox_child(keep_parent, fill_parent, S):
    """Build one POX child: genes of S stay as in keep_parent, the gaps follow fill_parent's order."""
    # Genes of fill_parent that are not in S, in their order
    fillers = []
    for gene in fill_parent:
        if gene not in S:
            fillers.append(gene)

    # Walk through keep_parent: S genes stay in place, every other position
    # takes the next filler. The number of gaps equals len(fillers), so the
    # fillers never run out, and each patient keeps its number of genes.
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
    """Return a copy with the genes at two random positions swapped."""
    # Needs at least 2 genes, otherwise the while loop below never ends
    if len(chromosome) < 2:
        return chromosome.copy()

    # Two different random positions
    pos1 = random.randint(0, len(chromosome) - 1)
    pos2 = random.randint(0, len(chromosome) - 1)
    while pos2 == pos1:
        pos2 = random.randint(0, len(chromosome) - 1)

    # Work on a copy so the parent in the population is not changed.
    # Swapping only reorders genes, so the counts (and validity) stay the same.
    chrom_copy = chromosome.copy()
    chrom_copy[pos1], chrom_copy[pos2] = chrom_copy[pos2], chrom_copy[pos1]
    return chrom_copy


def insert_mutation(chromosome):
    """Return a copy with one random gene moved to another random position."""
    chrom_copy = chromosome.copy()

    # pop() removes the gene and returns it; the list is now one shorter
    old_pos = random.randint(0, len(chrom_copy) - 1)
    gene = chrom_copy.pop(old_pos)

    # New position can be 0 .. len (len = the very end); the same spot would change nothing
    new_pos = random.randint(0, len(chrom_copy))
    while new_pos == old_pos:
        new_pos = random.randint(0, len(chrom_copy))

    # Genes between the two positions shift by one, so insert changes more than swap
    chrom_copy.insert(new_pos, gene)
    return chrom_copy


def mutate(chromosome):
    """Apply the mutation chosen in MUTATION_TYPE ("swap" or "insert")."""
    if MUTATION_TYPE == "swap":
        return swap_mutation(chromosome)
    else:
        return insert_mutation(chromosome)


# =============================================================================
# GA loop
# =============================================================================

def run_ga(instance, seed):
    """
    Run the GA with the given seed for GENERATIONS generations.
    Returns best_chromosome, best_makespan, best_history, average_history.
    """
    # Seed once at the start: the same seed always gives the same run
    random.seed(seed)
    patients = list(instance.keys())

    # Initial population
    population = []
    for i in range(POP_SIZE):
        population.append(random_chromosome(instance))

    best_chromosome = None
    best_makespan = None
    best_history = []          # best makespan of each generation
    average_history = []       # average makespan of each generation

    for generation in range(GENERATIONS):
        scores = []

        # Evaluate every chromosome
        for chromosome in population:
            scores.append(fitness(chromosome, instance))

        # Remember the best chromosome seen in any generation (this is what we return)
        for i in range(len(population)):
            if best_makespan is None or scores[i] < best_makespan:
                best_makespan = scores[i]
                best_chromosome = population[i].copy()

        # Record this generation for the convergence plot
        best_history.append(min(scores))
        average_history.append(sum(scores) / len(scores))

        # Elitism: copy the ELITE best chromosomes unchanged, so the best
        # makespan can never get worse from one generation to the next
        ranked = []
        for i in range(len(population)):
            ranked.append((scores[i], i))   # (makespan, index)
        ranked.sort()                       # smallest makespan first

        new_population = []
        for _, i in ranked[:ELITE]:
            new_population.append(population[i].copy())

        # Fill the rest of the population with children:
        # selection -> crossover (probability CROSSOVER_RATE) -> mutation (probability MUTATION_RATE)
        while len(new_population) < POP_SIZE:
            parent1 = tournament_select(population, scores, TOURNAMENT_K)
            parent2 = tournament_select(population, scores, TOURNAMENT_K)

            # random.random() is in [0, 1), so this is true with probability CROSSOVER_RATE
            if random.random() < CROSSOVER_RATE:
                child1, child2 = pox_crossover(parent1, parent2, patients)
            else:
                child1, child2 = parent1, parent2  # tournament_select already returns copies

            if random.random() < MUTATION_RATE:
                child1 = mutate(child1)
            if random.random() < MUTATION_RATE:
                child2 = mutate(child2)

            new_population.append(child1)
            if len(new_population) < POP_SIZE:     # children come in pairs; don't go over POP_SIZE
                new_population.append(child2)

        # The children become the next generation
        population = new_population

    return best_chromosome, best_makespan, best_history, average_history


# =============================================================================
# Experiments and convergence plot
# =============================================================================

def run_five_seeds(instance, seeds):
    """Run the GA once per seed and print each makespan, the best, mean, LB and gap. Returns the best run."""
    lb = lower_bound(instance)
    makespans = []
    best_result = None
    print("Seed    Makespan")
    for seed in seeds:
        # result = (best_chromosome, best_makespan, best_history, average_history)
        result = run_ga(instance, seed)
        makespans.append(result[1])
        print(seed, "    ", result[1])

        # Keep the best run so its Gantt chart and convergence plot can be drawn
        if best_result is None or result[1] < best_result[1]:
            best_result = result

    best = min(makespans)
    mean = sum(makespans) / len(makespans)
    gap = (best - lb) / lb * 100       # how far the best makespan is above the lower bound, in %

    print("Best makespan:", best)
    print("Mean makespan:", round(mean, 1))
    print("Lower bound:  ", lb)
    print("Gap to LB:    ", round(gap, 1), "%")

    return best_result


def plot_convergence(best_history, average_history, lb, title, filename):
    """Save a plot of the best and average makespan per generation, with the lower bound."""
    generations = range(1, len(best_history) + 1)

    plt.figure(figsize=(9, 3.5))
    plt.plot(generations, best_history, label="Best makespan")
    plt.plot(generations, average_history, label="Average makespan")
    # Horizontal dashed line: no schedule can be below the lower bound
    plt.axhline(lb, linestyle="--", color="gray", label="Lower bound (" + str(lb) + ")")

    plt.xlabel("Generation")
    plt.ylabel("Makespan (minutes)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()                  # keep the axis labels inside the image
    plt.savefig(filename)
    plt.close()                         # clear the figure so the next plot starts empty
    print("Saved", filename)


# =============================================================================
# Self-test and menu
# =============================================================================

def self_test():
    """Check the functions against hand-worked examples on the original A, B and C files."""
    A = read_instance(INSTANCE_FILES["A"])
    B = read_instance(INSTANCE_FILES["B"])
    C = read_instance(INSTANCE_FILES["C"])
    example = ["P2", "P1", "P3"] * 4

    assert lower_bound(A) == 64
    assert lower_bound(B) == 103
    assert lower_bound(C) == 272
    assert makespan(decode(example, A)) == 79

    parent_b = ["P3", "P2", "P1", "P1", "P2", "P3", "P2", "P1", "P3", "P1", "P2", "P3"]
    assert makespan(decode(parent_b, A)) == 74

    c = example.copy()
    c[5], c[6] = c[6], c[5]
    assert makespan(decode(c, A)) == 76

    # Moving P1's Physician visit onto P2's must be reported as an overlap
    s = decode(example, A)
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
            assert x == before        # mutation must not change the parent
            assert check_valid(decode(x, instance), instance) == []
    print("All self-tests passed.")


def choose_instance():
    """Ask for A, B, C or the name of a JSON file. Returns (name, instance), or (None, None)."""
    answer = input("Instance (A, B, C or a JSON file name): ").strip()
    if answer.upper() in INSTANCE_FILES:
        return answer.upper(), read_instance(INSTANCE_FILES[answer.upper()])

    # Any other answer is a file name; a missing or broken file goes back to the menu
    try:
        instance = read_instance(answer)
    except (OSError, ValueError):
        print("Could not read the instance file:", answer)
        return None, None
    name = answer.replace("\\", "/").split("/")[-1].replace(".json", "")   # instances/C.json -> C
    return name, instance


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
    """Menu: run the GA once, run seeds 1-5, run the self-test, or quit."""
    while True:
        print()
        print("1. Run the GA once")
        print("2. Run 5 seeds (1-5)")
        print("3. Self-test")
        print("4. Quit")
        choice = input("Choose: ").strip()

        if choice == "1":
            name, instance = choose_instance()
            if instance is None:
                continue
            try:
                seed = int(input("Seed: "))
            except ValueError:
                print("The seed must be a whole number.")
                continue
            best_chromosome, best_makespan, best_history, average_history = run_ga(instance, seed)
            show_result(name, instance, best_chromosome, best_history, average_history,
                        "seed " + str(seed))

        elif choice == "2":
            name, instance = choose_instance()
            if instance is None:
                continue
            best = run_five_seeds(instance, [1, 2, 3, 4, 5])
            show_result(name, instance, best[0], best[2], best[3], "best of 5 seeds")

        elif choice == "3":
            self_test()

        elif choice == "4":
            break

        else:
            print("Please choose 1, 2, 3 or 4.")


main()