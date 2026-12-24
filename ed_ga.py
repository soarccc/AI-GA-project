"""
ENCS3340 Project 1 - Emergency Department scheduling with a genetic algorithm

Each partner only edits the functions in their own sections.

    SECTION 0  shared   : the three test instances + GA parameters
    SECTION 1  PARTNER A: lower bound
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
"""
import random

import matplotlib.pyplot as plt

# =============================================================================
# SECTION 0 - SHARED
# =============================================================================
INSTANCE_A = {
    "P1": [("Triage", 5), ("Lab", 12), ("Physician", 15), ("Discharge", 5)],
    "P2": [("Registration", 4), ("Xray", 10), ("Physician", 20), ("Observation", 30)],
    "P3": [("Triage", 6), ("Physician", 18), ("Lab", 8), ("Discharge", 4)],
}

INSTANCE_B = {
    "P1": [("Triage", 5), ("Registration", 4), ("Physician", 15), ("Discharge", 5)],
    "P2": [("Triage", 6), ("Lab", 10), ("Physician", 12), ("Discharge", 4)],
    "P3": [("Registration", 3), ("Xray", 15), ("Physician", 20), ("Observation", 30)],
    "P4": [("Triage", 4), ("Physician", 10), ("Lab", 8), ("Physician", 6), ("Discharge", 3)],
    "P5": [("Triage", 7), ("Registration", 5), ("Xray", 12), ("Observation", 20)],
    "P6": [("Registration", 4), ("Triage", 5), ("Lab", 15), ("Physician", 18), ("Observation", 25)],
    "P7": [("Triage", 3), ("Physician", 8), ("Discharge", 4)],
    "P8": [("Triage", 5), ("Xray", 10), ("Lab", 9), ("Physician", 14), ("Discharge", 6)],
}

INSTANCE_C = {
    "P1": [("Triage", 5), ("Registration", 4), ("Lab", 16), ("Physician", 20), ("Discharge", 5)],
    "P2": [("Triage", 5), ("Registration", 5), ("Physician", 13), ("Discharge", 3)],
    "P3": [("Triage", 5), ("Registration", 5), ("Physician", 11), ("Lab", 8), ("Physician", 5), ("Observation", 26)],
    "P4": [("Triage", 6), ("Registration", 4), ("Physician", 14), ("Xray", 13), ("Lab", 10), ("Physician", 8), ("Discharge", 3)],
    "P5": [("Triage", 7), ("Registration", 5), ("Physician", 20), ("Xray", 14), ("Lab", 11), ("Physician", 7), ("Observation", 27)],
    "P6": [("Registration", 3), ("Triage", 3), ("Xray", 15), ("Lab", 11), ("Physician", 18), ("Discharge", 3)],
    "P7": [("Triage", 6), ("Physician", 11), ("Lab", 10), ("Xray", 13), ("Physician", 7), ("Discharge", 6)],
    "P8": [("Registration", 5), ("Lab", 8), ("Physician", 13), ("Discharge", 4)],
    "P9": [("Registration", 7), ("Xray", 10), ("Physician", 13), ("Discharge", 4)],
    "P10": [("Registration", 7), ("Triage", 4), ("Xray", 11), ("Physician", 20), ("Discharge", 3)],
    "P11": [("Registration", 3), ("Triage", 5), ("Xray", 15), ("Lab", 8), ("Physician", 9), ("Observation", 30)],
    "P12": [("Triage", 6), ("Physician", 18), ("Lab", 14), ("Physician", 8), ("Discharge", 3)],
    "P13": [("Registration", 3), ("Triage", 6), ("Lab", 8), ("Xray", 12), ("Physician", 20), ("Discharge", 6)],
    "P14": [("Triage", 6), ("Registration", 5), ("Xray", 13), ("Lab", 8), ("Physician", 19), ("Discharge", 5)],
    "P15": [("Registration", 5), ("Triage", 3), ("Physician", 13), ("Xray", 14), ("Lab", 8), ("Physician", 5), ("Discharge", 6)],
}

INSTANCES = {"A": INSTANCE_A, "B": INSTANCE_B, "C": INSTANCE_C}

# GA parameters (change these to compare settings)
POP_SIZE = 50
GENERATIONS = 300
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.2
TOURNAMENT_K = 3
ELITE = 2
MUTATION_TYPE = "swap"      # "swap" or "insert"


# =============================================================================
# SECTION 1 - PARTNER A: lower bound
# =============================================================================
def lower_bound(instance):
    """
    LB = max(longest patient total time, busiest station total time).
    Count every visit (a second Physician visit adds to the Physician's total).
    Expected: A = 64, B = 103, C = 272.
    """
    pass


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
    pass


def makespan(schedule):
    """The largest end time in the schedule."""
    pass


def check_valid(schedule, instance):
    """
    Check the final schedule. Return a list of problems (strings); empty list = valid.
      1. every operation of every patient appears exactly once
      2. end - start equals the service time (no interruption)
      3. each patient's operation k starts at or after operation k-1 ends
      4. no two operations on the same station overlap
    """
    pass


# =============================================================================
# SECTION 3 - PARTNER A: output
# =============================================================================
def print_schedule(schedule):
    """For each station: its operations sorted by start time (patient, start, end). Then the makespan."""
    pass


def plot_gantt(schedule, title, filename):
    """One row per station, one colour per patient, label on each bar (plt.barh). Save to filename."""
    pass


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
        return parent1, parent2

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
            fillers.append(S)
    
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
        makespan.append(result[1])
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
    """Expected values from the draw.io examples."""
    A = INSTANCE_A
    page1 = ["P2", "P1", "P3"] * 4

    assert lower_bound(INSTANCE_A) == 64
    assert lower_bound(INSTANCE_B) == 103
    assert lower_bound(INSTANCE_C) == 272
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

    for instance in [INSTANCE_A, INSTANCE_B, INSTANCE_C]:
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


def main():
    """
    Menu with input():
        1. run the GA once   -> ask instance (A/B/C) and seed
                                run_ga, decode the best, print_schedule, makespan, LB, gap
                                check_valid -> print "VALID" or each problem
                                plot_gantt + plot_convergence
        2. run 5 seeds       -> ask instance, run_five_seeds([1, 2, 3, 4, 5])
        3. self-test         -> self_test()
    """
    
main()
