import random

# STEP 1: DEFINE THE PROBLEM
# Objective: Minimize electricity cost and peak demand


# STEP 2: INITIALIZE PARAMETERS

POP_SIZE = 20
NUM_GENES = 4
MUTATION_RATE = 0.1
CROSSOVER_RATE = 0.8
MAX_GENERATIONS = 50

NUM_SLOTS = 24
PEAK_PENALTY = 2

random.seed(10)

# Appliance details: power (kW), duration (hours)
appliances = [
    {"name": "Washing Machine", "power": 1.0, "duration": 2},
    {"name": "Air Conditioner", "power": 1.5, "duration": 4},
    {"name": "Water Heater", "power": 2.0, "duration": 1},
    {"name": "Dishwasher", "power": 1.2, "duration": 2}
]

# Electricity tariff for each hour (Rs per kWh)
tariff = [
    4, 4, 4, 4, 4, 5,
    8, 8, 8, 6, 6, 6,
    6, 6, 6, 6, 8, 10,
    10, 10, 10, 8, 6, 4
]


# STEP 3: INITIALIZE POPULATION

def create_chromosome():
    chromosome = []

    for appliance in appliances:
        start = random.randint(
            0, NUM_SLOTS - appliance["duration"]
        )
        chromosome.append(start)

    return chromosome


population = [
    create_chromosome() for _ in range(POP_SIZE)
]


# STEP 4: GENE EXPRESSION
# Convert genetic sequence into appliance schedules

def gene_expression(chromosome):

    energy = [0.0] * NUM_SLOTS
    schedule = []

    for i in range(NUM_GENES):

        start = chromosome[i]
        power = appliances[i]["power"]
        duration = appliances[i]["duration"]

        schedule.append(start)

        for hour in range(start, start + duration):
            energy[hour] += power

    return energy, schedule


# FITNESS FUNCTION
# Minimize electricity cost and peak demand

def fitness(chromosome):

    energy, schedule = gene_expression(chromosome)

    # Calculate total electricity cost
    cost = sum(
        energy[t] * tariff[t]
        for t in range(NUM_SLOTS)
    )

    # Calculate maximum power demand
    peak = max(energy)

    # Total fitness
    total_fitness = cost + PEAK_PENALTY * peak

    return total_fitness


# STEP 5: SELECTION
# Tournament selection

def selection(population):

    candidates = random.sample(population, 3)

    winner = min(candidates, key=fitness)

    return winner.copy()


# STEP 6: CROSSOVER
# Single-point crossover

def crossover(parent1, parent2):

    if random.random() < CROSSOVER_RATE:

        point = random.randint(1, NUM_GENES - 1)

        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]

    else:
        child1 = parent1.copy()
        child2 = parent2.copy()

    return child1, child2


# STEP 7: MUTATION
# Change appliance starting time

def mutation(chromosome):

    for i in range(NUM_GENES):

        if random.random() < MUTATION_RATE:

            duration = appliances[i]["duration"]

            chromosome[i] = random.randint(
                0, NUM_SLOTS - duration
            )

    return chromosome


# STEP 8: GENE EXPRESSION AND FITNESS
# Decode offspring and evaluate their fitness

def evaluate_population(population):

    return [fitness(chromosome) for chromosome in population]


# STEP 9: ITERATE THROUGH GENERATIONS

best_solution = None
best_fitness = float("inf")

for generation in range(MAX_GENERATIONS):

    scores = evaluate_population(population)

    # Find best chromosome in current generation
    generation_best = min(
        range(POP_SIZE),
        key=lambda i: scores[i]
    )

    if scores[generation_best] < best_fitness:

        best_fitness = scores[generation_best]
        best_solution = population[generation_best].copy()

    # Elitism: Preserve best chromosome
    new_population = [best_solution.copy()]

    while len(new_population) < POP_SIZE:

        parent1 = selection(population)
        parent2 = selection(population)

        child1, child2 = crossover(parent1, parent2)

        child1 = mutation(child1)
        child2 = mutation(child2)

        new_population.append(child1)

        if len(new_population) < POP_SIZE:
            new_population.append(child2)

    population = new_population

   # print(
       # "Generation:", generation + 1,
       # "| Best Fitness:", round(best_fitness, 2)
   # )


# STEP 10: OUTPUT THE BEST SOLUTION

energy, schedule = gene_expression(best_solution)

print("\nOPTIMIZED ELECTRICITY SCHEDULE")

for i in range(NUM_GENES):

    start = schedule[i]
    end = start + appliances[i]["duration"]

    print(
        appliances[i]["name"],
        ":", start, ":00 to", end, ":00"
    )

# Calculate final electricity cost
total_cost = sum(
    energy[t] * tariff[t]
    for t in range(NUM_SLOTS)
)

peak_demand = max(energy)

print("\nTotal Electricity Cost: Rs.", round(total_cost, 2))
print("Peak Power Demand:", round(peak_demand, 2), "kW")
print("Minimum Fitness:", round(best_fitness, 2))
print("Total Generations:", MAX_GENERATIONS)
