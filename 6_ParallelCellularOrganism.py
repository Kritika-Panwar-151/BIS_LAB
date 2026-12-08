import random
from concurrent.futures import ThreadPoolExecutor

# STEP 1: Define the problem
# Objective: Minimize total traffic waiting time

# STEP 2: Initialize parameters

N = 4
MAX_ITER = 50
CYCLE_TIME = 120
G_MIN = 10
G_MAX = 60
ALPHA = 0.35
TOLERANCE = 0.05

junctions = ["Junction 1", "Junction 2",
             "Junction 3", "Junction 4"]

# Number of vehicles waiting at each approach
density = [40, 20, 10, 30]

# Neighborhood structure
neighbors = {
    0: [1, 3],
    1: [0, 2],
    2: [1, 3],
    3: [0, 2]
}


# STEP 3: Initialize population

def allocate_green(priority):

    green = [G_MIN] * N
    remaining = CYCLE_TIME - N * G_MIN
    active = list(range(N))

    while remaining > 1e-9 and active:

        round_remaining = remaining
        total = sum(priority[i] for i in active)

        allocated = 0
        next_active = []

        for i in active:

            share = round_remaining * priority[i] / total
            addition = min(share, G_MAX - green[i])

            green[i] += addition
            allocated += addition

            if green[i] < G_MAX - 1e-9:
                next_active.append(i)

        remaining -= allocated
        active = next_active

        if allocated < 1e-9:
            break

    return green


# Random initial population
random.seed(10)

random_priority = [random.uniform(10, 50) for i in range(N)]

green = allocate_green(random_priority)


# STEP 4: Evaluate fitness

def fitness(green):

    total_waiting = 0

    for i in range(N):

        red_time = CYCLE_TIME - green[i]

        waiting_time = (red_time ** 2) / (2 * CYCLE_TIME)

        total_waiting += density[i] * waiting_time

    return total_waiting


best_green = green.copy()
best_fitness = fitness(green)

print("Initial Green Timings:", [round(x, 2) for x in green])
print("Initial Fitness:", round(best_fitness, 2))


# STEP 5: Update cell states in parallel

def update_cell(i):

    # Get neighboring cell information
    neighbor_avg = sum(density[j] for j in neighbors[i]) / len(neighbors[i])

    # Calculate traffic priority
    priority = 0.7 * density[i] + 0.3 * neighbor_avg

    return i, priority


# STEP 6: Iterate

stable_count = 0

for iteration in range(MAX_ITER):

    old_green = green.copy()

    # Parallel execution of all cells
    with ThreadPoolExecutor(max_workers=N) as executor:

        results = list(executor.map(update_cell, range(N)))

    priority = [0] * N

    for i, value in results:
        priority[i] = value

    # Generate new signal timings
    target_green = allocate_green(priority)

    # Update cell states using previous and new states
    for i in range(N):

        green[i] = (
            (1 - ALPHA) * old_green[i]
            + ALPHA * target_green[i]
        )

    # STEP 7: Evaluate and store best solution

    current_fitness = fitness(green)

    if current_fitness < best_fitness:
        best_fitness = current_fitness
        best_green = green.copy()

    # Check convergence
    change = max(
        abs(green[i] - old_green[i]) for i in range(N)
    )

    if change < TOLERANCE:
        stable_count += 1
    else:
        stable_count = 0

    

    if stable_count >= 3:
        break


# OUTPUT THE BEST SOLUTION

print("\nOPTIMIZED TRAFFIC SIGNAL TIMINGS")

for i in range(N):
    print(junctions[i], ":", round(best_green[i], 2),
          "seconds")

print("\nMinimum Waiting Time Fitness:",
      round(best_fitness, 2))

print("Total Green Time:",
      round(sum(best_green), 2), "seconds")

print("Total Iterations:", iteration + 1)
