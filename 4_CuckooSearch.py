import numpy as np


# 1) Define the objective function
def fitness(nest):

    temperature, lighting = nest

    # Electricity mapping: Calculate energy consumed by classroom lighting
    lighting_energy = lighting * 0.5

    # Electricity mapping: AC consumes more energy at lower temperature settings
    ac_energy = (30 - temperature) * 5

    # Comfort mapping: Penalize temperature outside the comfortable range (22-26°C)
    comfort_penalty = 0

    if temperature < 22:
        comfort_penalty += (22 - temperature) * 20

    elif temperature > 26:
        comfort_penalty += (temperature - 26) * 20

    # Comfort mapping: Penalize lighting intensity below 50%
    if lighting < 50:
        comfort_penalty += (50 - lighting) * 10

    # Fitness = Total energy consumption + comfort penalty
    return lighting_energy + ac_energy + comfort_penalty


# 2) Generate a new solution using Lévy flight
def levy_flight(nest):

    step = np.random.normal(0, 1, 2)

    # CS mapping: Explore new classroom configurations through random movement
    new_nest = nest + step * np.random.normal(0, 1) * 2

    # Electricity mapping: Restrict temperature and lighting to valid ranges
    new_nest[0] = np.clip(new_nest[0], 20, 28)
    new_nest[1] = np.clip(new_nest[1], 30, 100)

    return new_nest


# 3) Take input for algorithm parameters
N = int(input("Enter number of nests: "))
Pa = float(input("Enter discovery probability (Pa): "))
iterations = int(input("Enter maximum iterations: "))


# 4) Initialize nests randomly
# Each nest represents a classroom configuration (temperature, lighting)
nests = np.array([
    [np.random.uniform(20, 28), np.random.uniform(30, 100)]
    for _ in range(N)
])


# 5) Evaluate fitness of all nests
# Electricity mapping: Calculate energy consumption of each classroom configuration
fitness_values = np.array([fitness(nest) for nest in nests])


# 6) Find and preserve the best solution
best_index = np.argmin(fitness_values)

best_nest = nests[best_index].copy()
best_fitness = fitness_values[best_index]


# 7) Repeat until maximum iterations are reached
for iteration in range(iterations):

    # Generate new solutions using Lévy flight
    for i in range(N):

        new_nest = levy_flight(nests[i])

        # Electricity mapping: Evaluate energy consumption of new configuration
        new_fitness = fitness(new_nest)

        # Randomly select a host nest
        j = np.random.randint(N)

        # If new solution is better, replace the host nest
        if new_fitness < fitness_values[j]:

            nests[j] = new_nest
            fitness_values[j] = new_fitness


    # 8) Abandon a fraction of poor nests
    abandon_count = int(Pa * N)

    # Identify nests having the worst fitness values
    worst_indices = np.argsort(fitness_values)[-abandon_count:] if abandon_count > 0 else []


    # 9) Generate new nests to replace abandoned solutions
    for index in worst_indices:

        # CS mapping: Generate new classroom configurations randomly
        nests[index] = [
            np.random.uniform(20, 28),
            np.random.uniform(30, 100)
        ]

        # Electricity mapping: Evaluate energy consumption of the new configuration
        fitness_values[index] = fitness(nests[index])


    # 10) Preserve the best solution found so far
    current_best_index = np.argmin(fitness_values)

    if fitness_values[current_best_index] < best_fitness:

        best_nest = nests[current_best_index].copy()
        best_fitness = fitness_values[current_best_index]


# 11) Display the best solution
print("\nOptimal Classroom Configuration")

# Application mapping: Display optimal classroom temperature
print("Temperature:", round(best_nest[0], 2), "°C")

# Application mapping: Display optimal lighting intensity
print("Lighting Intensity:", round(best_nest[1], 2), "%")

# Display the minimum fitness value
print("Minimum Fitness:", round(best_fitness, 2))
