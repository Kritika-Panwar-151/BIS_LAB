import numpy as np

# ==============================================================================
# USER INPUT SECTION
# ==============================================================================
print("=== GREY WOLF PORTFOLIO OPTIMIZER ===")
budget = float(input("Enter your total investment budget (e.g., 100000): "))
num_stocks = int(input("Enter the number of stocks you want to invest in (e.g., 3): "))

stock_names = []
expected_returns = []
volatilities = []

for i in range(num_stocks):
    print(f"\n--- Details for Stock {i + 1} ---")
    name = input("Stock Name / Ticker (e.g., TCS, HDFCBANK, INFY): ")
    ret = float(input(f"Expected Annual Return (%) for {name} (e.g., 15): ")) / 100.0
    vol = float(input(f"Annual Risk / Volatility (%) for {name} (e.g., 20): ")) / 100.0
    
    stock_names.append(name)
    expected_returns.append(ret)
    volatilities.append(vol)

expected_returns = np.array(expected_returns)
volatilities = np.array(volatilities)

# Build covariance matrix assuming mild positive correlation (0.3) between stocks
corr_matrix = np.full((num_stocks, num_stocks), 0.3)
np.fill_diagonal(corr_matrix, 1.0)
cov_matrix = np.outer(volatilities, volatilities) * corr_matrix

N = int(input("\nEnter N (Number of wolves / test portfolios, e.g., 30): "))
Max_Iterations = int(input("Enter Max_Iterations (Rebalancing rounds, e.g., 100): "))


# Helper function to normalize weights to 100% and calculate Sharpe Ratio
def calculate_fitness(weights):
    weights = np.clip(weights, 0, 1)
    if np.sum(weights) == 0:
        weights = np.ones(num_stocks) / num_stocks
    else:
        weights = weights / np.sum(weights)
    
    expected_profit = np.sum(expected_returns * weights)
    portfolio_risk = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe_ratio = expected_profit / portfolio_risk
    return sharpe_ratio, weights


# ==============================================================================
# GREY WOLF OPTIMIZER (GWO) WITH 18-STEP COMMENTS
# ==============================================================================
def gwo_portfolio_optimizer(N, Max_Iterations):

    # 1. Create a pack of N wolves at random spots
    #    [N = Population Size (Number of Portfolios): Generate N random investment mixes (e.g., 20% Stock A, 50% Stock B, 30% Stock C) that add up to 100% of your budget]
    wolves = np.random.dirichlet(np.ones(num_stocks), size=N)

    # 2. Set up hunting controls: a, A, and C
    #    [a = Convergence Factor: Slowly shifts from testing wildly different stock mixes to fine-tuning the best percentages;
    #     A = Search Coefficient: Decides whether to explore a completely new stock mix or make small tweaks;
    #     C = Weight Coefficient: Adds random variations to stock weights so the algorithm doesn't get stuck on a mediocre portfolio]
    a = 2.0
    A = 0.0
    C = 0.0

    # 3. Check the fitness of every wolf
    #    [Fitness Value (Sharpe Ratio): Calculate expected return divided by risk for each portfolio to see which mix performs best]
    fitness_scores = np.zeros(N)
    for i in range(N):
        fitness_scores[i], wolves[i] = calculate_fitness(wolves[i])

    # 4. Pick the top 3 leaders:
    #    Alpha = 1st best wolf   [Alpha (α) = Global Best Portfolio: The stock allocation with the highest return-to-risk score so far]
    #    Beta  = 2nd best wolf   [Beta (β) = 2nd Best Portfolio: The second-best performing stock allocation]
    #    Delta = 3rd best wolf   [Delta (δ) = 3rd Best Portfolio: The third-best performing stock allocation]
    sorted_indices = np.argsort(fitness_scores)[::-1]  # Sort highest Sharpe Ratio first
    Alpha_pos, Alpha_score = wolves[sorted_indices[0]].copy(), fitness_scores[sorted_indices[0]]
    Beta_pos,  Beta_score  = wolves[sorted_indices[1]].copy(), fitness_scores[sorted_indices[1]]
    Delta_pos, Delta_score = wolves[sorted_indices[2]].copy(), fitness_scores[sorted_indices[2]]

    # 5. REPEAT for t = 1 up to Max_Iterations:
    #    [t = Iteration Counter (Rebalancing Round): Keep testing and adjusting the stock percentages round by round until the limit is reached]
    for t in range(1, Max_Iterations + 1):

        # 6. FOR every wolf in the pack:
        for i in range(N):
            X_new = np.zeros(num_stocks)

            for j in range(num_stocks):
                # 7. Generate random numbers r1 and r2
                #    [r1, r2 = Random Vectors: Roll the dice so each candidate portfolio explores slightly different stock weights]
                r1_alpha, r2_alpha = np.random.rand(), np.random.rand()
                r1_beta,  r2_beta  = np.random.rand(), np.random.rand()
                r1_delta, r2_delta = np.random.rand(), np.random.rand()

                # 8. Adjust A and C using the random numbers
                #    [A & C = Control Vectors: Decide how aggressively to increase or decrease each stock's percentage this round]
                A1, C1 = (2 * a * r1_alpha - a), (2 * r2_alpha)
                A2, C2 = (2 * a * r1_beta  - a), (2 * r2_beta)
                A3, C3 = (2 * a * r1_delta - a), (2 * r2_delta)

                # 9. Look at Alpha's position
                #    [D_alpha = Distance to Alpha: Measure the gap between this portfolio's weights and Alpha's weights, and draft a mix closer to Alpha]
                D_alpha = abs(C1 * Alpha_pos[j] - wolves[i][j])
                X1 = Alpha_pos[j] - A1 * D_alpha

                # 10. Look at Beta's position
                #     [D_beta = Distance to Beta: Measure the gap between this portfolio's weights and Beta's weights, and draft a mix closer to Beta]
                D_beta = abs(C2 * Beta_pos[j] - wolves[i][j])
                X2 = Beta_pos[j] - A2 * D_beta

                # 11. Look at Delta's position
                #     [D_delta = Distance to Delta: Measure the gap between this portfolio's weights and Delta's weights, and draft a mix closer to Delta]
                D_delta = abs(C3 * Delta_pos[j] - wolves[i][j])
                X3 = Delta_pos[j] - A3 * D_delta

                # 12. Move the wolf to its new spot
                #     [X_new = Updated Position (Rebalanced Portfolio): Average the 3 suggested mixes from Alpha, Beta, and Delta, and normalize the weights so they total 100%]
                X_new[j] = (X1 + X2 + X3) / 3.0

            _, wolves[i] = calculate_fitness(X_new)  # Normalize weights to 100%

        # 13. END FOR

        # 14. Lower the parameter 'a'
        #     [a = Convergence Factor: Linearly shrink 'a' so the allowed percentage changes tighten and the portfolio weights stabilize]
        a = 2.0 - t * (2.0 / Max_Iterations)

        # 15. Re-check the fitness of all wolves in their new spots
        #     [Fitness Evaluation: Calculate the new Sharpe Ratio (return-to-risk score) for every newly rebalanced portfolio]
        for i in range(N):
            fitness_scores[i], wolves[i] = calculate_fitness(wolves[i])

            # 16. Update Alpha, Beta, and Delta
            #     [Hierarchy Update: Promote any rebalanced portfolio that achieved a better return-to-risk score than the current top 3]
            if fitness_scores[i] > Alpha_score:
                Delta_score, Delta_pos = Beta_score, Beta_pos.copy()
                Beta_score, Beta_pos = Alpha_score, Alpha_pos.copy()
                Alpha_score, Alpha_pos = fitness_scores[i], wolves[i].copy()
            elif fitness_scores[i] > Beta_score:
                Delta_score, Delta_pos = Beta_score, Beta_pos.copy()
                Beta_score, Beta_pos = fitness_scores[i], wolves[i].copy()
            elif fitness_scores[i] > Delta_score:
                Delta_score, Delta_pos = fitness_scores[i], wolves[i].copy()

    # 17. END REPEAT

    # 18. RETURN Alpha
    #     [Global Best Solution (Optimal Asset Allocation): Output Alpha's final stock percentages (e.g., exact % to invest in each stock) for maximum return at the lowest risk]
    return Alpha_pos, Alpha_score


# ==============================================================================
# RUN OPTIMIZER & DISPLAY RESULTS
# ==============================================================================
Alpha, best_sharpe = gwo_portfolio_optimizer(N, Max_Iterations)

print("\n==============================================")
print("       OPTIMAL PORTFOLIO ALLOCATION")
print("==============================================")
for name, weight in zip(stock_names, Alpha):
    amount = budget * weight
    print(f"{name:<15} | {weight * 100:6.2f}% | ₹{amount:,.2f}")

total_return_pct = np.sum(expected_returns * Alpha) * 100
total_risk_pct = np.sqrt(np.dot(Alpha.T, np.dot(cov_matrix, Alpha))) * 100
expected_profit_amt = budget * (total_return_pct / 100)

print("----------------------------------------------")
print(f"Expected Annual Profit: {total_return_pct:.2f}% (₹{expected_profit_amt:,.2f})")
print(f"Expected Annual Risk:   {total_risk_pct:.2f}%")
print(f"Sharpe Ratio (Score):   {best_sharpe:.2f}")
