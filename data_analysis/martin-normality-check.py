import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from query_functions import create_supabase_connection, query_training_epoch_accuracies_experiment, query_training_best_accuracies_experiment

#np.random.seed(42)

n = 1000

supabase = create_supabase_connection()
experiment_choice = 2
data = query_training_epoch_accuracies_experiment(supabase, 59, 1)
result_best_epoch_accuracies = query_training_best_accuracies_experiment(supabase, experiment_choice)

#list_accuracy_data = np.array([row["accuracy"] for row in data if "accuracy" in row])
list_accuracy_data = np.array([row["max"] for row in result_best_epoch_accuracies.data if "max" in row])
list_accuracy_data *= 100 # Multiply decimal values to become percentage values



# Generate data
normal_data = np.random.normal(loc=0, scale=1, size=n)

right_skewed_data = stats.skewnorm.rvs(
    a=10, size=n, random_state=42
)

left_skewed_data = stats.skewnorm.rvs(
    a=-10, size=n, random_state=42
)

datasets = [
    ("Normal distribution", normal_data),
    ("Right-skewed distribution", right_skewed_data),
    ("Left-skewed distribution", left_skewed_data)
]

data_bla = np.random.uniform(low=-4, high=4, size=1000)

mean = np.mean(list_accuracy_data)
std = np.std(list_accuracy_data)

asdaf = mean - 3*std

print(len(list_accuracy_data))
print(asdaf)

blasd = np.array([x for x in list_accuracy_data if x > asdaf])
print(len(blasd))



histogram_style = {"facecolor": "lightblue", "edgecolor": "white", "linewidth": 1 }
# Plot histograms and Q-Q plots
fig, ax = plt.subplots()

#name = "Experiment 1 (Removed 5 outliers)"
name = "Experiment 2 (best epoch accuracy)"
#ax.hist(blasd, bins=25, density=True, **histogram_style)
#ax.set_title(f"Histogram: {name}")
#ax.set_xlabel("Accuracy")
#ax.set_ylabel("Density")

ax.boxplot(list_accuracy_data, orientation="horizontal", showmeans=True)
ax.set_title(f"Box plot: {name}")
plt.xlabel("Accuracy")
plt.grid(axis="y", alpha=0.3)
plt.show()

# stats.probplot(list_accuracy_data, dist="norm", plot=ax)
# ax.set_title(f"Q-Q Plot: {name}")
# plt.show()



shapiro_wilk_test = stats.shapiro(list_accuracy_data)
print("Shapiro-Wilk test", shapiro_wilk_test.pvalue)


