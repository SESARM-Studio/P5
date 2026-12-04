import numpy as np
import heapq
from query_functions import *
from prompt_functions import *
from scipy.stats import skewnorm
from scipy.stats import norm
import pyperclip


def bernoulli_trial(success_probability, confidence):
    min_sample_size = np.ceil(np.log(1-confidence) / np.log(1-success_probability))
    return min_sample_size

supabase = create_supabase_connection()

# Prompt user for input
experiment_choice = prompt_user(FIRST_EXPERIMENT_NO, THIRD_EXPERIMENT_NO)
accuracy_choice = prompt_choose_accuracy()

# Query the database to get a list of dictionaries with epochs number
result_epochs_no_query = query_distinct_training_epoch_no(supabase, experiment_choice)
list_epochs_no = [row["epoch_no"] for row in result_epochs_no_query if "epoch_no" in row]
last_epoch = max(list_epochs_no)

# Retrieve the data from a specific experiment using our query functions from query_functions.py
result_last_epoch_accuracies = query_training_epoch_accuracies_experiment(supabase, last_epoch, experiment_choice)
result_best_epoch_accuracies = query_training_best_accuracies_experiment(supabase, experiment_choice)


# Prompt user for the performance metric (e.g validation loss or test accuracy)
performance_metric_choice = prompt_user_performance_metric(experiment_choice)



# result_last_epoch_accuracies contains a list of each row as a dictionary, this makes it into a numpy array of just the accuracies.
if accuracy_choice == "last_epoch":
    list_accuracy_data = np.array([row[f"{performance_metric_choice}"] for row in result_last_epoch_accuracies if f"{performance_metric_choice}" in row])
elif accuracy_choice == "best_epoch":
    list_accuracy_data = np.array([row["max"] for row in result_best_epoch_accuracies.data if "max" in row])
if performance_metric_choice.endswith("accuracy"):
    list_accuracy_data *= 100 # Multiply decimal values to become percentage values, but only for accuracies, not loss

if experiment_choice == 6:
    rng = np.random.default_rng(1)
    for i in range(100):
        subset = rng.choice(list_accuracy_data, size=29, replace=False)
        print(str(max(subset)).replace(".", ","))

    exit(0)

# Calculate basic data analysis values
min_accuracy = min(list_accuracy_data)
max_accuracy = max(list_accuracy_data)
empirical_mean = np.mean(list_accuracy_data)
empirical_std = np.std(list_accuracy_data)
#empirical_skew = skew(list_accuracy_data)
pyperclip.copy(str(max_accuracy).replace(".", ","))

print(" --- Empirical based on results ---")
print(f"Minimum {performance_metric_choice}:", min_accuracy)
print(f"Maximum {performance_metric_choice}:", max_accuracy)
print("Empirical mean:", round(empirical_mean,2))
print("Empirical std:", round(empirical_std,2))
#print("Empirical skew:", round(empirical_skew,2))

print("\n ---Estimated based on normal PDF ---")

# Use scipy's skewnorm to calculate shape, loc and scale and calculate basic data analysis values
loc, scale = norm.fit(list_accuracy_data)
estimated_mean = norm.mean(loc, scale)                 # = loc
estimated_std = norm.std(loc, scale)                   # = scale

print("Estimated mean:", round(estimated_mean,2))
print("Estimated std:", round(estimated_std,2))
#print("Estimated skew:", round(estimated_skew,2))

print("\n --- Data analysis based on both empirical and estimated ---")
top_x_percent = float(input("What top x percent should the seeds lie in: "))
top_x_decimal = top_x_percent/100
complement_top_x_percent = 100-top_x_percent
complement_top_x_decimal = 1.0-top_x_decimal

# Calculate the value of the lower bound using 4 different methods.
numpy_empirical_lowbound = np.percentile(list_accuracy_data, complement_top_x_percent) # Takes into account the distribution of data.
interpolated_lowbound = (max_accuracy-min_accuracy) * (complement_top_x_decimal) + min_accuracy # Assumes the data is uniformly distributed.
# Estimates the lower bound using the Percent Point Function (ppf) which calculates the value of the percentile. It works left to right, that is why its the complement.
estimated_lowbound = norm.ppf(complement_top_x_decimal, loc, scale)

num_top_seeds = int(len(list_accuracy_data) * top_x_decimal)
top_seed_accuracies = heapq.nlargest(num_top_seeds, list_accuracy_data) # Make a list containing the accuracies of the top x seeds.
empirical_lowbound = sorted(top_seed_accuracies)[0] # Sort the list of accuracies in ascending order and take the lowest value.

print(f"Empirical lower bound of top {top_x_percent}% calculated on range from {min_accuracy} to {max_accuracy}: {round(interpolated_lowbound,2)} ")
print(f"Empirical lower bound of top {top_x_percent}% based on numpy's percentile function: {round(numpy_empirical_lowbound,2)}")
print(f"Empirical lower bound of top {top_x_percent}% by taking lowest value of top {num_top_seeds} results: {round(empirical_lowbound,2)}")
print(f"Estimated lower bound of top {top_x_percent}%: {round(estimated_lowbound,2)}")

confidence_level_percent = float(input("Calculating min sample size needed. What should the confidence level be as x%: "))
confidence_level_decimal = confidence_level_percent/100

min_sample_size = bernoulli_trial(top_x_decimal, confidence_level_decimal)

print(f"You need to do atleast {min_sample_size} trials to, with a {confidence_level_percent}% confidence, get a seed within the top {top_x_percent}% of seeds")
