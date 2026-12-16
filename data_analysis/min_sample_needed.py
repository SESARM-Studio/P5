import numpy as np
import heapq
from query_functions import *
from prompt_functions import *
from scipy.stats import norm
from scipy.stats import skew
from typing import Callable

EXPERIMENT_3_MAX_COLUMN_PREFIX = "max_"

def bernoulli_trial(success_probability, target_probability):
    min_sample_size = np.ceil(np.log(1-target_probability) / np.log(1-success_probability))
    return min_sample_size

supabase = create_supabase_connection()

loss_flag: bool # True if loss is chosen af metric, False otherwise
desired_bound: str
desired_bound_range: str

# Prompt user for input
experiment_choice = prompt_user(ExperimentChoice.FIRST_EXPERIMENT_NO.value, ExperimentChoice.THIRD_EXPERIMENT_NO.value)

# number of seeds
seeds_amount: int
match experiment_choice:
    case ExperimentChoice.FIRST_EXPERIMENT_NO.value | ExperimentChoice.THIRD_EXPERIMENT_NO.value:
        seeds_amount = 200
    case ExperimentChoice.SECOND_EXPERIMENT_NO.value:
        seeds_amount = 300

# Prompt user for the performance metric (e.g validation loss or test accuracy)
performance_metric_choice = prompt_user_performance_metric(experiment_choice)

accuracy_choice = prompt_choose_accuracy()

# Query the database to get a list of dictionaries with epochs number
result_epochs_no_query = query_distinct_training_epoch_no(supabase, experiment_choice)
list_epochs_no = [row["epoch_no"] for row in result_epochs_no_query if "epoch_no" in row]
last_epoch = max(list_epochs_no)

# Retrieve the data from a specific experiment using our query functions from query_functions.py 
# where result_epoch_data contains a list of each row as a dictionary,
# this makes it into a numpy array of just the accuracies.
if accuracy_choice == "last_epoch":
    result_epoch_data = query_training_epoch_accuracies_experiment(supabase, last_epoch, experiment_choice)
    list_accuracy_data = np.array([row[f"{performance_metric_choice}"] for row in result_epoch_data if f"{performance_metric_choice}" in row])
elif accuracy_choice == "best_epoch":
    if experiment_choice == ExperimentChoice.THIRD_EXPERIMENT_NO.value:
        best_epoch_definition = prompt_define_best_epoch()

        if best_epoch_definition == "min loss epoch":
            result_epoch_data = query_training_min_loss_epoch_accurcies(supabase)
            list_accuracy_data = np.array([row[f"{performance_metric_choice}"] for row in result_epoch_data.data if f"{performance_metric_choice}" in row])
        elif best_epoch_definition == "convergence epoch":
            tolerance, passes = prompt_define_convergence()
            seed_converged_epochs = query_training_converged_epochs(supabase, tolerance, passes)

            # Contains a dictionary {seed: S, performance_metric_choice: X} for each seed that converged
            converged_seeds_data = [] 

            non_converged_seeds = [] # Contains the seeds that did not converge
            for seed in seed_converged_epochs:
                if (seed_converged_epochs[seed] == None):
                    non_converged_seeds.append(seed)

            # Retrieve data for epochs that converged and exclude the rest
            for seed_no in range(1, seeds_amount+1):
                if seed_no not in non_converged_seeds:
                    result_epoch_data = query_training_epoch_accuracies_experiment(
                        supabase=supabase,
                        epoch=seed_converged_epochs[seed_no], 
                        experiment_no=experiment_choice,
                        need_seed=True
                        )

                    # Get index of dictionary for current seed
                    seed_index = next((index for (index, row) in enumerate(result_epoch_data) if row['training_run']['seed'] == seed_no), None)
                    converged_seeds_data.append({'seed': seed_no, performance_metric_choice: result_epoch_data[seed_index][performance_metric_choice]})

            if (len(non_converged_seeds) > 0):
                print(f"{performance_metric_choice} for the followings seeds will not be included as they did not converge given the provided converge parameters")
                print(non_converged_seeds)

            list_accuracy_data = np.array([row[f"{performance_metric_choice}"] for row in result_epoch_data if f"{performance_metric_choice}" in row])
        
        elif (best_epoch_definition == "max accuracy epoch"):
            column_name = EXPERIMENT_3_MAX_COLUMN_PREFIX + performance_metric_choice
            result_epoch_data = query_experiment_3_max_accuracies(supabase, column_name)
            list_accuracy_data = np.array([row[column_name] for row in result_epoch_data.data if column_name in row])
    else:
        result_epoch_data = query_training_best_accuracies_experiment(supabase, experiment_choice)
        list_accuracy_data = np.array([row["max"] for row in result_epoch_data.data if "max" in row])


sorting_method: Callable

if performance_metric_choice.endswith("accuracy"):
    loss_flag = False
    desired_bound = "lower"
    desired_bound_range = "top"
    sorting_method = heapq.nlargest
    
    list_accuracy_data *= 100 # Multiply decimal values to become percentage values, but only for accuracies, not loss
else:
    loss_flag = True
    desired_bound = "upper"
    desired_bound_range = "bottom"
    sorting_method = heapq.nsmallest

# Calculate basic data analysis values
min_accuracy = min(list_accuracy_data)
max_accuracy = max(list_accuracy_data)
empirical_mean = np.mean(list_accuracy_data)
empirical_std = np.std(list_accuracy_data)
empirical_skew = skew(list_accuracy_data)

print(" --- Empirical based on results ---")
print(f"Minimum {performance_metric_choice}:", min_accuracy)
print(f"Maximum {performance_metric_choice}:", max_accuracy)
print("Empirical mean:", round(empirical_mean,2))
print("Empirical std:", round(empirical_std,2))
print("Empirical skew:", round(empirical_skew,2))

print("\n ---Estimated based on normal PDF ---")

# Use scipy's norm to calculate shape, loc and scale and calculate basic data analysis values
shape, loc = norm.fit(list_accuracy_data)
estimated_skew = norm.stats(shape, loc, moments='s')
estimated_mean = norm.mean(shape, loc)
estimated_std = norm.std(shape, loc)

print("Estimated mean:", round(estimated_mean,2))
print("Estimated std:", round(estimated_std,2))
print("Estimated skew:", round(estimated_skew,2))

print("\n --- Data analysis based on both empirical and estimated ---")
x_percent = float(input(f"What {desired_bound_range} x percent should the seeds lie in: "))
x_decimal = x_percent/100
complement_x_percent = 100-x_percent
complement_x_decimal = 1.0-x_decimal

utilised_percent: float
utilised_decimal: float
if (loss_flag == True):
    utilised_percent = x_percent
    utilised_decimal = x_decimal
elif (loss_flag == False):
    utilised_percent = complement_x_percent
    utilised_decimal = complement_x_decimal

# Calculate the value of the lower bound using 4 different methods.
numpy_empirical_bound = np.percentile(list_accuracy_data, utilised_percent) # Takes into account the distribution of data.
interpolated_bound = (max_accuracy-min_accuracy) * (utilised_decimal) + min_accuracy # Assumes the data is uniformly distributed.

# Estimates the lower bound using the Percent Point Function (ppf) which calculates the value of the percentile. It works left to right, that is why its the complement.
estimated_bound = norm.ppf(utilised_decimal, shape, loc) 

num_seeds = int(len(list_accuracy_data) * x_decimal)
top_seed_accuracies = sorting_method(num_seeds, list_accuracy_data) # Make a list containing the accuracies of the top x seeds.
empirical_bound = sorted(top_seed_accuracies)[-1] # Sort the list of accuracies in ascending order and take the highest value.

print(f"Empirical {desired_bound} bound of {desired_bound_range} {x_percent}% calculated on range from {min_accuracy} to {max_accuracy}: {round(interpolated_bound,2)} ")
print(f"Empirical {desired_bound} bound of {desired_bound_range} {x_percent}% based on numpy's percentile function: {round(numpy_empirical_bound,2)}")
print(f"Empirical {desired_bound} bound of {desired_bound_range} {x_percent}% by taking {'highest' if loss_flag==True else 'lowest'} value of {'bottom' if loss_flag==True else 'top'} {num_seeds} results: {round(empirical_bound,2)}")
print(f"Estimated {desired_bound} bound of {desired_bound_range} {x_percent}%: {round(estimated_bound,2)}")

target_probability_percent = float(input("Calculating min sample size needed. What should the target probability be as x%: "))
target_probability_decimal = target_probability_percent/100

min_sample_size = bernoulli_trial(x_decimal, target_probability_decimal)

print(f"You need to do atleast {min_sample_size} trials to, with a {target_probability_percent}% target probability, get a seed within the {desired_bound_range} {x_percent}% of seeds")
