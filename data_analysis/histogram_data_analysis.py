import matplotlib.pyplot as plt
import numpy as np
from query_functions import *
from scipy.stats import skewnorm
from prompt_functions import *

HISTOGRAM_BINS = 20
EXPERIMENT_3_MAX_COLUMN_PREFIX = "max_"

supabase = create_supabase_connection()

# Prompt user for input
experiment_choice = prompt_user(ExperimentChoice.FIRST_EXPERIMENT_NO.value, ExperimentChoice.THIRD_EXPERIMENT_NO.value)

# number of seeds
seeds_amount: int
match experiment_choice:
    case ExperimentChoice.FIRST_EXPERIMENT_NO.value | ExperimentChoice.THIRD_EXPERIMENT_NO.value:
        seeds_amount = 200
    case ExperimentChoice.SECOND_EXPERIMENT_NO.value:
        seeds_amount = 300

accuracy_choice = prompt_choose_accuracy()

performance_metric_choice: str
# Prompt user for the performance metric (e.g validation loss or test accuracy)
if ((experiment_choice == ExperimentChoice.THIRD_EXPERIMENT_NO.value) and (accuracy_choice == "best_epoch")):
    performance_metric_choice = prompt_user_accuracy_metric()
else:
    performance_metric_choice = prompt_user_performance_metric(experiment_choice)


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
                print(f"{performance_metric_choice} for the followings {len(non_converged_seeds)} seeds will not be included as they did not converge given the provided converge parameters")
                print(non_converged_seeds)
                print(f"Number of included seeds: {len(converged_seeds_data)}")

            list_accuracy_data = np.array([row[f"{performance_metric_choice}"] for row in converged_seeds_data if f"{performance_metric_choice}" in row])

        elif (best_epoch_definition == "max accuracy epoch"):
            column_name = EXPERIMENT_3_MAX_COLUMN_PREFIX + performance_metric_choice
            result_epoch_data = query_experiment_3_max_accuracies(supabase, column_name)
            list_accuracy_data = np.array([row[column_name] for row in result_epoch_data.data if column_name in row])
        
    else:
        result_epoch_data = query_training_best_accuracies_experiment(supabase, experiment_choice)
        list_accuracy_data = np.array([row["max"] for row in result_epoch_data.data if "max" in row])
if performance_metric_choice.endswith("accuracy"):
    list_accuracy_data *= 100 # Multiply decimal values to become percentage values, but only for accuracies, not loss

print(list_accuracy_data)
print(f"Number of seeds in the analysis: {len(list_accuracy_data)}")

min_accuracy = min(list_accuracy_data)
max_accuracy = max(list_accuracy_data)
mean = np.mean(list_accuracy_data)
std = np.std(list_accuracy_data)

# performance_metric_choice is based on the column name in Supabase to get the values of the column, 
# and as the name isn't "correct", it is changed here for plotting
if performance_metric_choice == "accuracy":
    performance_metric_choice = "test_accuracy"

print(f"Minimum {performance_metric_choice}:", min_accuracy)
print(f"Maximum {performance_metric_choice}:", max_accuracy)
print("Mean:", round(mean,2))
print("std:", round(std,2))

# Create points from min to max with stepsize and calculate the y-values according to Skew-Normal Distribution
plotting_stepsize = (max_accuracy - min_accuracy) / 100 # The stepsize for the np.arange x-values for the pdf
plotting_sidestep = (max_accuracy - min_accuracy) / 10  # The size of the sidestep for the purpose of making a clean plot 
graph_xpdf = np.arange(min_accuracy-plotting_sidestep, max_accuracy+plotting_sidestep, plotting_stepsize)
shape, loc, scale = skewnorm.fit(list_accuracy_data)
graph_ypdf = skewnorm.pdf(graph_xpdf, shape, loc, scale)
fig, ax = plt.subplots()

# Plot the histogram
histogram_style = {"facecolor": "lightblue", "edgecolor": "white", "linewidth": 1 }
ax.hist(list_accuracy_data, bins=HISTOGRAM_BINS, density=True, **histogram_style)

# Plot the probability distribution function
ax.plot(graph_xpdf, graph_ypdf)

# Plot every data accuracy at the bottom of the graph as vertical lines
plot_style = {"color": "darkblue", "marker": "|", "markersize": 20}
y_zeroes = 0*list_accuracy_data
ax.plot(list_accuracy_data, y_zeroes, **plot_style)

ax.set_xlabel(f"{performance_metric_choice}")
ax.set_ylabel("Density")

plt.title(f"Experiment {experiment_choice} - Histogram")

plt.show()