import matplotlib.pyplot as plt
import numpy as np
from query_functions import *
from prompt_functions import *



def sort_dict_by_epoch_no(arg):
    return arg['epoch_no']

# Establish supabase connection using our connection function from query_functions.py
supabase = create_supabase_connection()

# Prompt user for input
experiment_choice = prompt_user(ExperimentChoice.FIRST_EXPERIMENT_NO.value, ExperimentChoice.THIRD_EXPERIMENT_NO.value)

# Retrieve the data from a specific experiment using our query functions from query_functions.py
data_training_result = query_training_result_experiment(supabase, experiment_choice)

# Sort the data from the query, so that all accuracies from epoch '1' is first and then '2' and so on
data_training_result.sort(key=sort_dict_by_epoch_no)
data_distinct_training_epoch_no = query_distinct_training_epoch_no(supabase, experiment_choice)

# Create a list of all columns (keys), so one can access the values of the dictionaries
column_list = []
for column_name in data_training_result[FIRST_ROW]:
    column_list.append(column_name)

# Setup epoch datapoints for plotting:
# We append each number from the query of distinct epoch numbers (DB-column: epoch_no)
# We sort them and use min/max for epoch start and end
epochs = []
for row in data_distinct_training_epoch_no:
    epoch = row.get(column_list[1])
    epochs.append(epoch)
epochs.sort()
epochs = np.array(epochs)
epoch_start = min(epochs)
epoch_end = max(epochs)

# We take all the accuracies from the query, and store them in a numpy list
# This enables the np.split function that takes arg1: a list and arg2: a number, and splits the list into a number of parts based on the number given 
all_accuracies = []
performance_metric_choice = prompt_user_performance_metric(experiment_choice)
for dictionary in data_training_result:
    all_accuracies.append(dictionary.get(f"{performance_metric_choice}"))
all_accuracies = np.array(all_accuracies)
if performance_metric_choice.endswith("accuracy"): 
    all_accuracies *= 100 # Multiply decimal values to become percentage values, but only for accuracies, not loss
performance_metrics = np.split(all_accuracies, len(epochs))

# From the rows in testing_accuracies, we can calculate:
# Confidence intervals (lists of lower and upper bounds, standard deviation (lower and upper) and mean of testing accuracy at each epoch)
lower_bound = []
upper_bound = []
mean = []
standard_deviation = []
lower_standard_deviation = []
upper_standard_deviation = []
for index in range(0,len(epochs)):
    lower_bound.append(min(performance_metrics[index]))
    upper_bound.append(max(performance_metrics[index]))
    
    mean.append(np.mean(performance_metrics[index]))
    
    standard_deviation.append(np.std(performance_metrics[index]))
    lower_standard_deviation.append(mean[index]-standard_deviation[index])
    upper_standard_deviation.append(mean[index]+standard_deviation[index])
    
# Setup the epochs that will be on the x-axis of the image for better visualisation (in this case epoch 1, 10, 20, ... , last epoch that mod 10 = 0)
filter_array = []
for epoch_no in epochs:
    if epoch_no % 10 == 0:
        filter_array.append(True)
    else:
        filter_array.append(False)
plot_epochs = epochs[filter_array]

# performance_metric_choice is based on the column name in Supabase to get the values of the column, 
# and as the name isn't "correct", it is changed here for plotting
if performance_metric_choice == "accuracy":
    performance_metric_choice = "test_accuracy"

# Plot the figure
plt.figure(figsize=(10, 6)) #Size of figure
plt.plot(epochs, mean, label='Mean', color='black') # Plotting mean of testing accuracy
plt.fill_between(epochs, lower_bound, upper_bound, color='xkcd:light red', alpha=0.2, label='Min-Max Variation') # Plotting lower and upper bound of testing accuracy
plt.fill_between(epochs, lower_standard_deviation, upper_standard_deviation, color='xkcd:vermillion', alpha=0.2, label='Standard Deviation')

plt.title(f"Experiment {experiment_choice} - {performance_metric_choice} at each epoch")
plt.xlabel('Epoch')
plt.ylabel(f'{performance_metric_choice}')
plt.xticks(plot_epochs)
plt.legend()
plt.grid(True)
plt.show()


