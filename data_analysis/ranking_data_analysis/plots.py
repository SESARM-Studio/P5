from typing import Callable

import matplotlib.pyplot as plt

from data_analysis.ranking_data_analysis.kendalls_tau import *
from data_analysis.ranking_data_analysis.rbo import *
from data_analysis.ranking_data_analysis.choice_enum import Choice


EPOCHS_AMOUNT_STNDRD = 60
EPOCHS_AMOUNTS_EXPERIMENT_3 = 150
Y_AXIS_RANK_TICKS_INCREMENT = 5

def plot_seed_rank_positions_across_epochs(seed_rank_positions: List[List[dict]], data_flag: Choice, accuracy_metric_choice: str = None):
  """
  Returns a 2D array that contains the rank position of each seed for each epoch.\n
  """
  
  epochs_amount: int
  seeds_amount: int

  match data_flag:
    case Choice.EXPERIMENT_1:
      epochs_amount = EPOCHS_AMOUNT_STNDRD

    case Choice.EXPERIMENT_2_300_SEEDS:
      epochs_amount = EPOCHS_AMOUNT_STNDRD

    case Choice.EXPERIMENT_2_500_SEEDS:
      epochs_amount = EPOCHS_AMOUNT_STNDRD
    
    case Choice.EXPERIMENT_3:
      epochs_amount = EPOCHS_AMOUNTS_EXPERIMENT_3

  # Use ranking data for epoch 0 to define number of included seed (must be the same across all epochs)
  seeds_amount = len(seed_rank_positions[0]) 

  # Generate plots for each seed rank across epochs
  epoch_x_values = list(range(epochs_amount))
  for seed in range(seeds_amount):

    rank_y_values = []
    for epoch in range(epochs_amount):
      rank_y_values.append(int(seed_rank_positions[epoch][seed]['rank']))
    
    # Print average rank for this seed
    print(f"Avg. rank for seed {str(seed_rank_positions[epoch][seed]['seed'])}: " + str(sum(rank_y_values) / len(rank_y_values)))
    

    plt.plot(epoch_x_values, rank_y_values, linewidth=2, label="seed " + str(seed_rank_positions[epoch][seed]['seed'])) # Default point plot graph

  # Finding max. and min. rank of the provided data
  max_rankings = [] # Contain max rank of each epoch
  min_rankings = [] # Contain min rank of each epoch
  for epoch_ranking in seed_rank_positions:
    max_rankings.append(
      max(epoch_ranking, key=lambda seed: seed['rank'])['rank']
    )
    min_rankings.append(
      min(epoch_ranking, key=lambda seed: seed['rank'])['rank']
    )
  
  max_rank = max(max_rankings)
  min_rank = min(min_rankings)
  print("max: " +str(max_rank))
  print("min: " +str(min_rank))

  # Create y-axis label: Fx. validation_accuracy -> Validation accuracy
  y_axis_label = ""
  if (data_flag == Choice.EXPERIMENT_3):
    substrings = accuracy_metric_choice.split("_")
    y_axis_label = (substrings[0]+" "+substrings[1]).capitalize()

  plt.legend()
  plt.xlabel("Epoch")
  plt.ylabel(y_axis_label + "-based rank")
  plt.yticks(list(range(min_rank, max_rank, Y_AXIS_RANK_TICKS_INCREMENT))) # y-value increments listed on y-axis
  plt.grid()
  plt.show()


def plot_3d(rank_function: Callable, epochs: int, data_flag: Choice, persistance_parameter: float = 0.9, accuracy_metric_choice: str = None) -> None:
  fig = plt.figure()
  ax = fig.add_subplot(projection='3d')

  x, y, z = [], [], []
  for epoch_a in range(epochs):
    for epoch_b in range(epoch_a + 1, epochs):
      if rank_function == kendalls_tau_b_between_specific_epochs:
        ranking_value = rank_function(epoch_a, epoch_b, data_flag, accuracy_metric_choice)
      else:
        _, ranking_value = next(iter(rank_function(epoch_a, epoch_b, data_flag, persistance_parameter, accuracy_metric_choice)))

      # Avoid querying twice and instead mirror output
      x.extend([epoch_a, epoch_b])
      y.extend([epoch_b, epoch_a])
      z.extend([ranking_value, ranking_value])

  ax.scatter(x,y,z)

  # Set visual symmetry for x and y axis
  ax.set_xlim(0, epochs - 1)
  ax.set_ylim(epochs - 1, 0)

  ax.set_xlabel("Epoch list 1")
  ax.set_ylabel("Epoch list 2")
  if rank_function == kendalls_tau_b_between_specific_epochs:
    ax.set_zlabel("Kendalls tau-b")
  else:
    ax.set_zlabel("RBO")

  plt.show()



  