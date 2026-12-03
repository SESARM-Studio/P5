from data_analysis.ranking_data_analysis.rbo import *
from data_analysis.ranking_data_analysis.kendalls_tau import *
from data_analysis.ranking_data_analysis.plots import *
from data_analysis.ranking_data_analysis.choice_enum import Choice


def choose_analysis():
  while(True):
    print("Choose an analysis")
    print(f"""
        {Choice.METHOD_2D.value}. Rank seeds over epochs (2D step-ladder graph)\n
        {Choice.COMPARE_EPOCHS.value}. Compare epochs on seed rankings (3D graph or specific epoch rank comparison)\n
      """)
    analysis_choice = Choice(int(input()))
    if analysis_choice not in [Choice.METHOD_2D, Choice.COMPARE_EPOCHS]:
      continue
    else:
      break
  return analysis_choice

def choose_dataset():
  while(True):
    print("Choose dataset")
    print(f"""
        {Choice.EXPERIMENT_1.value}. Experiment 1\n
        {Choice.EXPERIMENT_2_300_SEEDS.value}. Experiment 2 (300 new seeds)\n
        {Choice.EXPERIMENT_2_500_SEEDS.value}. Experiment 2 (all 500 seeds)\n
        {Choice.EXPERIMENT_3.value}. Experiment 3
      """)
    dataset_choice = Choice(int(input()))
    if dataset_choice not in [Choice.EXPERIMENT_1, Choice.EXPERIMENT_2_300_SEEDS, Choice.EXPERIMENT_2_500_SEEDS, Choice.EXPERIMENT_3]:
      continue
    else:
      break
  return dataset_choice

def choose_accuracy_metric() -> str:
  while(True):
    print("Choose from which accuracy metric is utilised")
    print(f"""
        {Choice.TEST_ACCURACY.value}. Test accuracy\n
        {Choice.VALIDATION_ACCURACY.value}. Validation accuracy\n
        {Choice.TRAINING_ACCURACY.value}. Training accuracy\n 
      """)
    accuracy_metric_choice = Choice(int(input()))
    if accuracy_metric_choice not in [Choice.TEST_ACCURACY, Choice.VALIDATION_ACCURACY, Choice.TRAINING_ACCURACY]:
      continue
    else:
      break

  accuracy_metric_choice_str: str
  match accuracy_metric_choice:
    case Choice.TEST_ACCURACY:
      accuracy_metric_choice_str = "test_accuracy"
    case Choice.VALIDATION_ACCURACY:
      accuracy_metric_choice_str = "validation_accuracy"
    case Choice.TRAINING_ACCURACY:
      accuracy_metric_choice_str = "training_accuracy"
  
  return accuracy_metric_choice_str

def choose_seed_range():
  while(True):
    print("Choose seed range")
    print(f"""
        {Choice.ALL_SEEDS.value}. All in dataset\n
        {Choice.SPECIFY_SEEDS.value}. Specify specific seeds\n
      """)
    seed_range_choice = Choice(int(input()))
    if seed_range_choice not in [Choice.ALL_SEEDS, Choice.SPECIFY_SEEDS]:
      continue
    else:
      break
  return seed_range_choice

def choose_rank_approach():
  while(True):
    print("Choose an approach")
    print(f"""
        {Choice.RANKED_COMPARED_ALL_SEEDS.value}. Rank compared to all seeds in dataset\n
        {Choice.RELATIVE_RANKING.value}. Rank relative to selected seeds\n
      """)
    ranking_approach_choice = Choice(int(input()))
    if ranking_approach_choice not in [Choice.RANKED_COMPARED_ALL_SEEDS, Choice.RELATIVE_RANKING]:
      continue
    else:
      break
  return ranking_approach_choice

def specify_accuracy_tolerance():
  while(True):
    print("Choose an accuracy tolerance [0,1]\n")
    accuracy_tolerance = float(input())
    if not (accuracy_tolerance <= 1 and accuracy_tolerance >= 0):
      continue
    else:
      break
  return accuracy_tolerance

def choose_epoch_comparison_approach():
  while(True):
    print("Choose an approach")
    print(f"""
        {Choice.COMPARE_TWO_EPOCHS.value}. Choose two specific epochs to compare on seed rankings\n
        {Choice.METHOD_3D.value}. Visualise all epoch-to-epoch rank comparisons in 3D\n
      """)
    epoch_comparison_approach = Choice(int(input()))
    if epoch_comparison_approach not in [Choice.COMPARE_TWO_EPOCHS, Choice.METHOD_3D]:
      continue
    else:
      break
  return epoch_comparison_approach

def specify_epochs(dataset_choice):
  epochs_amount: int

  match dataset_choice:
    case Choice.EXPERIMENT_1 | Choice.EXPERIMENT_2_300_SEEDS | Choice.EXPERIMENT_2_500_SEEDS:
      epochs_amount = 60
    case Choice.EXPERIMENT_3:
      epochs_amount = 150

  acceptable_epochs = list(range(epochs_amount))

  while (True):
    print("Specify two epochs in this format: 42,58")
    epoch_selection_input = str(input())
    epoch_selection = [int(epoch) for epoch in epoch_selection_input.split(',')]

    if (len(epoch_selection) != 2 or epoch_selection[0] not in acceptable_epochs or epoch_selection[1] not in acceptable_epochs):
      continue
    else:
      break
  return epoch_selection

def choose_comparison_method():
  while (True):
    print("Choose a ranked list comparison method")
    print(f"""
        {Choice.RBO.value}. Rank-Biased Overlap\n
        {Choice.KENDALL_TAU.value}. Kendall-Tau\n
      """)
    comparison_method_choice = Choice(int(input()))
    if comparison_method_choice not in [Choice.RBO, Choice.KENDALL_TAU]:
      continue
    else:
      break
  return comparison_method_choice

def choose_persistance_parameter():
  while (True):
    print("Choose a persistance parameter [0,1]:\n")
    persistance_parameter = float(input())

    if not (persistance_parameter >= 0 and persistance_parameter <=1):
      continue
    else:
      break
  return persistance_parameter


def main():

  analysis_choice: int
  dataset_choice: int
  seed_range_choice: int
  seed_selection = List[int]
  ranking_approach_choice: bool

  # Choose analysis
  analysis_choice = choose_analysis()

  # Choose dataset
  dataset_choice = choose_dataset()

  # If experiment 3 is chosen, choose which epoch data is retrieved from
  accuracy_metric_choice: Choice
  if (dataset_choice == Choice.EXPERIMENT_3):
    accuracy_metric_choice = choose_accuracy_metric()

  if (analysis_choice == Choice.METHOD_2D): # Rank seeds through all epochs (2D step-ladder graph)
    seed_range_choice = choose_seed_range()

    if (seed_range_choice == Choice.SPECIFY_SEEDS):
      print("Specify seeds in this format: 1,7,9,13,...")
      seed_selection_input = str(input())
      seed_selection = [int(seed) for seed in seed_selection_input.split(',')]
    elif (seed_range_choice == Choice.ALL_SEEDS):
      seed_selection = []

    ranking_approach_choice = choose_rank_approach()

    accuracy_tolerance = specify_accuracy_tolerance()

    seed_rank_positions = seed_rank_positions_across_epochs(dataset_choice, ranking_approach_choice, seed_selection, accuracy_tolerance, accuracy_metric_choice)
    plot_seed_rank_positions_across_epochs(seed_rank_positions, dataset_choice, accuracy_metric_choice)

  elif (analysis_choice == Choice.COMPARE_EPOCHS): # Compare epochs rankings (3D graph or epoch specific rank comparison)
    epoch_comparison_approach = choose_epoch_comparison_approach()

    if (epoch_comparison_approach == Choice.COMPARE_TWO_EPOCHS):
      epoch_selection = specify_epochs(dataset_choice)

      comparison_method_choice = choose_comparison_method()

      if (comparison_method_choice == Choice.RBO):
        persistance_parameter = choose_persistance_parameter()

        _, rbo_score = next(iter(rbo_between_specific_epochs(epoch_selection[0], epoch_selection[1], dataset_choice, persistance_parameter, accuracy_metric_choice)))
        print(f"Rank-Biased Overlap score: {rbo_score}")
      
      elif (comparison_method_choice == Choice.KENDALL_TAU):
        print(kendalls_tau_b_between_specific_epochs(epoch_selection[0], epoch_selection[1], dataset_choice, accuracy_metric_choice))

    elif epoch_comparison_approach == Choice.METHOD_3D:
      comparison_method_choice = choose_comparison_method()

      epochs_amount: int

      match dataset_choice:
        case Choice.EXPERIMENT_1 | Choice.EXPERIMENT_2_300_SEEDS | Choice.EXPERIMENT_2_500_SEEDS:
          epochs_amount = 60
        case Choice.EXPERIMENT_3:
          epochs_amount = 150

      if (comparison_method_choice == Choice.RBO): # 3D plot using RBO
        persistance_parameter = choose_persistance_parameter()

        print("Making 3D plot...")
        plot_3d(
          rbo_between_specific_epochs,
          epochs=epochs_amount,
          data_flag=dataset_choice,
          persistance_parameter=persistance_parameter,
          accuracy_metric_choice = accuracy_metric_choice
        ) 
      elif (comparison_method_choice == Choice.KENDALL_TAU): # 3D plot using Kendall-Tau
        print("Making 3D plot...")
        plot_3d(
          kendalls_tau_b_between_specific_epochs,
          epochs=epochs_amount,
          data_flag=dataset_choice,
          accuracy_metric_choice=accuracy_metric_choice
        )

if __name__ == "__main__":
  main()

