def prompt_user(first_experiment_no, last_experiment_no):
    valid_input = False
    print("From which experiment do you wish to retrieve data from?")
    while valid_input == False:
        for i in range(first_experiment_no, last_experiment_no+1):
            print(f"EX{str(i)} ({str(i)})")
        experiment_choice = int(input("Choice: "))
        if experiment_choice < first_experiment_no or experiment_choice > last_experiment_no:
            print("Invalid input.")
        else:
            valid_input = True
    return experiment_choice

def prompt_user_performance_metric(experiment_choice):
    if experiment_choice != 3:
        performance_metric_choice = "accuracy"
        return performance_metric_choice
    
    valid_input = False
    print("Write the name of the performance metric you want to make a data analysis of")
    while valid_input == False:
        print(f"test_accuracy")
        print(f"validation_accuracy")
        print(f"training_accuracy")
        print(f"test_loss")
        print(f"validation_loss")
        print(f"training_loss")
        performance_metric_choice = str(input("Choice: "))
        if (performance_metric_choice == "test_accuracy" or performance_metric_choice == "validation_accuracy" or
            performance_metric_choice == "training_accuracy" or performance_metric_choice == "test_loss" or
            performance_metric_choice == "validation_loss" or performance_metric_choice == "training_loss"
        ):
            valid_input = True
        else:
            print("---------------------------Invalid input---------------------------")
    return performance_metric_choice