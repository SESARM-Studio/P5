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

def prompt_choose_accuracy():
    valid_input = False
    print("From which epoch should the accuracy by chosen from?")
    while valid_input == False:
        print(f"The last epoch (1) \nThe best epoch [exp1 & exp2: epoch with max acc.] (2)")
        accuracy_choice = int(input("Choice: "))
        if accuracy_choice not in [1,2]:
            print("Invalid input.")
        else:
            valid_input = True
    return "last_epoch" if accuracy_choice == 1 else "best_epoch"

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

def prompt_user_accuracy_metric():
    valid_input = False
    print("Write the name of the accuracy metric you want to make a data analysis of")
    while valid_input == False:
        print(f"test_accuracy")
        print(f"validation_accuracy")
        print(f"training_accuracy")
        performance_metric_choice = str(input("Choice: "))
        if (performance_metric_choice == "test_accuracy" or performance_metric_choice == "validation_accuracy" or
            performance_metric_choice == "training_accuracy"
        ):
            valid_input = True
        else:
            print("---------------------------Invalid input---------------------------")
    return performance_metric_choice

def prompt_define_best_epoch():
    valid_input = False
    print("Write the name of how the best epoch is defined")
    while valid_input == False:
        print("min loss epoch")
        print("convergence epoch")
        print("max accuracy epoch")
        best_epoch_choice = str(input("Choice: "))
        if best_epoch_choice == "min loss epoch" or best_epoch_choice == "convergence epoch"  or best_epoch_choice == "max accuracy epoch":
            valid_input = True
        else:
            print("---------------------------Invalid input---------------------------")
    return best_epoch_choice

def prompt_define_convergence():
    valid_input = False
    tolerance: float
    passes: int

    print("Choose convergence parameters!")
    print("What is the convergence loss tolerance [0,inf[ (float)?")
    while valid_input == False:
        tolerance = float(input("Choice: "))
        if (tolerance >= 0):
            valid_input = True
        else:
            print("---------------------------Invalid input---------------------------")

    valid_input = False
    
    print("How many consecutive passes necessary[1,inf[ (int)?")
    while valid_input == False:
        passes = str(input("Choice: "))
        if passes.isdigit(): # Fails if containing ',' or '.' (writing float values) or letters
            if (int(passes) >= 1):
                passes = int(passes)
                valid_input = True
            else:
                print("---------------------------Invalid input---------------------------")
        else:
            print("---------------------------Invalid input---------------------------")
    
    return tolerance, passes


