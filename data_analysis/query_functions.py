from enum import Enum

from dotenv import load_dotenv
from functools import lru_cache
import os
from supabase import create_client, Client

EXPERIMENT_1_SEED_UPPER_BOUND = 200

FIRST_ROW = 0

class ExperimentChoice(Enum):
    FIRST_EXPERIMENT_NO = 1
    SECOND_EXPERIMENT_NO = 2
    THIRD_EXPERIMENT_NO = 3




def create_supabase_connection():
    # Load environment variables from .env
    load_dotenv()

    # Setup the connection to Supabase
    url: str = os.environ.get("SUPABASE_URL")
    key: str = os.environ.get("SUPABASE_KEY")
    supabase: Client = create_client(url, key)

    return supabase

# Query structure: Contains a list variable called "data", that is a list of dictionaries.
# The index of the list represents the row number, the key (dictionary) is the name of the column, and the value (dictionary) is the data point of the column and row
@lru_cache(maxsize=None)
def query_test_training_result(supabase):
    return (
        supabase.table("training_result")
        .select("*")
        .execute()
    )
@lru_cache(maxsize=None)
def query_distinct_training_epoch_no(supabase):
    return (
        supabase.table("distinct_training_result_epoch_no")
        .select("*")
        .execute()
    )
@lru_cache(maxsize=None)
def query_last_training_epoch_accuracies(supabase, last_epoch):
    return (
        supabase.table("training_result")
        .select("accuracy")
        .eq("epoch_no", last_epoch)
        .execute()
    )

@lru_cache(maxsize=None)
def query_epoch_accuracies_experiment_1(supabase, epoch):
    """
    Returns training_id, seed, epoch_no, accuracy (testing) for seed 1-200 in experiment 1 for the specified epoch. 
    """

    return (
        supabase.from_("training_run")
        .select("seed, training_result(epoch_no, accuracy)")
        .eq("training_result.epoch_no", epoch)
        .eq("experiment_no", 1)
        .lt("seed", EXPERIMENT_1_SEED_UPPER_BOUND+1)
        .order("seed", desc=False)
        .execute()
    )
@lru_cache(maxsize=None)
def query_epoch_accuracies_experiment_2_300_seeds(supabase, epoch):
    """
    Returns training_id, seed, epoch_no, accuracy (testing) for seed 201-500 in experiment 2 for the specified epoch. 
    """

    return (
        supabase.from_("training_run")
        .select("seed, training_result(epoch_no, accuracy)")
        .eq("training_result.epoch_no", epoch)
        .eq("experiment_no", 2)
        .order("seed", desc=False)
        .execute()
    )

@lru_cache(maxsize=None)
def query_epoch_accuracies_experiment_2_500_seeds(supabase, epoch):
    """
    Returns training_id, seed, epoch_no, accuracy (testing) for seed 1-500 in experiment 2 for the specified epoch. 
    """

    return (
        supabase.from_("training_run")
        .select("seed, training_result(epoch_no, accuracy)")
        .eq("training_result.epoch_no", epoch)
        .or_('experiment_no.in.(2,1)')
        .order("seed", desc=False)
        .execute()
    )

@lru_cache(maxsize=None)
def query_epoch_accuracies_experiment_3(supabase, epoch: int, accuracy_metric_choice: str):
    """
    Returns training_id, seed, epoch_no, validation accuracy for seed 1-200 in experiment 3 for the specified epoch. 
    """

    return (
        supabase.from_("training_run")
        .select(f"seed, training_result_convergence(epoch_no, {accuracy_metric_choice})")
        .eq("training_result_convergence.epoch_no", epoch)
        .eq("experiment_no", 3)
        .order("seed", desc=False)
        .execute()
    )
def query_training_result_experiment(supabase, experiment_no):
    if experiment_no == ExperimentChoice.THIRD_EXPERIMENT_NO.value:
        response = (
            supabase.table("training_result_convergence")
            .select("*")
            .execute()
        )
        return response.data
    else:
        response = (
            supabase.table("training_run")
            .select("training_result(*)")
            .eq("experiment_no", experiment_no)
            .execute()
        )

        # When using a join on the supabase table it returns the data as a list of the seeds with a dictionary called 'training_result' which contains the data we want.
        # Our data analysis code expects the results to be in 1 list of dictionaries therefore this for loop is vital.
        data = []
        for i in range(len(response.data)):
            data.extend(response.data[i]['training_result'])

        return data

def query_distinct_training_epoch_no(supabase, experiment_no):
    if experiment_no == ExperimentChoice.THIRD_EXPERIMENT_NO.value:
        response = (
            supabase.table("distinct_training_result_convergence_epoch_no")
            .select("*")
            .execute()
        )
    else:
        response = (
            supabase.table("distinct_training_result_epoch_no")
            .select("*")
            .execute()
        )

    return response.data

def query_training_epoch_accuracies_experiment(supabase, epoch, experiment_no, need_seed: bool = False):
    if experiment_no == ExperimentChoice.THIRD_EXPERIMENT_NO.value:
        if (need_seed == False):
            response = (
                    supabase.table("training_result_convergence")
                    .select("*")
                    .eq("epoch_no", epoch)
                    .execute()
                    )
            return response.data
        elif (need_seed == True):
            response = (
                    supabase.table("training_result_convergence")
                    .select("training_run(seed), epoch_no, test_accuracy, validation_accuracy, training_accuracy, validation_loss, training_loss, test_loss")
                    .eq("epoch_no", epoch)
                    .order("training_run(seed)", desc=False)
                    .execute()
                    )
            return response.data

    else:
        response = (
            supabase.table("training_run")
            .select("training_result(accuracy)")
            .eq("experiment_no", experiment_no)
            .eq("training_result.epoch_no", epoch)
            .execute()
        )
    
        # When using a join on the supabase table it returns the data as a list of the seeds with a dictionary called 'training_result' which contains the data we want.
        # Our data analysis code expects the results to be in 1 list of dictionaries therefore this for loop is vital.
        data = []
        for i in range(len(response.data)):
            data.extend(response.data[i]['training_result'])

        return data

def query_training_min_loss_epoch_accurcies(supabase):
    response = (
        supabase.table("exp3_converged")
        .select("*")
        .execute()
    )

    return response

def query_training_best_accuracies_experiment(supabase, experiment_no):
    if experiment_no == ExperimentChoice.THIRD_EXPERIMENT_NO.value:
        exit("Best accuracy only implemented for EXP1-2 currently")
    else:
        response = (
            supabase.table("exp2_max_accuracy")
            .select("max")
            .eq("experiment_no", experiment_no)
            .execute()
        )

        return response

def query_training_converged_epochs(supabase, tolerance, required_consecutive_passes):
    """
    The function calculates the convergence epoch of each seed in table training_result_convergence,
    using the early stopping method defined in the Convergence subsection of Theory.
    Outputs dictionary with seed as key, and convergence epoch as value.
    """
    if required_consecutive_passes < 1:
        exit("There must be at least one required pass")

    # Seed number is key, value is array with epoch number as index and value is corresponding validation loss
    seeds_dictionary = dict()
    # Seed number is key, and the value is epoch number of convergence.
    seed_converged_epoch = dict()

    response = (
        supabase.table("training_result_convergence")
        .select("training_run(seed), epoch_no, validation_loss")
        .order("training_run(seed)").order("epoch_no")
        .execute()
    )

    # Converts Supabase response to previously described format of seeds_dictionary
    for row in response.data:
        seed_no = row["training_run"]["seed"]
        val_loss = row["validation_loss"]
        seeds_dictionary.setdefault(seed_no, []).append(val_loss)

    # Calculates epoch number of convergence based on Convergence subsection of Theory
    for seed in seeds_dictionary.keys():
        passes = 0
        for epoch, validation_loss in enumerate(seeds_dictionary.get(seed)):
            # Return None, if there are fewer epochs left, than required consecutive passes
            epochs_left = len(seeds_dictionary[seed]) - (epoch+1)
            if epochs_left + passes < required_consecutive_passes:
                seed_converged_epoch[seed] = None
                break

            # If absolute difference is greater than tolerance, go to next epoch.
            # Else, check for consecutive passes.
            if abs(validation_loss - seeds_dictionary.get(seed)[epoch+1]) > tolerance:
                passes = 0
                continue
            else:
                passes += 1
                if passes == required_consecutive_passes:
                    # +1 is to get start position of 0-index
                    seed_converged_epoch[seed] = epoch+1-required_consecutive_passes
                    break

    return seed_converged_epoch


def query_experiment_3_max_accuracies(supabase: Client, column_name: str):

    response = (
        supabase.table("exp3_max")
        .select(column_name)
        .eq("experiment_no", 3)
        .execute()
    )

    return response

