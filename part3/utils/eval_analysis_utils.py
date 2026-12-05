import os
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datasets import load_dataset
import matplotlib.pyplot as plt


def evaluate_predictions(output_path, model_name, instruction_type, print_results=True):
    """A function that processes the predictions given the path you have used to save 
    the predictions and the model name and instruction type you have used,
    and returns the classification scores for each assessed fold"""
    predictions = os.listdir(output_path)
    predictions = [p for p in predictions if (model_name + "_") in p and instruction_type in p]

    #Load predictions
    predictions_list = [(p.split("_")[-1].replace(".json", ""),json.load(open(f"{output_path}/{p}", "r"))) for p in predictions]
    
    dict_performance = {}
    p = []
    for i in range(len(predictions_list)):
        fold, predictions = predictions_list[i]
        p.append(predictions)

        preds = []
        gold = []
        for v in predictions.values():
            preds.append(v["predicted_label"])
            gold.append(v["label"])

        dict_performance[fold] = {
            "accuracy": accuracy_score(gold, preds),
            "precision": precision_score(gold, preds, average="macro", zero_division=0),
            "recall": recall_score(gold, preds, average="macro", zero_division=0),
            "f1": f1_score(gold, preds, average="macro", zero_division=0),
            "macro F1": f1_score(gold, preds, average="macro", zero_division=0),
            "micro F1": f1_score(gold, preds, average="micro", zero_division=0),
            "weighted F1": f1_score(gold, preds, average="weighted", zero_division=0)
        }
    
    if print_results:
        for fold, result in dict_performance.items():
            print(f"Fold {fold}:")
            print(f"Accuracy: {result['accuracy']:.4f}")
            print(f"Precision: {result['precision']:.4f}")
            print(f"Recall: {result['recall']:.4f}")
            print(f"F1: {result['f1']:.4f}")
            print(f"Macro F1: {result['macro F1']:.4f}")
            print(f"Micro F1: {result['micro F1']:.4f}")
            print(f"Weighted F1: {result['weighted F1']:.4f}")
            print("--------------------------------")
        
    return dict_performance

def plot_results(results_0_shot, results_few_shot):
    fig, axs = plt.subplots(1, 4, figsize=(25, 5))
    axs[3].bar(results_0_shot.keys(), [x["precision"] for x in results_0_shot.values()], label="0-shot", alpha=0.5)
    axs[3].bar(results_few_shot.keys(), [x["precision"] for x in results_few_shot.values()], label="few-shot", alpha=0.5)
    axs[3].legend(loc="lower right")
    axs[3].set_title("Precision")
    
    axs[2].bar(results_0_shot.keys(), [x["recall"] for x in results_0_shot.values()], label="0-shot", alpha=0.5)
    axs[2].bar(results_few_shot.keys(), [x["recall"] for x in results_few_shot.values()], label="few-shot", alpha=0.5)
    axs[2].legend(loc="lower right")
    axs[2].set_title("Recall")
    
    axs[1].bar(results_0_shot.keys(), [x["macro F1"] for x in results_0_shot.values()], label="0-shot", alpha=0.5)
    axs[1].bar(results_few_shot.keys(), [x["macro F1"] for x in results_few_shot.values()], label="few-shot", alpha=0.5)
    axs[1].legend(loc="lower right")
    axs[1].set_title("Macro F1")
    
    axs[0].bar(results_0_shot.keys(), [x["accuracy"] for x in results_0_shot.values()], label="0-shot", alpha=0.5)
    axs[0].bar(results_few_shot.keys(), [x["accuracy"] for x in results_few_shot.values()], label="few-shot", alpha=0.5)
    axs[0].legend(loc="lower right")
    axs[0].set_title("Accuracy")
    
    plt.show()
