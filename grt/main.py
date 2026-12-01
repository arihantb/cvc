# ==============================================================================
# Implementation of Grammar Filtering for Syntax-Guided Synthesis (GRT)
# Based on the paper by Morton et al.
# ==============================================================================

# main.py

import json
import os
import random
import requests

from logging import critical
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from cvc5_solver.program_generator import generate_programs
from grt.dataset_preparation import SyGuSDataset
from grt.model_creation import CriticalityPredictor, TimingPredictor
from grt.model_training import GRTTrainer
from grt.model_evaluation import GRTEvaluator
from grt.model_handler import GRTModelHandler

# --- 1. SETUP ---
# Create sample grammar terminals for PBE Strings track
sample_grammar = [
    "*",
    "+",
    "-",
    "<",
    "<=",
    "=",
    ">",
    ">=",
    "^",
    "abs",
    "and",
    "div",
    "ite",
    "not",
    "or",
    "sqrt",
    "str.++",
    "str.<",
    "str.<=",
    "str.at",
    "str.contains",
    "str.from_int",
    "str.indexof",
    "str.len",
    "str.prefixof",
    "str.replace_all",
    "str.rev",
    "str.substr",
    "str.suffixof",
    "str.to_int",
    "str.to_lower",
    "str.to_upper",
    "xor",
]
print(f"--- 1. Initializing Setup ---")
print(f"Loaded grammar with {len(sample_grammar)} terminals.")

# --- 2. DATASET PREPARATION ---
print("\n--- 2. Preparing Datasets ---")

# Download words.txt if not already present
if not os.path.exists("data/words.txt"):
    print("Downloading words.txt")
    os.makedirs("data", exist_ok=True)

    url = "https://raw.githubusercontent.com/dwyl/english-words/refs/heads/master/words.txt"
    output_path = "data/words.txt"

    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    block_size = 1024

    with open(output_path, "wb") as file, tqdm(
        total=total_size, unit="B", unit_scale=True, ncols=100
    ) as progress_bar:
        for chunk in response.iter_content(block_size):
            file.write(chunk)
            progress_bar.update(len(chunk))

    print(f"Download complete: {output_path}")

# Generate programs and save to data/programs.txt if not already present
if not os.path.exists("data/programs.txt"):
    print("Generating programs and saving to data/programs.txt")
    generate_programs(n=100000, out_file="data/programs.txt")
    print("Randomizing the lines...")

    with open("data/programs.txt", "r") as f:
        data = [(random.random(), line) for line in f]

    data.sort()

    with open("data/programs.txt", "w") as f:
        for _, line in data:
            f.write(line)

dataset_generator = SyGuSDataset(sample_grammar)

# Generate criticality and timing datasets based on the methodology in the paper
if os.path.exists("data/dataset.json"):
    with open("data/dataset.json", "r") as f:
        criticality_dataset = json.load(f)
else:
    criticality_dataset = dataset_generator.generate_criticality_dataset()

    with open("data/dataset.json", "w") as f:
        json.dump(criticality_dataset, f, indent=2)

    print("Saved generated criticality dataset to data/dataset.json")

timing_dataset = dataset_generator.generate_timing_dataset(criticality_dataset)
print(f"Generated {len(criticality_dataset)} criticality samples.")
print(f"Generated {len(timing_dataset)} timing samples.")

# Split data for training and validation
train_data, val_data = train_test_split(
    criticality_dataset, test_size=0.2, random_state=42
)
print(
    f"Split data into {len(train_data)} training and {len(val_data)} validation samples."
)

# --- 3. MODEL CREATION ---
print("\n--- 3. Creating Models ---")
# Create models for criticality prediction and timing prediction
input_size = dataset_generator.vector_size
num_terminals = len(sample_grammar)
crit_model = CriticalityPredictor(input_size, num_terminals)
timing_pred = TimingPredictor(num_terminals)

# --- 4. MODEL TRAINING ---
print("\n--- 4. Training Models ---")
# Train the criticality and timing prediction models
trainer = GRTTrainer(crit_model, timing_pred)
training_history = trainer.train_criticality_model(train_data, val_data)
trainer.train_timing_predictor(timing_dataset)  # Use trainer's method

# --- 5. MODEL EVALUATION ---
print("\n--- 5. Evaluating Criticality Model ---")
# Evaluate the criticality model and print results
evaluator = GRTEvaluator(trainer, sample_grammar)
eval_results = evaluator.evaluate_criticality_model(val_data)
print("Overall Evaluation Results:")
print(eval_results["overall"])

# --- 6. OUTPUT/SAVE MODELS ---
print("\n--- 6. Saving Trained Models and Metadata ---")
GRTModelHandler.save_models(
    criticality_model=crit_model,
    timing_predictor=timing_pred,
    grammar_terminals=sample_grammar,
    training_history=training_history,
    eval_results=eval_results,
)

# -- 7. TEST MODEL ---
print("\n--- 7. Testing Trained Models ---")
# Load saved models
loaded_crit_model, loaded_timing_pred, loaded_metadata = GRTModelHandler.load_models(
    "grt_models"
)

# Re-initialize trainer and evaluator with loaded models
loaded_trainer = GRTTrainer(loaded_crit_model, loaded_timing_pred)
loaded_evaluator = GRTEvaluator(loaded_trainer, loaded_metadata["grammar_terminals"])

# Example usage: Predict reduced grammar for new constraints
print("\n--- Example: Predicting Reduced Grammar for New Constraints ---")
example_constraints = [
    ("this is long text", "text"),
    ("this is another long sentence", "sentence"),
    ("testing another string", "string"),
    ("another example", "example"),
]

# Predict reduced grammar for new constraints
terminals_to_remove = loaded_evaluator.predict_reduced_grammar(example_constraints)
terminals_to_remove_str = list(map(lambda x: sample_grammar[x], terminals_to_remove))

print(f"\nTerminals recommended for removal: {terminals_to_remove_str}")

# Simulate synthesis improvement
simulated_results = loaded_evaluator.simulate_synthesis_improvement(
    original_grammar_size=len(sample_grammar), removed_terminals=terminals_to_remove
)

print("\nSimulated Synthesis Improvement:")
print(f"  Grammar Reduction: {simulated_results['grammar_reduction']:.2%}")
print(f"  Estimated Speedup: {simulated_results['estimated_speedup']:.2f}x")
print(f"  Time Savings: {simulated_results['time_savings_percent']:.2f}%")
print(f"  Removed Terminals: {simulated_results['removed_terminals']}")

print("\n--- GRT Process Completed ---")
