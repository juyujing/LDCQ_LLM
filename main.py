# main.py
# ======================================================================================
# 0. Specify GPU (Core Modification)
# ======================================================================================
import os
from torch.utils.data import DataLoader
import torch.nn.functional as F

# Set environment variable BEFORE importing torch
# If the list is empty, all available GPUs will be used
SPECIFIED_GPUS = "0" 
if SPECIFIED_GPUS:
    os.environ['CUDA_VISIBLE_DEVICES'] = SPECIFIED_GPUS

# main.py
import torch
import transformers
import time
import os
import numpy as np
import sys
import torch.distributed as dist
import random

# Ensure dataloader.py is in the Python path
try:
    from dataloader import prepare_dt_data
except ImportError:
    print("[ERROR] 'dataloader.py' not found.")
    print("Please ensure 'main.py' and 'dataloader.py' are in the same directory.")
    sys.exit(1)

# --- 1. Global Configuration ---
CONFIG = {
    'state_dim': 10,  # Simulated state dimension
    'a_dim': 2,       # Simulated action dimension
    'max_len': 20,    # Trajectory snippet length
    'gamma': 0.99,
    'batch_size': 32
}

# --- 2. Load LLaMA Model ---
def load_llama_pipeline(model_id="./llama_dt_sepsis_policy_70b_bf16"):
    """
    Loads the Hugging Face pipeline (should only be run once).
    """
    cache_dir = os.environ.get("HF_HOME")
    if cache_dir:
        print(f"[INFO] HF_HOME: Models will be cached to: {cache_dir}")
    else:
        print("[WARNING] HF_HOME not detected. Models will cache to ~/.cache/huggingface/")

    print(f"\n[INFO] Starting to load model: Llama-3.1-DT-Sepsis-70B-BF16 (this may take a few minutes)...")
    start_time = time.time()

    try:
        pipeline = transformers.pipeline(
            "text-generation",
            model=model_id,
            model_kwargs={"torch_dtype": torch.bfloat16}, 
            device_map="auto",
        )
    except Exception as e:
        print(f"[ERROR] Error loading model: {e}")
        print("Please ensure you are logged into Hugging Face (use 'huggingface-cli login')")
        print("and that you have access to meta-llama/Meta-Llama-3.1-70B-Instruct.")
        sys.exit(1)

    end_time = time.time()
    print(f"[SUCCESS] Model loaded successfully in {end_time - start_time:.2f} seconds.")
    return pipeline

# --- 3. Load and Process Data ---
def load_initial_data(config):
    """
    [New Function]
    Calls dataloader.py to prepare all data and scalers (should only be run once).
    """
    print("\n[INFO] Preparing and loading simulated sepsis data (5000 patients)...")
    
    if dist.is_initialized():
         print("[WARNING] Detected residual distributed process, cleaning up...")
         dist.destroy_process_group()

    # 1. Call the core function from dataloader.py
    train_loader, _, scalers = prepare_dt_data(config)
    print("[SUCCESS] Data loading complete.")
    
    return train_loader, scalers

def get_random_patient_data(train_loader, scalers, config):
    """
    [Modified]
    Randomly extracts the 'current' state of a simulated patient from the loaded data.
    This function is now very fast as it no longer reloads the data.
    """
    # 1. Get the underlying Dataset from the DataLoader
    train_dataset = train_loader.dataset
    num_train_patients = len(train_dataset)
    
    # 2. Randomly select a patient index
    random_patient_idx = random.randint(0, num_train_patients - 1)
    
    # 3. Directly get the random trajectory snippet for that patient from the Dataset
    patient_snippet = train_dataset[random_patient_idx]
    
    # 4. Get the state from the last timestep of the snippet (the 'current' state)
    current_state_normalized = patient_snippet['states'][-1].numpy()

    # 5. [KEY] Inverse transform the standardization
    current_state_original = scalers['state'].inverse_transform(
        current_state_normalized.reshape(1, -1)
    )[0] 
    
    print(f"\n[INFO] Extracted simulated data for random patient (Index {random_patient_idx}) (after inverse scaling):")
    print(current_state_original)
    
    return current_state_original

# --- 4. Prompt Engineering ---
def format_prompt_for_llama(patient_state, config):
    """
    Converts numerical data into a text prompt that LLaMA can understand. (Logic unchanged)
    """
    # Feature names must now be in English
    feature_names = [
        "Heart Rate (HR)", "Systolic Blood Pressure (SBP)", "Diastolic Blood Pressure (DBP)", "Respiratory Rate (RR)", 
        "Temperature (Temp)", "Oxygen Saturation (SpO2)", "Glucose", "Lactate", 
        "White Blood Cell Count (WBC)", "Creatinine"
    ]
    
    if len(feature_names) != config['state_dim']:
         print(f"[ERROR] CONFIG['state_dim'] ({config['state_dim']}) does not match the length of feature_names ({len(feature_names)}).")
         print("Please modify the 'feature_names' list in format_prompt_for_llama in main.py.")
         sys.exit(1)

    # Build the English prompt string
    patient_data_str = "Here is the current clinical data for a simulated sepsis patient (Note: these values are generated from a simulator with a mean of ~10 and std dev of ~5, they are not real clinical units):\n"
    for name, value in zip(feature_names, patient_state):
        patient_data_str += f"- {name}: {value:.2f}\n"

    prompt = (
        f"{patient_data_str}\n"
        "You are a clinical AI assistant. This patient is suspected of having sepsis.\n"
        "Although these data values are simulated (not real units), please analyze the patient's potential risk based on their *relative values* (e.g., assume 10 is 'normal', "
        "above 15 is 'very high', and below 5 is 'very low').\n"
        "Provide recommendations for the next steps in treatment (e.g., fluid resuscitation, vasopressors, antibiotics, etc.)."
    )
    return prompt

# --- 5. Main Execution Function (Modified) ---
def main():
    # Step 1: Load LLM (run only once)
    pipeline = load_llama_pipeline()

    # Step 2: Load Data (run only once)
    train_loader, scalers = load_initial_data(CONFIG)

    # Step 3: Enter continuous analysis loop
    while True:
        # 3.1 "Read" a random patient case
        patient_state = get_random_patient_data(train_loader, scalers, CONFIG)

        # 3.2 Build the prompt
        user_prompt = format_prompt_for_llama(patient_state, CONFIG)
        
        print("\n" + "="*20 + " Generating Recommendation " + "="*20)
        # print(f"Constructed Prompt (User Prompt):\n{user_prompt}") # Optional: Uncomment to see the full prompt

        # 3.3 Prepare message history and call LLaMA
        messages = [
            {"role": "system", "content": "You are a helpful and expert clinical AI assistant. You provide sepsis treatment recommendations based on simulated patient data."},
            {"role": "user", "content": user_prompt}
        ]

        print("\n[INFO] Llama is generating a treatment strategy...")
        start_time = time.time()

        try:
            # 3.4 Execute inference
            outputs = pipeline(
                messages,
                max_new_tokens=4096, # Increased token limit from your code
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
            )
            
            model_response = outputs[0]["generated_text"][-1]
            generated_text = model_response['content']

            end_time = time.time()
            print(f"[SUCCESS] Recommendation generated in {end_time - start_time:.2f} seconds.")
            
            print("\n" + "="*20 + " LLaMA Treatment Recommendation " + "="*20)
            print(f"{generated_text}")

        except Exception as e:
            print(f"[ERROR] Error during LLaMA inference: {e}")

        # 3.5 [KEY] Wait for user input
        print("\n" + "="*50)
        print("Analysis complete.")
        
        # input() will wait for the user
        # 1. If the user just presses [Enter], user_choice will be "" (empty string)
        # 2. If the user presses 'q' then [Enter], user_choice will be "q"
        user_choice = input("Press [Enter] to analyze the next case, or type any character (e.g., 'q') and press [Enter] to quit: ")
        
        if user_choice != "":
            # If user_choice is not an empty string, the user typed something
            print("[INFO] Received exit command. Shutting down.")
            break # Exit the while True loop
        
        # If user_choice is an empty string, the loop continues
        print("\n[INFO] Loading next random case...\n")

if __name__ == "__main__":
    main()