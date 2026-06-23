# Fine-Tuning Gemma 3 with LoRA on macOS

This repository provides a starter Jupyter Notebook for fine-tuning the Gemma 3 (270M parameters) base language model using Low-Rank Adaptation (LoRA) on Apple Silicon. The implementation uses PyTorch MPS (Metal Performance Shaders) for hardware acceleration, Hugging Face Transformers, TRL (Transformer Reinforcement Learning) and PEFT (Parameter-Efficient Fine-Tuning).

The model is fine-tuned on a medical Q&A dataset to demonstrate how to adapt a base small language model (SLM) for specialized domain-specific tasks. The reader should be able to adapt this notebook to fine tune the model on their own use-case and dataset.

* **System Spec:** Tested on a MacBook Pro M1 with 16 GB RAM and ~35 GB free disk space.


## Implementation Steps

The fine-tuning process is structured as follows:

### 1. Device and Model Configuration
* Load the base `google/gemma-3-270m` model. The base model is chosen instead of the instruction-tuned (`-it`) version to demonstrate custom task tuning.
* Save the tokenizer and model locally to avoid redundant downloads. The model is loaded in `bfloat16` format to prevent garbled probabilities associated with `float16`.

### 2. Dataset Loading and Processing
* Load the medical Q&A flashcards dataset (`medalpaca/medical_meadow_medical_flashcards`).
* Convert the Alpaca-style dataset (instruction, input and output) into Gemma 3 control tags using a custom Jinja chat template.
* Split the dataset into training (93%), testing (5%) and holdout (2%) subsets. The test set is kept small to limit compute-heavy evaluation steps during training.

### 3. Baseline Evaluation
* Evaluate the out-of-the-box base model on the holdout dataset to establish a baseline.
* Metrics computed include BLEU, ROUGE-1, ROUGE-2, ROUGE-L and token-level unigram F1 score.

### 4. LoRA Adapter Configuration
* Define the parameter-efficient adapter structure using `LoraConfig`.
* Target modules include attention layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MLP layers (`gate_proj`, `up_proj`, `down_proj`).
* The rank is set to `r=16` with `lora_alpha=32` and a dropout of `0.05`. Trainable parameters make up only 1.4% of the total model weights (~3.8M parameters).

### 5. Supervised Fine-Tuning
* Train using TRL's `SFTTrainer` with `SFTConfig`.
* Gradient accumulation is set to 4 to simulate a larger virtual batch size.
* Training loss is logged every 100 steps and evaluation is run on the test dataset.

### 6. Saving and Merging Weights
* Save the trained LoRA adapters locally.
* Reload the base model, load the adapters, merge the weights using `merge_and_unload()` and save the unified model in SafeTensors format.

### 7. Evaluation and Benchmarking
* Evaluate the fully merged model on the holdout set.
* Compare metrics against the baseline to verify improvements in generation quality and sequence structure.
