# SALDIRAY: Scalable and Adaptive Language Diagnostics for Remediation of Anomalies and Typos

SALDIRAY is a research project focused on developing scalable and adaptive language processing techniques for detecting and correcting various types of text anomalies including typos, misspellings, homophones, slang, and other informal language patterns.

## Project Overview

This project investigates automated text standardization methods through machine learning techniques, specifically focusing on:
- Text anomaly detection and correction
- Handling of informal language patterns (slang, homophones, misspellings)
- Fine-tuning language models for text standardization tasks
- Evaluation of different text corruption and remediation approaches

## Repository Structure

### Core Components

#### `dataset_broker/`
Contains modules for dataset management and text corruption:

- **`dataset_loader.py`** - Unified dataset loading interface supporting multiple sources:
  - 20 Newsgroups dataset
  - Wikipedia (English and Turkish)
  - IMDB reviews
  - Hate speech datasets
  - SemEval datasets
  - Climate FEVER
  - Cardiff tweet topic classification

- **`misspeller.py`** - Text corruption engine implementing various error types:
  - Character-level operations (add, remove, replace, swap letters)
  - Keyboard neighbor replacements (QWERTY layout-aware)
  - Homophone substitutions
  - Slang word replacements
  - Social media artifacts (hashtags, mentions, profanity)

- **`dataset_broker.ipynb`** - Jupyter notebook for interactive dataset exploration and processing

#### `finetuning/`
Model training and fine-tuning components:

- **`finetune_model.py`** - Fine-tuning pipeline for language models:
  - Qwen2.5-Coder-7B-Instruct model adaptation
  - LoRA (Low-Rank Adaptation) configuration
  - System prompt for text formalization tasks
  - Training with conversation format (system/user/assistant)

#### `standardization_evaluation/`
Evaluation framework for text standardization performance:

- **`standardization_evaluation.ipynb`** - Comprehensive evaluation toolkit:
  - Token-level alignment using LCS (Longest Common Subsequence)
  - Precision, recall, F1-score metrics for correction tasks
  - Levenshtein distance-based accuracy measurements
  - Support for both exact match and partial correction evaluation
  - Mock dataset generation for testing evaluation pipelines

### Data

#### `data/standardization_experiment_1_data/`
Controlled experiment datasets with artificially corrupted Wikipedia text:
- **`wikipedia_golden_dataset_1000_final.csv`** - Base dataset with corruption statistics
- **`wikipedia_golden_dataset_1000_final_homophones.csv`** - Homophone-focused corruptions
- **`wikipedia_golden_dataset_1000_final_misspellings.csv`** - Misspelling-focused corruptions  
- **`wikipedia_golden_dataset_1000_final_slang.csv`** - Slang substitution corruptions

#### `data/standardization_experiment_2_data/`
Natural language degradation experiments:
- **`newsgroup_golden_dataset_1000_naturally_broken_native.csv`** - Native speaker informal text
- **`newsgroup_golden_dataset_1000_naturally_broken_non_native.csv`** - Non-native speaker informal text

## Key Features

### Text Corruption Methods
- **Character-level errors**: Insertion, deletion, substitution, transposition
- **Phonetic errors**: Homophone substitutions based on context
- **Lexical variations**: Slang and informal language patterns
- **Keyboard errors**: QWERTY layout-aware character substitutions
- **Social media elements**: Hashtags, mentions, profanity injection

### Model Training
- Fine-tuning approach using LoRA for parameter-efficient adaptation
- Conversation-based training format with system prompts
- Multi-epoch training with validation and checkpointing
- Support for large-scale datasets (900K samples)

### Evaluation Framework
- **Token-level evaluation**: Precision, recall, F1-score based on aligned corrections
- **Sentence-level accuracy**: Exact match comparison between corrected and reference texts
- **Edit distance metrics**: Levenshtein distance for measuring correction quality
- **Error type classification**: Detailed tracking of correction types and patterns
- **Native vs non-native analysis**: Comparative evaluation across speaker types
- **Cross-dataset generalization**: Performance assessment across different text domains

## Usage

### Dataset Loading
```python
from dataset_broker.dataset_loader import load_dataset

# Load 20 Newsgroups dataset
data, labels, extra = load_dataset('newsgroup', sub_size=1000)

# Load Wikipedia English dataset  
wiki_data, _, _ = load_dataset('wikipedia_en', sub_size=5000)
```

### Text Corruption
```python
from dataset_broker.misspeller import broke_dataset

# Apply random corruptions with 20% probability
corrupted = broke_dataset(texts, prob=0.2)

# Apply specific corruption types
from dataset_broker.misspeller import replace_with_variant, add_letter

modified_text = replace_with_variant(text, homophones_df)
```

### Model Fine-tuning
The fine-tuning script supports training models for text standardization with configurable parameters for batch size, learning rate, and training duration.

### Evaluation
```python
from standardization_evaluation.standardization_evaluation import evaluate_corrections, evaluate_typo_correction

# Evaluate standardization performance
metrics = evaluate_corrections(broken_texts, reference_texts, corrected_texts)
print(f"F1-Score: {metrics['f1_catch']}")

# Evaluate typo correction accuracy
typo_metrics = evaluate_typo_correction(reference_texts, corrected_texts)
print(f"Accuracy: {typo_metrics['accuracy']}%")
```

## Research Applications

This codebase supports research in:
- Automated text standardization and correction
- Robust language model training on noisy text
- Analysis of language variation patterns
- Cross-linguistic text processing challenges
- Social media and informal text normalization

## Dependencies

- PyTorch and Transformers (for model training)
- Pandas and scikit-learn (for data processing)
- Datasets library (for HuggingFace dataset integration)
- PEFT and TRL (for efficient fine-tuning)
- Language detection and text preprocessing libraries

## Pre-trained Models

Our fine-tuned text standardization model is available on HuggingFace:

**🤗 [SALDIRAY Text Standardization Model](https://huggingface.co/tweetpie/saldiray-text-standardization)**

This model has been fine-tuned on large-scale datasets for automatic text standardization, handling:
- Spelling corrections
- Grammar normalization
- Slang and informal language standardization
- Homophone disambiguation
- Social media text cleaning

## Dataset Sources

The project utilizes various public datasets including Wikipedia dumps, 20 Newsgroups, IMDB reviews, and specialized linguistic resources for homophones and slang terminology.