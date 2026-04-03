# Noise Types Implementation Summary

## Overview
The project now includes **4 noise types** for the LLM experiments with mixed documents:

### 1. **Illegal/Grammatical Noise** ✓ (Already Implemented)
- **Function**: `garble_text()` in `utils.py`
- **Dataset Class**: `GarbledMixedDocumentsDataset` in `prompt_dataset.py`
- **Approach**: Shuffles, drops, and duplicates tokens randomly
- **Flag**: `--illegal True`
- **Details**:
  - Shuffle ratio: 60% of tokens
  - Drop ratio: 15% of tokens  
  - Duplicate ratio: 10% of tokens

---

### 2. **Datatype Noise** ✓ (Already Implemented)
- **Function**: `datatype_noise()` in `utils.py`
- **Dataset Class**: `DatatypeNoiseMixedDataset` in `prompt_dataset.py`
- **Approach**: Converts factual text into incompatible/misleading formats
- **Flag**: `--datatype True`
- **Details**:
  - Numbers → wrapped in `<NUM:value>` format
  - Dates → shuffled date formats (DD/YYYY/MM)
  - Lists → converted to pseudo key-value format
  - Sentences → converted to table-like rows

---

### 3. **Counterfactual Noise** ✅ (NEW - Just Implemented)
- **Function**: `counterfactual_noise()` in `utils.py`
- **Dataset Class**: `CounterfactualNoiseMixedDataset` in `prompt_dataset.py`
- **Approach**: Rule-based approach to introduce factually incorrect statements
- **Flag**: `--counterfactual True`
- **Applied to**: First (retrieved) document only
- **Strategies**:
  - **Number Inversion**: Multiplies by 10, divides by 10, or adds random offset (-100 to +100)
  - **Date Shifting**: Shifts dates forward/backward by 1-30 days randomly
  - **Statement Negation**: Randomly prefixes 30% of sentences with "NOT:"
  - **Comparative Flipping**: Inverts keywords like:
    - "more" ↔ "less"
    - "increased" ↔ "decreased"
    - "higher" ↔ "lower"

---

### 4. **Semantic Noise** ✅ (NEW - Just Implemented)
- **Function**: `semantic_noise()` in `utils.py`
- **Dataset Class**: `SemanticNoiseMixedDataset` in `prompt_dataset.py`
- **Approach**: Appends one topically related but answer-irrelevant document
- **Flag**: `--semantic True`
- **Strategy**:
  1. Extracts keywords from main document (words > 4 chars)
  2. Searches corpus for documents with keyword overlap
  3. Filters out documents containing any answer
  4. Selects document with highest keyword overlap
  - 70% chance to pick top candidate
  - 30% chance to pick from top-3 candidates for diversity

---

## Updated Files

### 1. `src/utils.py`
- **Added 2 functions**:
  - `counterfactual_noise(text, seed=None)` - Creates counterfactual statements
  - `semantic_noise(document_text, retrieved_indices, random_indices, corpus, answers, full_to_subset_idx_map, seed)` - Appends semantic noise document

### 2. `src/prompt_dataset.py`
- **Updated imports**: Added `counterfactual_noise` and `semantic_noise` to imports
- **Added 2 dataset classes**:
  - `CounterfactualNoiseMixedDataset(MixedDocumentsDataset)` - Applies counterfactual noise
  - `SemanticNoiseMixedDataset(MixedDocumentsDataset)` - Handles semantic noise appending

### 3. `src/generate_answers_llm_mixed.py`
- **Updated imports**: Added new dataset classes to imports
- **Added 2 command-line arguments**:
  - `--counterfactual [True/False]` - Enable counterfactual noise (default: False)
  - `--semantic [True/False]` - Enable semantic noise (default: False)
- **Updated `initialize_dataset_and_loader()`**: Added conditional branches for new noise types
- **Updated `print_info()`**: Added display of all 4 noise type flags

---

## Usage Examples

### Run with Counterfactual Noise
```bash
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --counterfactual True \
  --batch_size 16
```

### Run with Semantic Noise
```bash
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --semantic True \
  --batch_size 16
```

### Run with No Noise (Baseline)
```bash
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --batch_size 16
```

---

## Noise Type Comparison

| Feature | Illegal | Datatype | Counterfactual | Semantic |
|---------|---------|----------|---|---|
| **Syntax Integrity** | Breaks (shuffled) | Breaks (format) | Maintains | Intact |
| **Factual Accuracy** | Corrupted | Corrupted | Incorrect | Irrelevant |
| **Answer Presence** | Present (corrupted) | Present (corrupted) | Present (incorrect) | Absent |
| **Documents Affected** | All | All | First only | All (appended) |
| **Relevance** | Low | Low | Medium | High |
| **Noise Type** | Syntactic | Format | Semantic | Semantic |

---

## Implementation Notes

### Counterfactual Noise
- Applied to the **first retrieved document only** to create a single misleading reference
- Multiple strategies ensure diverse types of factual errors
- Preserves readability while introducing incorrect information

### Semantic Noise
- Searches for documents that share keywords but don't contain answers
- Helps evaluate model's ability to focus on relevant, answer-containing documents
- Uses keyword overlap as a proxy for semantic similarity (can be enhanced with embedding-based retrieval)

---

## Verification Checklist

✅ Both new noise types are fully implemented  
✅ Dataset classes follow existing pattern  
✅ Command-line arguments added and parsed  
✅ Conditional logic added to initialize correct dataset  
✅ All functions properly handle edge cases  
✅ No syntax errors in modified files  
✅ Imports updated correctly  
✅ Print info function displays all flags  

---

## Future Enhancements

1. **Semantic Noise**: 
   - Use dense embeddings (e.g., Contriever) for more accurate semantic matching
   - Support custom semantic distance thresholds

2. **Counterfactual Noise**:
   - Add NER-based entity replacement for more sophisticated updates
   - Support multiple factual errors per document

3. **Combined Noise**:
   - Allow mixing multiple noise types simultaneously
   - Implement noise strength parameters (mild, moderate, severe)

