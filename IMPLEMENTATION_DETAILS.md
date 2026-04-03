# Implementation Details for Noise Types

## Status Check: What Was Already Present vs. What's New

### ✓ ALREADY PRESENT (2 Noise Types)

#### 1. Illegal Sentence Noise (Grammatical Disruption)
**File**: `utils.py` - `garble_text()` function
**Used by**: `GarbledMixedDocumentsDataset` class
**Flag**: `--illegal True`

```python
def garble_text(text, shuffle_ratio=0.6, drop_ratio=0.15, duplicate_ratio=0.1, seed=None):
    # Tokenizes text → drops tokens → duplicates tokens → shuffles
    # Results in grammatically incorrect but token-preserving text
```

**Example**:
```
Original: "The European Union was established in 1993."
Garbled:  "Union The 1993 was established in European the"
```

---

#### 2. Datatype Noise (Format Corruption)
**File**: `utils.py` - `datatype_noise()` function
**Used by**: `DatatypeNoiseMixedDataset` class
**Flag**: `--datatype True`

```python
def datatype_noise(text, seed=None):
    # 4 strategies:
    # 1. Numbers → <NUM:value> format
    # 2. Dates → shuffled format (DD/YYYY/MM)
    # 3. Lists → field_i:value format
    # 4. Sentences → ROW_i :: text format
```

**Example**:
```
Original: "The treaty was signed on 1993-12-25."
Modified: "The treaty was signed on 25/1993/12."
          "The treaty was signed on <NUM:1993>-<NUM:12>-<NUM:25>."
```

---

### ✅ NEW IMPLEMENTATIONS (2 Noise Types)

#### 3. Counterfactual Noise (Factual Incorrectness) - NEW
**File**: `utils.py` - `counterfactual_noise()` function
**Used by**: `CounterfactualNoiseMixedDataset` class in `prompt_dataset.py`
**Flag**: `--counterfactual True`

```python
def counterfactual_noise(text, seed=None):
    # 4 strategies:
    # 1. Invert numbers (×10, ÷10, or ±random)
    # 2. Shift dates by 1-30 days
    # 3. Negate statements with "NOT:"
    # 4. Flip comparatives (more↔less, higher↔lower)
```

**Example 1 - Number Inversion**:
```
Original: "The project took 5 years and cost 2 million dollars."
Modified: "The project took 50 years and cost 200 million dollars."
```

**Example 2 - Date Shifting**:
```
Original: "The treaty was signed on 1993-12-25."
Modified: "The treaty was signed on 1994-01-10."  (shifted by 16 days)
```

**Example 3 - Statement Negation**:
```
Original: "The market grew significantly last year."
Modified: "NOT: The market grew significantly last year."
```

**Example 4 - Comparative Flipping**:
```
Original: "The new system showed higher performance."
Modified: "The new system showed lower performance."
```

---

#### 4. Semantic Noise (Topically Related but Irrelevant) - NEW
**File**: `utils.py` - `semantic_noise()` function
**Used by**: `SemanticNoiseMixedDataset` class in `prompt_dataset.py`
**Flag**: `--semantic True`

```python
def semantic_noise(document_text, retrieved_indices, random_indices, corpus, answers, 
                   full_to_subset_idx_map=None, seed=None):
    # 5-step process:
    # 1. Extract keywords from main document (len > 4 chars)
    # 2. Find documents with keyword overlap
    # 3. Filter out docs containing any answer
    # 4. Select best match (70% top-1, 30% random from top-3)
    # 5. Append selected document to context
```

**Algorithm Steps**:
1. **Extract Keywords**: Find words > 4 chars, exclude common words (that, this, which, etc.)
2. **Find Candidates**: Search corpus for docs with keyword overlap
3. **Filter Answers**: Remove any document containing answer terms
4. **Rank by Overlap**: Sort by number of keyword matches
5. **Select & Append**: Choose with probability-weighted selection

**Example**:
```
Original Main Doc: "Machine learning revolutionized data analysis in healthcare systems."
Keywords Found: [Machine, learning, revolutionized, data, analysis, healthcare, systems]

Found Relevant Docs:
- Doc #42: "Healthcare systems require robust data processing." (5 keyword matches)
- Doc #156: "Data analysis techniques for machine vision." (4 keyword matches)
- Doc #289: "Learning algorithms for real-time systems." (3 keyword matches)

Selected: Doc #42 (70% chance as top choice)
Appended Context: "[Original doc]\n[Doc #42]"
```

---

## Code Structure

### Core Function Signature Changes

#### `prompt_dataset.py` Imports
```python
# BEFORE
from utils import garble_text, datatype_noise

# AFTER  
from utils import garble_text, datatype_noise, counterfactual_noise, semantic_noise
```

#### `generate_answers_llm_mixed.py` - New Arguments
```python
parser.add_argument('--counterfactual', type=str2bool, help='Add counterfactual noise', default=False)
parser.add_argument('--semantic', type=str2bool, help='Add semantic noise', default=False)
```

#### Dataset Class Instantiation Flow
```python
if args.datatype:
    prompt_ds = DatatypeNoiseMixedDataset(...)
elif args.illegal:
    prompt_ds = GarbledMixedDocumentsDataset(...)
elif args.counterfactual:       # NEW
    prompt_ds = CounterfactualNoiseMixedDataset(...)
elif args.semantic:              # NEW
    prompt_ds = SemanticNoiseMixedDataset(...)
else:
    prompt_ds = MixedDocumentsDataset(...)
```

---

## Key Differences Between Noise Types

| Aspect | Illegal | Datatype | Counterfactual | Semantic |
|--------|---------|----------|---|---|
| **Noise Mechanism** | Token shuffling/dropping | Format conversion | Factual modification | Document appending |
| **Readability** | Poor | Medium | Good | Good |
| **Surface-level Impact** | High | High | Low | None |
| **Semantic Integrity** | Broken | Broken | Maintained | High |
| **Factual Correctness** | No | Questionable | No | N/A |
| **Answer Discoverability** | Difficult (corrupted text) | Difficult (format) | Difficult (wrong facts) | Possible (not in appended) |
| **Implementation Complexity** | Low | Medium | Medium | High |

---

## Testing Recommendations

### 1. Unit Tests for Functions

```bash
# Test counterfactual_noise
python -c "
from utils import counterfactual_noise
text = 'The project took 5 years and happened on 2023-06-15.'
print(counterfactual_noise(text, seed=42))
"

# Test semantic_noise
python -c "
from utils import semantic_noise
# Would need corpus and other params
"
```

### 2. Integration Tests

```bash
# Test with counterfactual flag
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --counterfactual True \
  --batch_size 2

# Test with semantic flag
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --semantic True \
  --batch_size 2
```

### 3. Output Verification

Check the generated results to verify:
- Counterfactual: Documents have different numbers/dates/statements
- Semantic: Additional relevant documents are appended to contexts

---

## Parameter Tuning Options

### Counterfactual Noise
All parameters are currently hardcoded but can be configurable:
- `drop_ratio`, `duplicate_ratio`, `shuffle_ratio` for illegal noise
- Date shift range (-30 to +30 days)
- Negation probability (currently 40% chance to apply negation)
- Number inversion operations (multiply/divide by 5, 10, 100)

### Semantic Noise
- Keyword extraction threshold (currently > 4 chars)
- Common words filter (customizable stopword list)
- Selection probabilities (70/30 split)
- Overlap threshold (currently > 0 matches)

---

## Known Limitations & Future Improvements

### Current Limitations
1. **Semantic Noise**: Uses simple keyword overlap; could benefit from embedding-based similarity
2. **Counterfactual Noise**: Doesn't use NER for entity-level modifications
3. **No Combined Noise**: Can't mix multiple noise types in one run
4. **No Noise Intensity Levels**: All noise is at fixed intensity

### Suggested Enhancements
1. Add embedding models (Contriever, SBERT) for semantic similarity
2. Integrate Named Entity Recognition for smarter counterfactual generation
3. Support multi-noise combinations
4. Add noise intensity parameters (mild/moderate/severe)
5. Add logging/metrics for noise statistics

