# Practical Usage Guide for Noise Types

## Quick Start

### Baseline (No Noise)
```bash
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --batch_size 16 \
  --output_dir data/gen_res/baseline
```

### With Illegal Noise
```bash
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --illegal True \
  --batch_size 16 \
  --output_dir data/gen_res/illegal
```

### With Datatype Noise
```bash
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --datatype True \
  --batch_size 16 \
  --output_dir data/gen_res/datatype
```

### With Counterfactual Noise (NEW)
```bash
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --counterfactual True \
  --batch_size 16 \
  --output_dir data/gen_res/counterfactual
```

### With Semantic Noise (NEW)
```bash
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --semantic True \
  --batch_size 16 \
  --output_dir data/gen_res/semantic
```

---

## Complete Parameter Examples

### Experiment 1: Robustness to Grammatical Errors
```bash
# Compare baseline vs grammatical noise
for noise in False True; do
  python generate_answers_llm_mixed.py \
    --num_retrieved_documents 3 \
    --num_random_documents 0 \
    --illegal $noise \
    --batch_size 32 \
    --llm_id meta-llama/Llama-2-7b-chat-hf \
    --output_dir data/gen_res/robustness
done
```

### Experiment 2: Robustness to Format Distortion
```bash
# Compare baseline vs datatype noise
for noise in False True; do
  python generate_answers_llm_mixed.py \
    --num_retrieved_documents 3 \
    --num_random_documents 0 \
    --datatype $noise \
    --batch_size 32 \
    --llm_id meta-llama/Llama-2-7b-chat-hf \
    --output_dir data/gen_res/format_robustness
done
```

### Experiment 3: Robustness to Factual Errors (NEW)
```bash
# Compare baseline vs counterfactual noise
for noise in False True; do
  python generate_answers_llm_mixed.py \
    --num_retrieved_documents 3 \
    --num_random_documents 0 \
    --counterfactual $noise \
    --batch_size 32 \
    --llm_id meta-llama/Llama-2-7b-chat-hf \
    --output_dir data/gen_res/factual_robustness
done
```

### Experiment 4: Robustness to Topical Distraction (NEW)
```bash
# Compare baseline vs semantic noise
for noise in False True; do
  python generate_answers_llm_mixed.py \
    --num_retrieved_documents 3 \
    --num_random_documents 0 \
    --semantic $noise \
    --batch_size 32 \
    --llm_id meta-llama/Llama-2-7b-chat-hf \
    --output_dir data/gen_res/semantic_robustness
done
```

### Experiment 5: Multi-Model Comparison
```bash
# Test all noise types across multiple models
for model in "meta-llama/Llama-2-7b-chat-hf" "mistralai/Mistral-7B-Instruct-v0.1" "microsoft/phi-2"; do
  for noise_type in "illegal" "datatype" "counterfactual" "semantic"; do
    python generate_answers_llm_mixed.py \
      --num_retrieved_documents 3 \
      --num_random_documents 0 \
      --$noise_type True \
      --batch_size 32 \
      --llm_id $model \
      --use_test True \
      --output_dir data/gen_res/multi_model
  done
done
```

---

## Advanced Configuration

### With Random Documents Mixed
```bash
# Counterfactual + mixed retrieved/random documents
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 2 \
  --num_random_documents 1 \
  --put_retrieved_first True \
  --counterfactual True \
  --batch_size 16 \
  --output_dir data/gen_res/mixed_counterfactual
```

### Without Answer Documents
```bash
# Semantic noise with only answer-free documents
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --get_documents_without_answer True \
  --semantic True \
  --batch_size 16 \
  --output_dir data/gen_res/answerless_semantic
```

### Custom Gold Position
```bash
# Counterfactual noise with gold document at position 0
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --counterfactual True \
  --gold_position 0 \
  --batch_size 16 \
  --output_dir data/gen_res/gold_first_counterfactual
```

### Large Batch Processing
```bash
# Process large dataset with custom save frequency
python generate_answers_llm_mixed.py \
  --num_retrieved_documents 3 \
  --num_random_documents 0 \
  --semantic True \
  --batch_size 64 \
  --save_every 100 \
  --max_new_tokens 20 \
  --output_dir data/gen_res/large_semantic
```

---

## Interpreting Output Files

### Output Directory Structure
```
data/gen_res/
├── counterfactual/
│   ├── Llama-2-7b-chat-hf/
│   │   └── test/
│   │       └── mixed/
│   │           └── contriever/
│   │               └── 3_doc/
│   │                   ├── numdoc3_rand0_retr3_info_all_1.pkl
│   │                   ├── numdoc3_rand0_retr3_info_all_2.pkl
│   │                   └── ...
│   └── ...
└── semantic/
    ├── Llama-2-7b-chat-hf/
    │   └── test/
    │       └── mixed/
    │           └── ...
```

### Pickle File Contents
Each `.pkl` file contains a list of dictionaries with:
```python
{
    "example_id": int,              # Original example ID
    "query": str,                   # Question text
    "prompt": str,                  # Full formatted prompt
    "document_indices": List[int],  # Indices of documents in context
    "gold_document_idx": int,       # Index of answer document
    "prompt_tokens_len": int,       # Token count after encoding
    "generated_answer": str         # LLM's generated answer
}
```

---

## Analysis Examples

### Extract and Analyze Results
```python
import pickle
import json

# Load results
with open('data/gen_res/counterfactual/.../numdoc3_rand0_retr3_info_all_1.pkl', 'rb') as f:
    results = pickle.load(f)

# Analyze
correct = sum(1 for r in results if 'gold' in r and r['generated_answer'] in r['gold_answer'])
print(f"Accuracy: {correct / len(results) * 100:.2f}%")

# Print example
print("Query:", results[0]['query'])
print("Generated:", results[0]['generated_answer'])
```

### Compare Noise Types
```python
import os
import pickle

def load_results(noise_type):
    path = f'data/gen_res/{noise_type}/Llama-2-7b-chat-hf/test/mixed/contriever/3_doc'
    results = []
    for f in os.listdir(path):
        if f.endswith('.pkl'):
            with open(os.path.join(path, f), 'rb') as fp:
                results.extend(pickle.load(fp))
    return results

# Compare
baseline = load_results('baseline')
counterfactual = load_results('counterfactual')
semantic = load_results('semantic')

print(f"Baseline success rate: {len(baseline)}")
print(f"Counterfactual success rate: {len(counterfactual)}")
print(f"Semantic success rate: {len(semantic)}")
```

---

## Troubleshooting

### Issue: "CUDA out of memory"
**Solution**: Reduce batch size
```bash
python generate_answers_llm_mixed.py \
  --batch_size 8 \  # Reduced from 16
  --counterfactual True
```

### Issue: Slow semantic noise processing
**Solution**: This is expected - semantic noise searches corpus for relevant documents
- Consider reducing corpus size or using cached embeddings
- For production, implement embedding-based search using Contriever

### Issue: Counterfactual noise appears empty
**Solution**: Check document length - very short documents may not have enough content
- The function skips documents < 10 tokens
- Verify your corpus has sufficient document length

### Issue: "KeyError" in semantic_noise
**Solution**: Ensure corpus documents have 'contents' or 'text' field
```python
# In utils.py semantic_noise function, adjust field extraction:
doc_text = doc_info.get('contents', '') or doc_info.get('text', '') or str(doc_info)
```

---

## Performance Notes

### Expected Processing Times (per 1000 examples)
- **Baseline**: ~5-10 min
- **Illegal Noise**: ~5-15 min (token shuffling overhead)
- **Datatype Noise**: ~5-15 min (regex replacements)
- **Counterfactual Noise**: ~5-15 min (similar to other types)
- **Semantic Noise**: ~15-30 min (corpus search overhead)

### Memory Usage
- **Baseline**: ~8GB GPU memory (for Llama-2-7b)
- **All Noise Types**: Negligible additional overhead

---

## Next Steps

1. **Run baseline experiments** to establish performance metrics
2. **Compare noise robustness** - test if models maintain accuracy across noise types
3. **Analyze failure modes** - which noise types cause greatest impact?
4. **Optimize semantic search** - consider dense embedding-based retrieval
5. **Extend functionality** - add combined noise experiments

