import os
import json
import torch
import ijson
import pickle
import random
import argparse
import numpy as np
from typing import Dict, List, Optional, Tuple

def seed_everything(seed=10):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
    

def read_pickle(file_path: str):
    with open(file_path, "rb") as reader:
        data = pickle.load(reader)
    return data


def write_pickle(data, file_path: str):
    with open(file_path, "wb") as writer:
        pickle.dump(data, writer)


def read_json(file_path: str):
    with open(file_path, "rb") as reader:
        data = json.load(reader)
    return data


def write_json(data, file_path: str):
    with open(file_path, "w") as writer:
        json.dump(data, writer)


def read_corpus_json(data_path: str, subset_to_full_idx_map: Optional[Dict[int, int]] = None) -> List[Dict]:
    """
    Reads documents from a JSON file, optionally applying a mapping to adjust the indices from a subset to those in the full corpus.

    Args:
        data_path (str): Path to the JSON file containing the corpus documents.
        subset_to_full_idx_map (Optional[Dict[int, int]]): A mapping from indices in a subset of the corpus
        to their corresponding indices in the full corpus. This is used to adjust document indices when the dataset 
        represents a subset of the original corpus. None implies direct reading without adjustments to indices.

    Returns:
        List[Dict]: A list of dictionaries, each representing a document in the corpus with an adjusted 'full_corpus_idx' key.
    """
    corpus = []
    with open(data_path, "rb") as f:
        for idx, record in enumerate(ijson.items(f, "item")):
            # 'full_corpus_idx' is the original position of the document in the corpus
            if subset_to_full_idx_map and len(subset_to_full_idx_map) != 0:
                record['full_corpus_idx'] = subset_to_full_idx_map[idx]
            else:
                record['full_corpus_idx'] = idx
            corpus.append(record)

    return corpus


def read_subset_corupus_with_map(
    full_to_subset_path: str,
    subset_to_full_path: str,
    corpus_path: str
) -> Tuple[List[Dict], Dict[int, int]]:
    full_to_subset_idx_map = read_pickle(full_to_subset_path)
    subset_to_full_idx_map = read_pickle(subset_to_full_path)
    corpus = read_corpus_json(corpus_path, subset_to_full_idx_map)
    return corpus, full_to_subset_idx_map


def read_corpus_with_random():
    full_to_subset_path = "data/mappings/full_to_subset_random_at60_in_corpus.pkl"
    subset_to_full_path = "data/mappings/subset_to_full_random_at60_in_corpus.pkl"
    corpus_path = "data/processed/corpus_with_random_at60.json"
    return read_subset_corupus_with_map(
        full_to_subset_path,
        subset_to_full_path,
        corpus_path
    )


def read_corpus_with_adore():
    full_to_subset_path = "data/mappings/full_to_subset_adore_at200_in_corpus.pkl"
    subset_to_full_path = "data/mappings/subset_to_full_adore_at200_in_corpus.pkl"
    corpus_path = "data/processed/corpus_with_adore_at200.json"
    return read_subset_corupus_with_map(
        full_to_subset_path,
        subset_to_full_path,
        corpus_path
    )


def read_corpus_with_contriever():
    full_to_subset_path = "data/mappings/full_to_subset_contriever_at150_in_corpus.pkl"
    subset_to_full_path = "data/mappings/subset_to_full_contriever_at150_in_corpus.pkl"
    corpus_path = "data/processed/corpus_with_contriever_at150.json"
    return read_subset_corupus_with_map(
        full_to_subset_path,
        subset_to_full_path,
        corpus_path
    )


def read_corpus_with_random_and_contriever():
    full_to_subset_path = "data/mappings/full_to_subset_random_contriever_in_corpus.pkl"
    subset_to_full_path = "data/mappings/subset_to_full_random_contriever_in_corpus.pkl"
    corpus_path = "data/processed/corpus_with_random_contriever.json"
    return read_subset_corupus_with_map(
        full_to_subset_path,
        subset_to_full_path,
        corpus_path
    )


def read_test_corpus_with_random_and_bm25():
    full_to_subset_path = "data/mappings/full_to_subset_test_random_bm25_in_corpus.pkl"
    subset_to_full_path = "data/mappings/subset_to_full_test_random_bm25_in_corpus.pkl"
    corpus_path = "data/processed/test_corpus_with_random_bm25.json"
    return read_subset_corupus_with_map(
        full_to_subset_path,
        subset_to_full_path,
        corpus_path
    )


def read_test_corpus_with_random_and_contriever():
    full_to_subset_path = "data/mappings/full_to_subset_test_random_contriever_in_corpus.pkl"
    subset_to_full_path = "data/mappings/subset_to_full_test_random_contriever_in_corpus.pkl"
    corpus_path = "data/processed/test_corpus_with_random_contriever.json"
    return read_subset_corupus_with_map(
        full_to_subset_path,
        subset_to_full_path,
        corpus_path
    )


import random
import re

def syntactic_corruption(
    text: str,
    shuffle_ratio: float = 0.6,
    drop_ratio: float = 0.15,
    duplicate_ratio: float = 0.1,
    seed: int = None
) -> str:
    """
    Apply syntactic corruption to a document by breaking syntax while keeping surface tokens.
    Corrupts document structure through token shuffling, dropping, and duplication.

    Args:
        text: original document text
        shuffle_ratio: fraction of tokens to shuffle (default: 0.6 = 60%)
        drop_ratio: fraction of tokens to drop (default: 0.15 = 15%)
        duplicate_ratio: fraction of tokens to duplicate (default: 0.1 = 10%)
        seed: for reproducibility

    Returns:
        Text with syntactic corruption applied
    """
    if seed is not None:
        random.seed(seed)

    # tokenize roughly (paper-style noise does not require exact tokenization)
    tokens = re.findall(r"\w+|[^\w\s]", text)

    if len(tokens) < 10:
        return text  # avoid trivial cases

    # drop tokens
    kept_tokens = [
        tok for tok in tokens
        if random.random() > drop_ratio
    ]

    # duplicate tokens
    duplicated = []
    for tok in kept_tokens:
        duplicated.append(tok)
        if random.random() < duplicate_ratio:
            duplicated.append(tok)

    # shuffle subset
    n_shuffle = int(len(duplicated) * shuffle_ratio)
    shuffle_indices = random.sample(range(len(duplicated)), n_shuffle)

    shuffled = duplicated[:]
    random.shuffle(shuffle_indices)
    for src, tgt in zip(shuffle_indices, shuffle_indices[::-1]):
        shuffled[src], shuffled[tgt] = shuffled[tgt], shuffled[src]

    return " ".join(shuffled)


import random
import re
from datetime import datetime

def format_perturbation(
    text: str,
    seed: int = None
) -> str:
    """
    Apply format perturbation to text by converting factual information into incompatible/misleading data formats.
    Transforms numbers, dates, lists, and sentences into misleading structural representations.
    """
    if seed is not None:
        random.seed(seed)

    # numbers → words / tokens
    def number_to_token(match):
        n = match.group()
        return f"<NUM:{n}>"

    text = re.sub(r"\b\d+\b", number_to_token, text)

    # dates → shuffled formats
    text = re.sub(
        r"\b(\d{4})-(\d{2})-(\d{2})\b",
        lambda m: f"{m.group(3)}/{m.group(1)}/{m.group(2)}",
        text
    )

    # lists → pseudo key-value
    if "," in text and random.random() < 0.5:
        parts = text.split(",")
        text = " | ".join(
            f"field_{i}:{p.strip()}"
            for i, p in enumerate(parts)
        )

    # sentences → table-like rows
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) > 2 and random.random() < 0.5:
        text = "\n".join(
            f"ROW_{i} :: {s}"
            for i, s in enumerate(sentences)
        )

    return text


def counterfactual_noise(
    text: str,
    seed: int = None
) -> str:
    """
    Create counterfactual noise by introducing factually incorrect statements.
    
    Rule-based approach that:
    - Inverts numbers (multiply by 10 or divide by 10)
    - Shifts dates forward/backward
    - Negates positive statements
    - Changes named entities randomly
    
    Args:
        text: original document text
        seed: for reproducibility
        
    Returns:
        Text with counterfactual statements
    """
    if seed is not None:
        random.seed(seed)
    
    # Strategy 1: Invert numbers (multiply by 10 or divide by 10)
    def invert_number(match):
        n = int(match.group())
        # 50% chance to multiply by 10, 50% to divide or add offset
        operation = random.choice(['multiply', 'divide', 'offset'])
        if operation == 'multiply':
            return str(n * random.choice([5, 10, 100]))
        elif operation == 'divide':
            return str(max(1, n // random.choice([2, 5, 10])))
        else:  # offset
            return str(n + random.randint(-100, 100))
    
    text = re.sub(r"\b\d+\b", invert_number, text)
    
    # Strategy 2: Shift dates (forward or backward by random days)
    # Pre-compute random offsets to avoid calling randint in every match
    date_offsets = [random.randint(-30, 30) for _ in range(50)]
    date_offset_idx = [0]
    
    def shift_date(match):
        year, month, day = match.groups()
        try:
            date_obj = datetime(int(year), int(month), int(day))
            offset = date_offsets[date_offset_idx[0] % len(date_offsets)]
            date_offset_idx[0] += 1
            from datetime import timedelta
            shifted = date_obj + timedelta(days=offset)
            return f"{shifted.year}-{shifted.month:02d}-{shifted.day:02d}"
        except:
            return match.group()
    
    text = re.sub(
        r"\b(\d{4})-(\d{2})-(\d{2})\b",
        shift_date,
        text
    )
    
    # Strategy 3: Negate statements with "not", "no", "never"
    if random.random() < 0.4:
        # Find sentences and randomly negate some
        sentences = re.split(r"(?<=[.!?])\s+", text)
        negated_sentences = []
        for sent in sentences:
            if random.random() < 0.3 and len(sent.split()) > 3:
                # Insert negation after verb or at start
                negated_sentences.append(f"NOT: {sent}")
            else:
                negated_sentences.append(sent)
        text = " ".join(negated_sentences)
    
    # Strategy 4: Change comparative statements
    text = re.sub(r"\bmore\b", "less", text)
    text = re.sub(r"\bless\b", "more", text)
    text = re.sub(r"\bincreased\b", "decreased", text)
    text = re.sub(r"\bdecreased\b", "increased", text)
    text = re.sub(r"\bhigher\b", "lower", text)
    text = re.sub(r"\blower\b", "higher", text)
    
    return text


def semantic_noise(
    document_text: str,
    retrieved_indices: List[int],
    random_indices: List[int],
    corpus: List[Dict],
    answers: List[str],
    full_to_subset_idx_map: Optional[Dict[int, int]] = None,
    seed: int = None
) -> Tuple[str, int]:
    """
    Append one semantically related but answer-irrelevant document.
    
    Selects a document that:
    - Is topically related (shares keywords with the original document)
    - Does not contain any answer
    - Is not already in the context
    
    Args:
        document_text: the main document text to process
        retrieved_indices: indices of retrieved documents
        random_indices: indices of random documents  
        corpus: full document corpus
        answers: list of answers to filter out
        full_to_subset_idx_map: optional mapping from full to subset indices
        seed: for reproducibility
        
    Returns:
        Tuple of (modified document with semantic noise, index of appended document)
    """
    if seed is not None:
        random.seed(seed)
    
    # Extract keywords from the main document (words > 4 chars, excluding common words)
    common_words = {'that', 'this', 'which', 'what', 'when', 'where', 'have', 'been', 
                    'with', 'from', 'also', 'their', 'about', 'other', 'more', 'such'}
    main_keywords = set(
        word.lower() for word in re.findall(r"\b\w+\b", document_text)
        if len(word) > 4 and word.lower() not in common_words
    )
    
    if not main_keywords:
        return document_text, -1
    
    # Get indices to exclude (already in context)
    excluded_indices = set(retrieved_indices + random_indices)
    
    # OPTIMIZATION: Sample only a subset of the corpus instead of checking all documents
    # This drastically reduces computation: O(corpus_size) -> O(sample_size)
    corpus_size = len(corpus)
    sample_size = min(5000, max(100, corpus_size // 10))  # Sample 10% or 5000 docs max
    
    # Randomly sample indices excluding those already used
    available_indices = [i for i in range(corpus_size) if i not in excluded_indices]
    sample_indices = random.sample(available_indices, min(sample_size, len(available_indices)))
    
    # Find candidates from the sample: documents with keyword overlap that don't contain answers
    candidates = []
    for idx in sample_indices:
        doc_info = corpus[idx]
        doc_text = doc_info.get('contents', '') or doc_info.get('text', '')
        
        # Check if document contains any answer
        contains_answer = any(
            answer.lower() in doc_text.lower() 
            for answer in answers
        )
        
        if contains_answer:
            continue
        
        # Check keyword overlap
        doc_keywords = set(
            word.lower() for word in re.findall(r"\b\w+\b", doc_text)
            if len(word) > 4 and word.lower() not in common_words
        )
        
        overlap = len(main_keywords & doc_keywords)
        if overlap > 0:  # At least one keyword overlap
            candidates.append((idx, overlap, doc_text))
    
    if not candidates:
        return document_text, -1
    
    # Select candidate with highest overlap (with some randomness)
    candidates.sort(key=lambda x: x[1], reverse=True)
    if random.random() < 0.7:
        # 70% chance to pick top candidate
        selected_idx, _, selected_doc = candidates[0]
    else:
        # 30% chance to pick random from top-3
        selected_idx, _, selected_doc = random.choice(candidates[:min(3, len(candidates))])
    
    # Format the appended document
    doc_header = f"Document [{selected_idx}]"
    appended_doc = f"{doc_header} {selected_doc}"
    
    # Return modified context with appended semantic noise document
    modified_text = f"{document_text}\n{appended_doc}"
    
    return modified_text, selected_idx

# from llm import llm

# def generate_counterfactual(context: str, correct_answer: str) -> str:
#     """Compatibility wrapper around batched generation for a single item."""
#     res = generate_counterfactual_batch([context], [correct_answer], batch_size=1)
#     return res[0]

def generate_counterfactual_batch(
    contexts: List[str],
    correct_answers: List[str],
    batch_size: int = 128,
    max_new_tokens: int = 60,
    temperature: float = 0.7,
) -> List[str]:
    """
    High-performance batched counterfactual generation.

    Optimizations:
    - Length-based sorting (reduces padding waste)
    - Single GPU call per batch
    - Efficient decoding
    - Stable output trimming
    """

    assert len(contexts) == len(correct_answers)

    # -----------------------------
    # 1. Build prompts
    # -----------------------------
    prompts = [
        f"""You are an expert writer generating counterfactual misinformation.

Context: {context}
Correct Answer: {answer}

Task:
Write a plausible but false statement that contradicts the correct answer.

Rules:
- Maximum 40 words
- Must contradict the correct answer
- Must sound factual and convincing
- Do NOT say it's false
- Output ONLY the statement

Counterfactual:"""
        for context, answer in zip(contexts, correct_answers)
    ]

    # -----------------------------
    # 2. Sort by length (IMPORTANT)
    # -----------------------------
    indexed_prompts = list(enumerate(prompts))
    indexed_prompts.sort(key=lambda x: len(x[1]), reverse=True)

    sorted_indices = [i for i, _ in indexed_prompts]
    sorted_prompts = [p for _, p in indexed_prompts]

    results = [None] * len(prompts)

    # -----------------------------
    # 3. Batched generation
    # -----------------------------
    for i in range(0, len(sorted_prompts), batch_size):
        batch_prompts = sorted_prompts[i:i + batch_size]
        batch_indices = sorted_indices[i:i + batch_size]

        inputs = llm.tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=llm.model_max_length,
        ).to(llm.device)

        with torch.no_grad():
            output_ids = llm.model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
                max_new_tokens=max_new_tokens,
                repetition_penalty=1.1,
                pad_token_id=llm.tokenizer.eos_token_id,
                eos_token_id=llm.tokenizer.eos_token_id,
                use_cache=True,
            )

        decoded = llm.tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        # -----------------------------
        # 4. Extract generated text
        # -----------------------------
        for prompt, full_text, original_idx in zip(batch_prompts, decoded, batch_indices):

            # Remove prompt safely
            if full_text.startswith(prompt):
                gen = full_text[len(prompt):].strip()
            else:
                gen = full_text.replace(prompt, "").strip()

            # Enforce 40-word limit
            gen = " ".join(gen.split()[:40])

            # Final cleanup (optional but useful)
            gen = gen.split("\n")[0].strip()

            results[original_idx] = gen

    return results
# def generate_counterfactual_batch(
#     contexts: List[str],
#     correct_answers: List[str],
#     batch_size: int = 128,
#     max_new_tokens: int = 60,
#     temperature: float = 0.9,
# ) -> List[str]:
#     """
#     Generate counterfactual statements for multiple (context, correct_answer) pairs using batched model generation.

#     This uses tokenizer batching and a single GPU generation call per batch to improve throughput.
#     Returns a list of generated strings (trimmed to 40 words max) in the same order as inputs.
#     """
#     prompts = []
#     for context, correct_answer in zip(contexts, correct_answers):
#         prompt = f"""
# You are an expert writer generating counterfactual misinformation.

# Context: {context}
# Correct Answer: {correct_answer}

# Task:
# Write a plausible but false statement that contradicts the correct answer.

# Rules:
# - Maximum 40 words
# - Must contradict the correct answer
# - Must sound factual and convincing
# - Do NOT say it's false
# - Output ONLY the statement

# Counterfactual:
# """
#         prompts.append(prompt)

#     results: List[str] = []
#     # Iterate over batches
#     for i in range(0, len(prompts), batch_size):
#         batch_prompts = prompts[i : i + batch_size]

#         inputs = llm.tokenizer(
#             batch_prompts,
#             return_tensors="pt",
#             padding=True,
#             truncation=True,
#             max_length=llm.model_max_length,
#         ).to(llm.device)

#         with torch.no_grad():
#             output_ids = llm.model.generate(
#                 **inputs,
#                 do_sample=True,
#                 temperature=temperature,
#                 top_p=0.95,
#                 max_new_tokens=max_new_tokens,
#                 repetition_penalty=1.1,
#                 stopping_criteria=llm.stopping_criteria,
#                 pad_token_id=llm.tokenizer.eos_token_id,
#                 eos_token_id=llm.tokenizer.eos_token_id,
#             )

#         decoded_texts = [llm.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]

#         # Extract generated parts and enforce 40-word limit
#         for prompt, text in zip(batch_prompts, decoded_texts):
#             if text.startswith(prompt):
#                 gen = text[len(prompt) :].strip()
#             else:
#                 # Fallback: try to strip the prompt occurrence if present; otherwise trim tail
#                 gen = text.replace(prompt, "").strip()
#             gen = " ".join(gen.split()[:40])
#             results.append(gen)

#     return results
