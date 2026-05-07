"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import numpy as np
import pandas as pd
import spacy
from sklearn.metrics.pairwise import cosine_similarity


def load_and_preprocess(filepath):
    """Load the climate articles dataset and prepare texts for processing.

    Args:
        filepath: Path to the CSV file (e.g., 'data/climate_articles.csv').

    Returns:
        pandas DataFrame with at least columns: 'text'.
    """
    try:
        df = pd.read_csv(filepath)
        # Drop rows where text is missing
        df = df.dropna(subset=['text'])
        
        # Robust language filtering
        if 'language' in df.columns:
            # Normalize to lowercase and strip whitespace to match 'english'
            df = df[df['language'].astype(str).str.lower().str.strip() == 'english'].reset_index(drop=True)
        
        # Clean text
        df['text'] = df['text'].str.strip()
        
        # Fallback safety: If filter was too strict, reload without it to avoid empty list errors
        if len(df) == 0:
            print("Warning: Language filter returned 0 results. Loading original CSV without filter.")
            df = pd.read_csv(filepath).dropna(subset=['text'])
            
        return df
    except FileNotFoundError:
        print(f"Error: The file {filepath} was not found.")
        return None


def run_ner(texts):
    """Run named entity recognition on a list of texts using spaCy.

    Args:
        texts: List of strings to process.

    Returns:
        pandas DataFrame with columns: 'text_index', 'entity_text',
        'entity_label'. Each row is one extracted entity.
    """
    nlp = spacy.load("en_core_web_sm")
    entity_data = []

    # Using nlp.pipe for better performance on large batches
    for idx, doc in enumerate(nlp.pipe(texts, disable=["tagger", "parser", "attribute_ruler", "lemmatizer"])):
        for ent in doc.ents:
            entity_data.append({
                "text_index": idx,
                "entity_text": ent.text,
                "entity_label": ent.label_
            })
    
    return pd.DataFrame(entity_data)


def compute_embeddings(texts, tokenizer, model):
    """Compute DistilBERT embeddings for a list of texts.

    Tokenize each text, pass through the model, and mean-pool the
    last hidden state to produce a single vector per text.

    Args:
        texts: List of strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.

    Returns:
        numpy array of shape (n_texts, 768).
    """
    import torch
    
    # Tokenize input
    inputs = tokenizer(
        texts, 
        padding=True, 
        truncation=True, 
        return_tensors="pt", 
        max_length=512
    )
    
    # Forward pass
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Perform Mean Pooling
    last_hidden_state = outputs.last_hidden_state
    attention_mask = inputs['attention_mask']
    
    # Expand mask for multiplication
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, 1)
    sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
    
    mean_pooled = sum_embeddings / sum_mask
    return mean_pooled.cpu().numpy()


def semantic_search(query_emb, corpus_embeddings, corpus_texts, top_k=5):
    """Find the top-k most similar texts to the query using cosine similarity.

    Args:
        query_emb: numpy array of shape (768,) — the query embedding.
        corpus_embeddings: numpy array of shape (n, 768) — corpus embeddings.
        corpus_texts: List of strings — the original texts.
        top_k: Number of results to return.

    Returns:
        List of (text, similarity_score) tuples, sorted by similarity descending.
    """
    if query_emb.ndim == 1:
        query_emb = query_emb.reshape(1, -1)
    
    # Compute similarities using sklearn
    similarities = cosine_similarity(query_emb, corpus_embeddings).flatten()
    
    # Rank indices by score
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    return [(corpus_texts[i], similarities[i]) for i in top_indices]


def enrich_with_entities(search_results, entity_df, corpus_texts):
    """Enrich semantic search results with NER entities.

    Args:
        search_results: List of (text, score) tuples.
        entity_df: DataFrame from run_ner.
        corpus_texts: Original list of texts.

    Returns:
        List of dictionaries with keys: 'text', 'similarity', 'entities'.
    """
    enriched_results = []
    
    for text, score in search_results:
        try:
            text_index = corpus_texts.index(text)
            relevant_ents = entity_df[entity_df['text_index'] == text_index]
            
            entities_list = [
                {'text': row['entity_text'], 'label': row['entity_label']} 
                for _, row in relevant_ents.iterrows()
            ]
            
            enriched_results.append({
                'text': text,
                'similarity': float(score),
                'entities': entities_list
            })
        except ValueError:
            continue
            
    return enriched_results


def demonstrate_pipeline(corpus_df, entity_df, embeddings, queries,
                         tokenizer, model):
    """Run the full pipeline orchestration."""
    results_map = {}
    corpus_texts = corpus_df["text"].tolist()
    
    for query_str in queries:
        # 1. Embed query
        query_emb = compute_embeddings([query_str], tokenizer, model)[0]
        
        # 2. Search
        search_results = semantic_search(query_emb, embeddings, corpus_texts)
        
        # 3. Enrich
        enriched = enrich_with_entities(search_results, entity_df, corpus_texts)
        results_map[query_str] = enriched
        
    return results_map


if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    # 1. Data Loading
    df = load_and_preprocess("data/climate_articles.csv")
    
    if df is not None and len(df) > 0:
        texts = df["text"].tolist()
        print(f"Loaded {len(texts)} texts.")

        # 2. NER Processing
        print("Extracting entities (NER)...")
        entities = run_ner(texts)
        print(f"Extracted {len(entities)} entities.")

        # 3. Model Setup & Embedding
        print("Loading DistilBERT and vectorizing corpus...")
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModel.from_pretrained("distilbert-base-uncased")
        model.eval()
        
        embs = compute_embeddings(texts, tokenizer, model)
        print(f"Embedding matrix shape: {embs.shape}")

        # 4. Process Queries
        try:
            with open("data/example_queries.txt") as f:
                queries = [line.strip() for line in f if line.strip()]
        except FileNotFoundError:
            queries = ["climate policy in europe"]

        # 5. Execution
        print("\nRunning Semantic Pipeline...")
        results = demonstrate_pipeline(
            df, entities, embs, queries, tokenizer, model
        )
        
        # 6. Display Results
        for q, enriched in results.items():
            print(f"\n" + "="*50)
            print(f"QUERY: {q}")
            print("="*50)
            for i, r in enumerate(enriched[:3]):
                print(f"\n[{i+1}] Similarity: {r['similarity']:.4f}")
                print(f"Text: {r['text'][:140]}...")
                # Unique entity types for summary
                labels = {e['label'] for e in r['entities']}
                print(f"Entity Types Found: {', '.join(labels) if labels else 'None'}")
    else:
        print("Failed to load data. Please check data/climate_articles.csv.")