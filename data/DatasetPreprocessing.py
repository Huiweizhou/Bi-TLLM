import json
import os
import random
from collections import defaultdict
from tqdm import tqdm
import numpy as np

typenum = 1
TYPE = ["Immunotherapy", "Neurology", "Virology"][typenum - 1]
ROOT_DIR = "data/"
GRAPH_DIR = ROOT_DIR + TYPE + "/graph/"
NEGATIVE_DIR = ROOT_DIR + TYPE + "/negative/"
DATA_DIR = ROOT_DIR + TYPE + "/entity/"
OUTPUT_DIR = ROOT_DIR + TYPE + "/graph_w_text/"
RANDOM_DIR = ROOT_DIR + TYPE + "/random/"
CACHE_DIR = ROOT_DIR + TYPE + "/cache/"

EDGELIST_PREFIX = "KWgraph_all_keys_"
EDGELIST_SUFFIX = ".edgelist"
ENTITY_FILE = "entitylist.json"
TIMESTAMPS_CACHE_FILE = "pair_first_seen_cache.json"

ALL_YEARS_RANGE = range(1944, 2024 + 1)
MAX_NEIGHBORS = 512
RANDOM_NUM = 5000

def get_canonical_pair(e1, e2):
    return tuple(sorted((e1, e2)))

def parse_positive_edgelist_line(line):
    parts = line.strip().split("\t")
    if len(parts) == 4:
        return parts[0], parts[1]
    print("Format error")
    return None, None

def parse_negative_edgelist_line(line):
    parts = line.strip().split('\t')
    if len(parts) == 2:
        return parts[0], parts[1]
    print("Format error")
    return None, None

def create_pair_first_seen_map(all_years, force_rebuild=False):
    if os.path.exists(CACHE_DIR + TIMESTAMPS_CACHE_FILE) and not force_rebuild:
        print(f"Loading cached entity pair first seen year file: {CACHE_DIR + TIMESTAMPS_CACHE_FILE}")
        with open(CACHE_DIR + TIMESTAMPS_CACHE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)

    print("Cache file not found or forced to rebuild. Creating year mapping based on positive graph...")
    pair_timestamps = {}
    for year in tqdm(all_years, desc="Scanning positive Edgelist files"):
        filepath = os.path.join(GRAPH_DIR, f"{EDGELIST_PREFIX}{year}{EDGELIST_SUFFIX}")
        if not os.path.exists(filepath):
            continue
        
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                e1, e2 = parse_positive_edgelist_line(line)
                if e1 and e2:
                    pair_key = "|".join(get_canonical_pair(e1, e2))
                    if pair_key not in pair_timestamps:
                        pair_timestamps[pair_key] = year
    
    print(f"Caching year mapping to file: {CACHE_DIR + TIMESTAMPS_CACHE_FILE}")
    with open(CACHE_DIR + TIMESTAMPS_CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump(pair_timestamps, f, indent=4)
        
    return pair_timestamps

def build_adjacency_list(year):
    graph = defaultdict(set)
    filepath = os.path.join(GRAPH_DIR, f"{EDGELIST_PREFIX}{year}{EDGELIST_SUFFIX}")
    print(f"Building adjacency list for year {year} (based on positive graph)...")
    if not os.path.exists(filepath):
        print(f"Warning: File {filepath} not found, returning an empty graph.")
        return graph

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc=f"Reading {os.path.basename(filepath)}"):
            e1, e2 = parse_positive_edgelist_line(line)
            if e1 and e2:
                graph[e1].add(e2)
                graph[e2].add(e1)
    return graph

def generate_description(entity_id, current_year, cutoff_year, entity_data):
    if entity_id not in entity_data:
        print("\033[31mEntity does not exist\033[0m")
        return ""
    
    valid_mentions = [
        mention for mention in entity_data.get(entity_id, [])
        if 'time' in mention and int(mention['time']) < cutoff_year
    ]
    
    if valid_mentions:
        num_to_select = min(3, len(valid_mentions))
        if len(valid_mentions) <= 3:
            selected_mentions = valid_mentions
        else:
            weights = [1.0 / (cutoff_year - int(m['time']) + 1) for m in valid_mentions]
            probs = np.array(weights) / sum(weights)
            selected_indices = np.random.choice(len(valid_mentions), size=num_to_select, replace=False, p=probs)
            selected_mentions = [valid_mentions[i] for i in selected_indices]
        
        if not selected_mentions:
            print("\033[31mRandom sampling error\033[0m")
            return ""

        chosen_name = random.choice(selected_mentions).get("entity_name", entity_id)
        texts = [m.get("text", "") for m in selected_mentions]
        description = chosen_name + ". " + " ".join(texts)
        return description.replace("\n", " ").strip()

    else:
        fallback_mentions = [
            mention for mention in entity_data.get(entity_id, [])
            if 'time' in mention and int(mention['time']) <= current_year
        ]
        
        if not fallback_mentions:
            print(entity_id)
            print(cutoff_year)
            print("\033[31mFallback strategy sampling error\033[0m")
            return ""

        selected_mention = random.choice(fallback_mentions)
        
        chosen_name = selected_mention.get("entity_name", entity_id)
        description = chosen_name + ". "
        return description.replace("\n", " ").strip()

def generate_neighbors(e1, e2, prev_year_graph, pair_timestamps, prev_year):
    neighbors1 = prev_year_graph.get(e1, set()).copy()
    neighbors2 = prev_year_graph.get(e2, set()).copy()

    common_neighbors = list(neighbors1.intersection(neighbors2))
    unique_neighbors1 = list(neighbors1 - neighbors2)
    unique_neighbors2 = list(neighbors2 - neighbors1)
    
    if len(common_neighbors) > MAX_NEIGHBORS:
        random.shuffle(common_neighbors)
        final_common = common_neighbors[:MAX_NEIGHBORS]
        return final_common, list(final_common)
        
    final_neighbors1, final_neighbors2 = list(common_neighbors), list(common_neighbors)
    
    space1 = MAX_NEIGHBORS - len(final_neighbors1)
    if space1 > 0 and unique_neighbors1:
        weights1 = [1.0 / (prev_year - pair_timestamps.get("|".join(get_canonical_pair(e1, n)), 1900) + 1) for n in unique_neighbors1]
        num_to_sample1 = min(space1, len(unique_neighbors1))
        probs1 = np.array(weights1) / sum(weights1)
        sampled1_indices = np.random.choice(len(unique_neighbors1), size=num_to_sample1, replace=False, p=probs1)
        sampled1 = [unique_neighbors1[i] for i in sampled1_indices]
        
        sampled1 = sorted(sampled1, key=lambda n: pair_timestamps.get("|".join(get_canonical_pair(e1, n)), 1900), reverse=True)
        final_neighbors1.extend(sampled1)
        
    space2 = MAX_NEIGHBORS - len(final_neighbors2)
    if space2 > 0 and unique_neighbors2:
        weights2 = [1.0 / (prev_year - pair_timestamps.get("|".join(get_canonical_pair(e2, n)), 1900) + 1) for n in unique_neighbors2]
        num_to_sample2 = min(space2, len(unique_neighbors2))
        probs2 = np.array(weights2) / sum(weights2)
        sampled2_indices = np.random.choice(len(unique_neighbors2), size=num_to_sample2, replace=False, p=probs2)
        sampled2 = [unique_neighbors2[i] for i in sampled2_indices]
        
        sampled2 = sorted(sampled2, key=lambda n: pair_timestamps.get("|".join(get_canonical_pair(e2, n)), 1900), reverse=True)
        final_neighbors2.extend(sampled2)
        
    return final_neighbors1, final_neighbors2

def main():
    time_splits = [1990, 2000, 2005, 2010, 2014, 2017, 2019, 2020, 2021, 2022, 2023, 2024]
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(RANDOM_DIR, exist_ok=True)
    pair_timestamps = create_pair_first_seen_map(ALL_YEARS_RANGE)
    print(f"Loading entity file: {ENTITY_FILE}...")
    try:
        with open(os.path.join(DATA_DIR, ENTITY_FILE), 'r', encoding='utf-8') as f:
            entity_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Entity file {ENTITY_FILE} not found.")
        return
    
    for i, current_year in enumerate(time_splits):
        time_id = i + 1
        prev_year = current_year if i == 0 else time_splits[i-1]
        print(f"\n--- Processing time node: {current_year} (Historical reference: {prev_year}) ---")
        prev_year_graph = build_adjacency_list(prev_year)
        
        all_records_for_year = []

        positive_path = os.path.join(GRAPH_DIR, f"{EDGELIST_PREFIX}{current_year}{EDGELIST_SUFFIX}")
        if os.path.exists(positive_path):
            with open(positive_path, 'r', encoding='utf-8') as infile:
                for line in tqdm(infile, desc=f"Processing {current_year} positive examples"):
                    e1_id, e2_id = parse_positive_edgelist_line(line)
                    if not (e1_id and e2_id): continue
                    
                    record = {
                        "entity1_id": e1_id, "entity2_id": e2_id,
                        "entity1_description": generate_description(e1_id, current_year, prev_year, entity_data),
                        "entity2_description": generate_description(e2_id, current_year, prev_year, entity_data),
                        "neighbors1": [], "neighbors2": [],
                        "time": time_id, "label": 1
                    }
                    record["neighbors1"], record["neighbors2"] = generate_neighbors(e1_id, e2_id, prev_year_graph, pair_timestamps, prev_year)
                    all_records_for_year.append(record)
        else:
            print(f"Warning: Positive file for year {current_year} not found: {positive_path}")

        negative_path = os.path.join(NEGATIVE_DIR, f"{EDGELIST_PREFIX}{current_year}{EDGELIST_SUFFIX}")
        if os.path.exists(negative_path):
            with open(negative_path, 'r', encoding='utf-8') as infile:
                for line in tqdm(infile, desc=f"Processing {current_year} negative examples"):
                    e1_id, e2_id = parse_negative_edgelist_line(line)
                    if not (e1_id and e2_id): continue

                    record = {
                        "entity1_id": e1_id, "entity2_id": e2_id,
                        "entity1_description": generate_description(e1_id, current_year, prev_year, entity_data),
                        "entity2_description": generate_description(e2_id, current_year, prev_year, entity_data),
                        "neighbors1": [], "neighbors2": [],
                        "time": time_id, "label": 0
                    }
                    record["neighbors1"], record["neighbors2"] = generate_neighbors(e1_id, e2_id, prev_year_graph, pair_timestamps, prev_year)
                    all_records_for_year.append(record)
        else:
            print(f"Warning: Negative file for year {current_year} not found: {negative_path}")

        if all_records_for_year:
            print(f"Creating random sampling dataset for {current_year}...")
            
            positive_records = [r for r in all_records_for_year if r['label'] == 1]
            negative_records = [r for r in all_records_for_year if r['label'] == 0]

            num_pos_to_sample = min(RANDOM_NUM, len(positive_records))
            num_neg_to_sample = min(RANDOM_NUM, len(negative_records))
            
            random_pos_samples = random.sample(positive_records, num_pos_to_sample)
            random_neg_samples = random.sample(negative_records, num_neg_to_sample)
            
            random_samples_all = random_pos_samples + random_neg_samples
            random.shuffle(random_samples_all)
            
            random_output_path = os.path.join(RANDOM_DIR, f"{current_year}-random.jsonl")
            with open(random_output_path, 'w', encoding='utf-8') as outfile:
                for record in random_samples_all:
                    outfile.write(json.dumps(record) + "\n")
            print(f"Random sampling file {random_output_path} ({len(random_samples_all)} records) generated successfully.")

            print(f"Randomly shuffling and writing {len(all_records_for_year)} records for {current_year} to file...")
            random.shuffle(all_records_for_year)
            output_path = os.path.join(OUTPUT_DIR, f"{current_year}.jsonl")
            with open(output_path, 'w', encoding='utf-8') as outfile:
                for record in all_records_for_year:
                    outfile.write(json.dumps(record) + "\n")
            print(f"File {output_path} generated successfully.")
        else:
            print(f"Warning: No data generated for year {current_year}.")

    print("\nAll files processed successfully!")

if __name__ == '__main__':
    main()