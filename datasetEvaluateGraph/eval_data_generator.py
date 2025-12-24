import json
import os
import random
from collections import defaultdict
from typing import List, Dict
import uuid
import openai
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

# Configuration
MAX_DEPTH = 3  # Length of ground truth sequences
TARGET_QUERIES = 20  # Total queries to generate
FILES = [
    # './action_label/action_labels_Copy of hh101.json',
    # './action_label/action_labels_hh102.json',
    # './action_label/action_labels_hh103.json',
    # './action_label/action_labels_hh104.json',
    # './action_label/action_labels_hh105.json',
    # './action_label/action_labels_hh106.json',
    # './action_label/action_labels_hh107.json',
    # './action_label/action_labels_hh108.json',
    # './action_label/action_labels_hh109.json',
    # './action_label/action_labels_hh110.json',
    # './action_label/action_labels_hh111.json',
    # './action_label/action_labels_hh112.json',
    './action_labels_hh113.json',
    './action_labels_hh114.json',
    './action_labels_hh115.json',
    './action_labels_hh116.json',
    './action_labels_hh117.json',
    # './action_labels_hh118.json'
]  # Input files
OUTPUT_FILE = 'evaluation_dataset.json'
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")  # Ensure your API key is set in environment

def load_casas_files(file_paths: List[str]) -> Dict[str, List[Dict]]:
    """Load and group CASAS data by sequence_id."""
    sequence_data = defaultdict(list)
    for file_path in file_paths:
        if not os.path.exists(file_path):
            print(f"Warning: File {file_path} not found, skipping.")
            continue
        with open(file_path, 'r') as f:
            data = json.load(f)
        for event in data:
            event['source_file'] = file_path
            sequence_id = event['sequence_id']
            sequence_data[sequence_id].append(event)
    
    # Sort each sequence by timestamp
    for sequence_id in sequence_data:
        sequence_data[sequence_id].sort(key=lambda x: x['timestamp'])
    
    print(f"Loaded {len(sequence_data)} sequences across {len(file_paths)} files.")
    return sequence_data

def extract_routine_context(sequence_id: str) -> str:
    """Extract routine context from sequence_id (e.g., 'Morning Weekday')."""
    parts = sequence_id.split('-')
    session = parts[1].capitalize()  # e.g., 'morning' -> 'Morning'
    day_type = 'Weekday' if parts[3] in ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'] else 'Weekend'
    return f"{session} {day_type}"

def generate_natural_query(start_action: str, routine_context: str) -> str:
    """Generate a natural language query using OpenAI API."""
    client = OpenAI(api_key=OPENAI_API_KEY)
    session, day_type = routine_context.split()
    # Map session/day_type to natural phrases
    session_phrases = {
        'Morning': ['this morning', 'in the morning', 'early today', '8 AM'],
        'Afternoon': ['this afternoon', 'after lunch', 'in the afternoon', '12 PM'],
        'Evening': ['this evening', 'tonight', 'after dinner', '6 PM'],
        'Night': ['tonight', 'late tonight', 'before bed', '10 PM'], 
    }
    day_phrases = {
        'Weekday': ['on a weekday', 'during the week', 'on a work day', 'on Monday', 'on Tuesday', 'on Wednesday', 'on Thursday', 'on Friday'],
        'Weekend': ['on a weekend', 'on Saturday', 'on a Sunday']
    }
    
    # Randomly select phrasing to add variety
    session_phrase = random.choice(session_phrases[session])
    day_phrase = random.choice(day_phrases[day_type])
    
    prompt = (
        "Generate a natural language query for a smart home assistant where a user mentions they are performing an activity "
        "and provides a time/day context. The query should be concise, conversational, and reflect what a user might say naturally. "
        "Return only the query string, nothing else.\n"
        "Examples:\n"
        "- Activity: 'prepare coffee', Context: 'Morning Weekend' -> 'I'm preparing coffee on a Saturday morning.'\n"
        "- Activity: 'take meds', Context: 'Evening Weekday' -> 'I'm taking my meds tonight on a weekday.'\n"
        "- Activity: 'watch TV', Context: 'Night Weekend' -> 'I'm watching TV late on a Sunday.'\n"
        f"Activity: '{start_action}', Context: '{routine_context}'\n"
        "Output:"
    )
    
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that generates natural language queries for smart home activities."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=50,
            temperature=0.7  # Slightly higher for varied phrasing
        )
        query_text = response.choices[0].message.content.strip()
        return query_text if query_text else f"I'm doing {start_action} {session_phrase} {day_phrase}."
    except Exception as e:
        print(f"Error generating query for '{start_action}' in '{routine_context}': {e}")
        return f"I'm doing {start_action} {session_phrase} {day_phrase}."  # Fallback

def select_fitting_detail(details_list: List[Dict], routine_context: str) -> Dict:
    """Select a detail with timestamp fitting the routine context."""
    from datetime import datetime
    session, _ = routine_context.split()
    hour_ranges = {
        'Morning': (5, 12),
        'Afternoon': (12, 17),
        'Evening': (17, 21),
        'Night': (21, 5)  # Special handling
    }

    def time_fits(dt: datetime, session: str) -> bool:
        hour = dt.hour
        if session == 'Night':
            return hour >= 21 or hour < 5
        low, high = hour_ranges[session]
        return low <= hour < high

    fitting = []
    for d in details_list:
        try:
            dt = datetime.strptime(d['timestamp'], "%Y-%m-%dT%H:%M:%S.%f")
            if time_fits(dt, session):
                fitting.append(d)
        except ValueError:
            pass  # Skip if timestamp parsing fails

    if fitting:
        return random.choice(fitting)
    else:
        # Fallback to the first detail if none fit
        return details_list[0]

def generate_queries(
    sequence_data: Dict[str, List[Dict]],
    target_queries: int,
    max_depth: int,
    use_frequency: bool = False  # NEW parameter
) -> List[Dict]:
    """Generate query-ground truth pairs, either by frequency or randomly."""
    all_query_data = []
    
    # Group sequences by routine_context
    routine_sequences = defaultdict(list)
    for sid, events in sequence_data.items():
        routine = extract_routine_context(sid)
        routine_sequences[routine].append(events)
    
    random.seed(42)  # For reproducibility
    
    for routine, seqs in routine_sequences.items():
        # Build frequency map: start_action -> (tuple of next actions) -> list of details
        from_action_to_next = defaultdict(lambda: defaultdict(list))
        for events in seqs:
            num_events = len(events)
            for start_idx in range(num_events):
                start_action = events[start_idx]['action']
                # Ground truth: Next max_depth actions (or fewer if at end)
                gt_list = [events[i]['action'] for i in range(start_idx + 1, min(start_idx + max_depth + 1, num_events))]
                if gt_list:
                    gt_tuple = tuple(gt_list)
                    details = {
                        'timestamp': events[start_idx]['timestamp'],
                        'location': events[start_idx]['location'],
                        'sensors': events[start_idx]['sensors'],
                        'sequence_id': events[start_idx]['sequence_id'],
                        'source_file': events[start_idx].get('source_file', 'unknown')
                    }
                    from_action_to_next[start_action][gt_tuple].append(details)
        
        # Collect all possible query data with their frequencies
        for start_action in from_action_to_next:
            next_details = from_action_to_next[start_action]
            if next_details:
                for gt_tuple, details_list in next_details.items():
                    frequency = len(details_list)
                    all_query_data.append({
                        'start_action': start_action,
                        'routine_context': routine,
                        'ground_truth': list(gt_tuple),
                        'frequency': frequency,
                        'details_list': details_list
                    })
    
    # Selection step: frequency-based or random
    if use_frequency:
        all_query_data.sort(key=lambda x: x['frequency'], reverse=True)
        selected_queries = all_query_data[:min(len(all_query_data), target_queries)]
    else:
        selected_queries = random.sample(all_query_data, min(len(all_query_data), target_queries))
    
    # Generate natural language queries only for selected queries
    queries = []
    for query_data in selected_queries:
        selected_detail = select_fitting_detail(query_data['details_list'], query_data['routine_context'])
        query_text = generate_natural_query(query_data['start_action'], query_data['routine_context'])
        queries.append({
            'query_id': str(uuid.uuid4()),
            'start_action': query_data['start_action'],
            'routine_context': query_data['routine_context'],
            'query_text': query_text,
            'ground_truth': query_data['ground_truth'],
            'source_sequence': selected_detail['sequence_id'],
            'source_file': selected_detail['source_file'],
            'frequency': query_data['frequency'],
            'start_timestamp': selected_detail['timestamp'],
            'location': selected_detail['location'],
            'sensors': selected_detail['sensors']
        })
    
    strategy = "highest frequencies" if use_frequency else "random selection"
    print(f"Generated {len(queries)} queries using {strategy}.")
    return queries

def save_evaluation_dataset(queries: List[Dict], output_file: str):
    """Save queries to JSON file."""
    with open(output_file, 'w') as f:
        json.dump(queries, f, indent=2)
    print(f"Saved evaluation dataset to {output_file}")

import argparse
def main():
    parser = argparse.ArgumentParser(description="Evaluate query generation")
    parser.add_argument(
        "--use_frequency",
        action="store_true",   # if provided → True, else False
        help="Use frequency-based selection"
    )
    args = parser.parse_args()
    # Verify API key
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable not set.")
    
    # Load data
    sequence_data = load_casas_files(FILES)
    
    # Generate queries
    queries = generate_queries(sequence_data, TARGET_QUERIES, MAX_DEPTH, use_frequency=args.use_frequency)  # Change to True for frequency-based selection
    
    # Save to file
    save_evaluation_dataset(queries, OUTPUT_FILE)
    
    # Print stats
    routine_counts = defaultdict(int)
    file_counts = defaultdict(int)
    for q in queries:
        routine_counts[q['routine_context']] += 1
        file_counts[q['source_file']] += 1
    print("\nQuery Statistics:")
    print("By Routine Context:", dict(routine_counts))
    print("By Source File:", dict(file_counts))

if __name__ == "__main__":
    main()