import os
import pickle
import random
import string
import time
from typing import Tuple, List, Set

import pandas as pd
import preprocessor as p
from datasets import load_dataset

from langdetect import DetectorFactory
from matplotlib.style.core import available
from tqdm import tqdm

DetectorFactory.seed = 0
p.set_options(p.OPT.URL, p.OPT.EMOJI, p.OPT.MENTION, p.OPT.RESERVED, p.OPT.SMILEY, p.OPT.NUMBER)

alphabet = list(map(chr, range(97, 123)))

# Define keyboard neighbors for QWERTY layout
KEYBOARD_NEIGHBORS = {
    'q': ['w', 'a'],
    'w': ['q', 'e', 's'],
    'e': ['w', 'r', 'd'],
    'r': ['e', 't', 'f'],
    't': ['r', 'y', 'g'],
    'y': ['t', 'u', 'h'],
    'u': ['y', 'i', 'j'],
    'i': ['u', 'o', 'k'],
    'o': ['i', 'p', 'l'],
    'p': ['o', 'l'],
    'a': ['q', 's', 'z'],
    's': ['a', 'w', 'd', 'x', 'z'],
    'd': ['s', 'e', 'f', 'c', 'x'],
    'f': ['d', 'r', 'g', 'v', 'c'],
    'g': ['f', 't', 'h', 'b', 'v'],
    'h': ['g', 'y', 'j', 'n', 'b'],
    'j': ['h', 'u', 'k', 'm', 'n'],
    'k': ['j', 'i', 'l', 'm'],
    'l': ['k', 'o'],
    'z': ['a', 's', 'x'],
    'x': ['z', 's', 'd', 'c'],
    'c': ['x', 'd', 'f', 'v'],
    'v': ['c', 'f', 'g', 'b'],
    'b': ['v', 'g', 'h', 'n'],
    'n': ['b', 'h', 'j', 'm'],
    'm': ['n', 'j', 'k'],
}


def remove_letter(s, restricted_words=None):
    if not restricted_words:
        restricted_words = []

    words = s.split()
    words_without_punctuation = [strip_punct(w) for w in words]

    available_indexes = [1 if w not in restricted_words else 0 for w in words_without_punctuation] if restricted_words else [1] * len(words)

    # Pick a random word index to remove a letter from
    if sum(available_indexes) == 0:
        return s

    rand_idx = random.choices(range(len(words)), weights=available_indexes, k=1)[0]

    # Pick a random letter to remove from the selected word
    word = words[rand_idx]
    if len(word) <= 1:
        return s

    rand_word_idx = random.randint(0, len(word) - 1)

    words[rand_idx] = word[:rand_word_idx] + word[rand_word_idx + 1:]

    # Join the words back into a string
    return ' '.join(words)


def replace_letter(s, restricted_words=None):
    if not restricted_words:
        restricted_words = []

    words = s.split()
    words_without_punctuation = [strip_punct(w) for w in words]

    available_indexes = [1 if w not in restricted_words else 0 for w in words_without_punctuation] if restricted_words else [1] * len(words)

    # Pick a random word index to remove a letter from
    if sum(available_indexes) == 0:
        return s

    rand_idx = random.choices(range(len(words)), weights=available_indexes, k=1)[0]

    # Pick a random letter to remove from the selected word
    word = words[rand_idx]
    if len(word) <= 1:
        return s

    rand_word_idx = random.randint(0, len(word) - 1)

    words[rand_idx] = word[:rand_word_idx] + random.choice(alphabet) + word[rand_word_idx + 1:]

    # Join the words back into a string
    return ' '.join(words)


def add_letter(s, restricted_words=None):
    if not restricted_words:
        restricted_words = []

    words = s.split()
    words_without_punctuation = [strip_punct(w) for w in words]

    available_indexes = [1 if w not in restricted_words else 0 for w in words_without_punctuation] if restricted_words else [1] * len(words)

    # Pick a random word index to remove a letter from
    if sum(available_indexes) == 0:
        return s

    rand_idx = random.choices(range(len(words)), weights=available_indexes, k=1)[0]

    # Pick a random letter to remove from the selected word
    word = words[rand_idx]
    if len(word) <= 1:
        return s

    rand_word_idx = random.randint(0, len(word) - 1)

    words[rand_idx] = word[:rand_word_idx] + random.choice(alphabet) + word[rand_word_idx:]

    # Join the words back into a string
    return ' '.join(words)


def replace_with_keyboard_neighbor(s: str, restricted_words=None) -> str:
    if not restricted_words:
        restricted_words = []

    words = s.split()
    words_without_punctuation = [strip_punct(w) for w in words]

    available_indexes = [1 if w not in restricted_words else 0 for w in words_without_punctuation] if restricted_words else [1] * len(words)

    # Pick a random word index to remove a letter from
    if sum(available_indexes) == 0:
        return s

    rand_idx = random.choices(range(len(words)), weights=available_indexes, k=1)[0]

    # Pick a random letter to remove from the selected word
    word = words[rand_idx]
    if len(word) <= 1:
        return s

    letters = [i for i, c in enumerate(word) if c.lower() in KEYBOARD_NEIGHBORS]
    if not letters:
        return s  # No letters to replace

    # Pick a random letter index to change
    idx = random.choice(letters)
    original_char = word[idx]

    # Pick a random neighbor
    neighbors = KEYBOARD_NEIGHBORS[original_char.lower()]
    new_char = random.choice(neighbors)

    # Preserve case
    if original_char.isupper():
        new_char = new_char.upper()

    words[rand_idx] = word[:idx] + new_char + (word[idx + 1:] if (idx + 1) < len(word) else '')

    # Replace the character
    return ' '.join(words)


def swap_letters(s, restricted_words=None):
    if not restricted_words:
        restricted_words = []

    words = s.split()
    words_without_punctuation = [strip_punct(w) for w in words]

    available_indexes = [1 if w not in restricted_words else 0 for w in words_without_punctuation] if restricted_words else [1] * len(words)

    # Pick a random word index to remove a letter from
    if sum(available_indexes) == 0:
        return s

    rand_idx = random.choices(range(len(words)), weights=available_indexes, k=1)[0]

    # Pick a random letter to remove from the selected word
    word = words[rand_idx]

    if len(word) <= 1:
        return s

    rand_word_idx = random.randint(0, len(word) - 2)

    # Swap two letters in the word
    words[rand_idx] = word[:rand_word_idx] + word[rand_word_idx + 1] + word[rand_word_idx] + word[rand_word_idx + 2:]

    return ' '.join(words)


def strip_punct(s: str) -> str:
    return s.translate(str.maketrans('', '', string.punctuation))


def replace_with_variant(text: str, df: pd.DataFrame, change_fully: bool = False, restricted_words=None) -> Tuple[str, Set[str]]:
    """
    Replaces a random word in the string that matches 'correct' in df
    with a random variant from the 'variant' column.

    :param text: Input string
    :param df: DataFrame with columns ['correct', 'variant']
    :param change_fully: If True, replace all occurrences of the word. If False, replace only one occurrence.
    :param restricted_words: If provided, these words will not be changed.
    :return: Modified string
    """
    if not restricted_words:
        restricted_words = []

    words = text.split()
    words_without_punctuation = [strip_punct(w) for w in words]

    # Create a mapping for fast lookup
    correct_words = set(df['correct'])

    # Find indices of words that match any correct word
    matching_indices = [i for i, w in enumerate(words_without_punctuation) if w.lower() in correct_words and w not in restricted_words]

    if not matching_indices:
        return text, set()

    replacements = set()
    if not change_fully:
        # Pick a random word index to replace
        idx = random.choice(matching_indices)
        target_word = words_without_punctuation[idx].lower()

        # Get possible variants for that word
        candidates = df[df['correct'] == target_word]['variant'].tolist()

        if not candidates:
            return text, set()

        # Pick a random variant
        replacement = random.choice(candidates)

        # Preserve the original case if word was capitalized
        if words[idx][0].isupper():
            replacement = replacement.capitalize()

        # Replace and return
        words[idx] = words[idx].lower().replace(target_word, replacement)

        if target_word != replacement:
            replacements.add(f"{target_word} -> {replacement}")
    else:
        for idx in matching_indices:
            target_word = words_without_punctuation[idx].lower()

            # Get possible variants for that word
            candidates = df[df['correct'] == target_word]['variant'].tolist()

            if not candidates:
                continue

            # Pick a random variant
            replacement = random.choice(candidates)

            # Preserve the original case if word was capitalized
            if words[idx][0].isupper():
                replacement = replacement.capitalize()

            # Replace the word
            if target_word == 'mask':
                print("LAAAANNN")
            words[idx] = words[idx].lower().replace(target_word, replacement)

            if target_word != replacement:
                replacements.add(f"{target_word} -> {replacement}")
    return " ".join(words), replacements


def replace_with_slang(text: str, df: pd.DataFrame, change_fully: bool = False, restricted_words=None) -> Tuple[str, Set[str]]:
    """
    Replaces a random word in the string that matches 'original' in df
    with a random slang from the 'slang' column.

    :param text: Input string
    :param df: DataFrame with columns ['original', 'slang']
    :param change_fully: If True, replace all occurrences of the word. If False, replace only one occurrence.
    :param restricted_words: If provided, these words will not be changed.
    :return: Modified string
    """
    if not restricted_words:
        restricted_words = []

    words = text.split()
    words_without_punctuation = [strip_punct(w) for w in words]

    # Create a mapping for fast lookup
    original_words = set(df['original'])

    # Find indices of words that match any original word
    matching_indices = [i for i, w in enumerate(words_without_punctuation) if w.lower() in original_words and w not in restricted_words]

    if not matching_indices:
        return text, set()

    replacements = set()
    if not change_fully:
        # Pick a random word index to replace
        idx = random.choice(matching_indices)

        target_word = words_without_punctuation[idx].lower()

        # Get possible slangs for that word

        candidates = df[df['original'] == target_word]['slang'].tolist()

        if not candidates:
            return text, set()

        # Pick a random slang
        replacement = random.choice(candidates)

        # Preserve the original case if word was capitalized
        if words[idx][0].isupper():
            replacement = replacement.capitalize()

        # Replace and return
        words[idx] = words[idx].lower().replace(target_word, replacement)

        if target_word != replacement:
            replacements.add(f"{target_word} -> {replacement}")
    else:
        for idx in matching_indices:
            target_word = words_without_punctuation[idx].lower()

            # Get possible slangs for that word
            candidates = df[df['original'] == target_word]['slang'].tolist()

            if not candidates:
                continue

            # Pick a random slang
            replacement = random.choice(candidates)

            # Preserve the original case if word was capitalized
            if words[idx][0].isupper():
                replacement = replacement.capitalize()

            # Replace the word
            words[idx] = words[idx].lower().replace(target_word, replacement)

            if target_word != replacement:
                replacements.add(f"{target_word} -> {replacement}")
    return " ".join(words), replacements


def add_hashtag_and_mention(original, broken, prob=.1):
    """
    Randomly adds a hashtag or mention

    :param original:
    :param broken:
    :param prob:
    :return:
    """
    for i in range(len(original)):
        if random.random() < prob:
            hashtag = f" #{random.choice(original[i].split())}"
            original[i] = original[i] + hashtag
            broken[i] = broken[i] + hashtag

        if random.random() < prob:
            try:
                mention = f" @{random.choice(original[i].split())}"
            except Exception as e:
                print(original[i])
                raise e
            original[i] = original[i] + mention
            broken[i] = broken[i] + mention

    return original, broken

def add_profanity(original, broken, prob=.3):
    """

    :param original:
    :param broken:
    :param prob:
    :return:
    """
    profanities = pd.read_csv("./static/profanity_en.csv")

    track = []
    for i in range(len(original)):
        if random.random() < prob and len(original[i].split()) > 3:
            original_split = original[i].split()
            broken_split = broken[i].split()

            random_pos = random.randint(0, len(original_split)-3)
            random_pro = profanities.sample(1).iloc[0]


            original[i] = " ".join(original_split[:random_pos] + [f" {random_pro['canonical_form_1']} "] + original_split[random_pos:])
            broken[i] = " ".join(broken_split[:random_pos] + [f" {random_pro['text']} "] + broken_split[random_pos:])

            track.append(random_pro['canonical_form_1'] + " -> " + random_pro['text'])
        else:
            track.append("")

    return original, broken, track


def broke_dataset_with_cache(dataset, dataset_name,
                             use_cache=False, prob=.2,
                             change_all_slangs=False,
                             change_all_homophones=False,
                             restricted_words=None,
                             misspelling_functions=None):
    """
    Create a broken dataset with a given probability of misspelling.
    If the dataset is already broken, load it from the cache. Else create a new one and
    save it to the cache as pickle with name len(dataset)+prob.pkl
    :param dataset:
    :param dataset_name:
    :param use_cache:
    :param prob:
    :param change_all_slangs: If True, replace all slangs in the dataset.
    :param change_all_homophones: If True, replace all homophones in the dataset.
    :param restricted_words: If provided, these words will not be changed.
    :param misspelling_functions: List of functions to apply for misspelling. If None, use default functions.
    :return:
    """
    cache_dir = os.path.join(os.path.dirname(__file__), 'cache')
    os.makedirs(cache_dir, exist_ok=True)

    filename = f"{dataset_name}_{len(dataset)}+{prob}.pkl"
    cache_file = os.path.join(cache_dir, filename)

    if use_cache and os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            print(f"Loading broken dataset from cache: {cache_file}")
            broken_dataset = pickle.load(f)
    else:
        print(f"Creating broken dataset with probability {prob}")
        broken_dataset = broke_dataset(dataset, prob=prob, change_all_slangs=change_all_slangs,
                                       change_all_homophones=change_all_homophones,
                                       restricted_words=restricted_words,
                                       misspelling_functions=misspelling_functions)
        if use_cache:
            with open(cache_file, 'wb') as f:
                print(f"Saving broken dataset to cache: {cache_file}")
                pickle.dump(broken_dataset, f)

    return broken_dataset


def broke_dataset(dataset, prob=.2, misspelling_functions=None,
                  change_all_slangs=False, change_all_homophones=False, restricted_words=None):
    """
    Create a broken dataset with a given probability of misspelling.
    :param dataset: List of strings to be broken.
    :param prob: Probability of misspelling each word in the string or number of misspellings per string if prob >= 1.
    :param misspelling_functions: List of functions to apply for misspelling. If None, use default functions.
    :param change_all_slangs: If True, replace all slangs in the dataset.
    :param change_all_homophones: If True, replace all homophones in the dataset.
    :param restricted_words: If provided, these words will not be changed.
    :return: List of broken strings.
    """
    if not misspelling_functions:
        misspelling_functions = [remove_letter, replace_with_keyboard_neighbor,
                                 add_letter, swap_letters, replace_with_variant, replace_with_slang]

    homophones_df = load_homophones()
    slangs_df = load_slang()

    times = {}
    broken_dataset = []
    used_slangs = set()
    used_homophones = set()
    for i in tqdm(range(len(dataset)), total=len(dataset)):
        s = dataset[i]
        local_restricted_words = restricted_words[i] if restricted_words and len(restricted_words) == len(dataset) else list()

        if restricted_words and len(restricted_words) == len(dataset):
            len_s = sum([len(w) for w in s.split() if w not in restricted_words[i]])
        else:
            len_s = len(s)

        if prob < 1:
            cnt = int(len_s * prob)
        else:
            cnt = prob

        mf_counts = {mf: 0 for mf in misspelling_functions}
        broke_info = {
            'removed_letter_cnt': 0,
            'replaced_letter_cnt': 0,
            'added_letter_cnt': 0,
            'swapped_letter_cnt': 0,
            'replaced_with_variant': [],
            'replaced_with_slang': [],
            'broken_string': ''
        }
        funcs = [random.choice(misspelling_functions) for _ in range(cnt)]

        # put replace_with_variant occurrences and replace_with_slang occurrences at the beginning of the list if they are in the list
        funcs.sort(key=lambda x: 0 if x in [replace_with_variant, replace_with_slang] else 1)

        for j in range(cnt):
            start = time.time()
            mf = funcs[j]
            mf_counts[mf] += 1
            if mf == replace_with_variant:
                s, used_homophone = replace_with_variant(s, homophones_df, change_fully=change_all_homophones,
                                                         restricted_words=local_restricted_words)
                if used_homophone:
                    used_homophones.update(used_homophone)
                    broke_info["replaced_with_variant"].extend(used_homophone)
                    variants = [v.split(" -> ")[1] for v in used_homophone]
                    local_restricted_words.extend(variants)
            elif mf == replace_with_slang:
                s, used_slang = replace_with_slang(s, slangs_df, change_fully=change_all_slangs,
                                                   restricted_words=local_restricted_words)
                if used_slang:
                    used_slangs.update(used_slang)
                    broke_info["replaced_with_slang"].extend(used_slang)
                    slangs = [v.split(" -> ")[1] for v in used_slang]
                    local_restricted_words.extend(slangs)
            else:
                s = mf(s, restricted_words=restricted_words[i] if restricted_words and len(restricted_words) == len(dataset) else None)
                if mf == remove_letter:
                    broke_info['removed_letter_cnt'] += 1
                elif mf == replace_with_keyboard_neighbor:
                    broke_info['replaced_letter_cnt'] += 1
                elif mf == add_letter:
                    broke_info['added_letter_cnt'] += 1
                elif mf == swap_letters:
                    broke_info['swapped_letter_cnt'] += 1
            end = time.time()
            if mf not in times:
                times[mf] = []
            times[mf].append(end - start)
        broke_info['broken_string'] = s
        broken_dataset.append(broke_info)

    # print(f"Broken dataset with prob {prob}: {len(broken_dataset):,}")
    # print(f"Average time per function:")
    # for mf, t in times.items():
    #     print(f"{mf.__name__}: {sum(t) / len(t):.4f} seconds")
    #     print(f"Total time: {sum(t):.4f} seconds")
    #     print(f"Count: {len(t)}")
    # print(f"Used slangs: {len(used_slangs)}")
    # for slang in used_slangs:
    #     print(f" - {slang}")
    # print(f"Used homophones: {len(used_homophones)}")
    return broken_dataset

def load_homophones():
    """
    Load the homophones from the dataset.
    :return: A DataFrame with the homophones.
    """
    # Load the homophones dataset, change the path as needed
    # columns: correct, variant
    df = pd.read_csv('external_datasets/homophones.csv')

    return df

def load_slang():
    """
    Load the slang dataset.
    :return: A DataFrame with the slang words.
    """
    # Load the slang dataset, change the path as needed
    # columns: original, slang
    df = pd.read_csv('external_datasets/slang.csv')

    return df