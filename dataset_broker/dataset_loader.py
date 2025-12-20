import os
import pickle
from itertools import islice

import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from datasets import load_dataset as load_ds


def fetch_newsgroups():
    # Get labeled data
    data = fetch_20newsgroups(subset='all',  remove=('headers', 'footers', 'quotes'))
    docs = data['data']
    y = data['target']

    new_docs = []
    new_ys = []
    for i in range(len(docs)):
        if len(docs[i]) > 50:
            new_docs.append(docs[i])
            new_ys.append(y[i])

    return new_docs, new_ys, {'target_names': data.get('target_names')}


def fetch_semeval(version):
    """
    Fetch the SemEval dataset.
    :param version: version of the dataset to fetch
    :return: dataset, labels, extra_info
    """
    with open(os.path.join('./external_datasets/semeval', version), 'r') as f:
        lines = f.readlines()

    return lines, None, {}


def fetch_wikipedia_en(subset_size=5000):
    """
    Fetch the English Wikipedia dataset.
    """
    # load the entire split
    ds = load_ds("wikipedia", "20220301.en", split="train", cache_dir='./cache')

    # shuffle the dataset
    ds = ds.shuffle(seed=42)

    # select a subset of the dataset
    sub_ds = ds.select(range(subset_size))

    # return the dataset and the extra info
    return sub_ds.to_pandas(), None, {}


def fetch_all_nli(subset_size=None):
    """
    Fetch the All NLI dataset.
    """
    # load the entire split
    splits = {'train': 'pair-class/train-00000-of-00001.parquet', 'dev': 'pair-class/dev-00000-of-00001.parquet',
              'test': 'pair-class/test-00000-of-00001.parquet'}
    df = pd.read_parquet("hf://datasets/sentence-transformers/all-nli/" + splits["test"])

    # return the dataset and the extra info
    return df, df['label'], {}


def fetch_wikipedia_tr(subset_size=5000):
    """
    Fetch the Turkish Wikipedia dataset.
    """
    # load the entire split

    ds = load_ds("musabg/wikipedia-tr")

    # shuffle the dataset
    ds = ds.shuffle(seed=42)

    # select a subset of the dataset
    sub_ds = ds.select(range(subset_size))

    # return the dataset and the extra info
    return sub_ds.to_pandas(), None, {}


def fetch_imdb():
    """
    Fetch the IMDB dataset.
    """
    ds = load_ds("imdb", split="train", cache_dir='./cache')

    # Convert to pandas DataFrame
    df = ds.to_pandas()

    # Extract the text and labels
    dataset = df['text'].tolist()
    y = df['label'].tolist()

    # Return the dataset, labels, and extra info
    return dataset, y, {"label_names": ["neg", "pos"]}


def fetch_restaurant_14():
    """
    Fetch the Restaurant 14 dataset.
    """
    df = pd.read_csv("./cache/restaurant_14.csv")

    return df, None, None


def fetch_hate_speech_en():
    """
    Fetch the Hate Speech English dataset.
    """
    df = pd.read_csv("./cache/hate_speech_en/hate_speech_en.csv")

    y = df['class'].tolist()
    x = df['tweet'].tolist()

    extra_info = {
        'details': df[['count', 'hate_speech', 'offensive_language', 'neither']]
    }

    return x, y, extra_info


def load_dataset(dataset_name='newsgroup', split_train_test=True, split_ratio=0.2, random_state=42, sub_size=5000):
    if dataset_name == 'newsgroup':
        dataset, y, extra_info = fetch_newsgroups()
    elif dataset_name == 'all-nli':
        dataset, y, extra_info = fetch_all_nli()
    elif dataset_name == 'climate_fever':
        df = pd.read_parquet("hf://datasets/tdiggelm/climate_fever/data/test-00000-of-00001.parquet")
        df_exploded = df.explode("evidences").reset_index(drop=True)
        evidence_df = pd.json_normalize(df_exploded["evidences"])

        final_df = pd.concat([df_exploded["claim"], evidence_df[['evidence', 'evidence_label']]], axis=1)
        dataset = final_df[['evidence', 'claim']]
        y = final_df['evidence_label'].tolist()
        extra_info = {}
    elif dataset_name.startswith('semeval/'):
        dataset, y, extra_info = fetch_semeval(dataset_name.replace('semeval/', ''))
    elif dataset_name == 'wikipedia_en':
        dataset, y, extra_info = fetch_wikipedia_en(subset_size=sub_size)
    elif dataset_name == 'wikipedia_tr':
        dataset, y, extra_info = fetch_wikipedia_tr(subset_size=sub_size)
    elif dataset_name == 'imdb':
        dataset, y, extra_info = fetch_imdb()
    elif dataset_name == 'hate_speech_en':
        dataset, y, extra_info = fetch_hate_speech_en()
    elif dataset_name == 'cardiff_tweet_topic_single':
        dataset = pd.read_csv("external_datasets/cardiff/cardiff_tweet_topic_single.csv")
        labels = dataset[['label', 'label_name']].drop_duplicates().reset_index(drop=True).to_dict(orient='records')
        y = dataset['label'].tolist()
        extra_info = {'label_info': labels}
    elif dataset_name == 'cardiff_tweet_topic_single_test':
        dataset = pd.read_csv("external_datasets/cardiff/cardiff_tweet_topic_single_test.csv")
        labels = dataset[['label', 'label_name']].drop_duplicates().reset_index(drop=True).to_dict(orient='records')
        y = dataset['label'].tolist()
        extra_info = {'label_info': labels}
    else:
        raise ValueError(f"Dataset {dataset_name} is not supported.")

    if split_train_test:
        dataset_ret = train_test_split(dataset, y, test_size=split_ratio, random_state=random_state)
        return *dataset_ret, extra_info

    return dataset, y, extra_info


def save_dataset_to_cache(dataset, filename):
    """
    Save the dataset to a cache file
    :param dataset:
    :param filename:
    :return:
    """
    cache_dir = os.path.join(os.path.dirname(__file__), 'cache')
    os.makedirs(cache_dir, exist_ok=True)

    cache_file = os.path.join(cache_dir, filename)
    with open(cache_file, 'wb') as f:
        pickle.dump(dataset, f)
    print(f"Dataset saved to cache: {cache_file}")


def load_dataset_from_cache(filename):
    """
    Load the dataset from a cache file
    :param filename:
    :return:
    """
    cache_dir = os.path.join(os.path.dirname(__file__), 'cache')
    cache_file = os.path.join(cache_dir, filename)

    if not os.path.exists(cache_file):
        raise FileNotFoundError(f"Cache file {cache_file} does not exist.")

    with open(cache_file, 'rb') as f:
        dataset = pickle.load(f)

    print(f"Dataset loaded from cache: {cache_file}")
    return dataset