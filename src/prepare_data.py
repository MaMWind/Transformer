from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
import numpy as np
import os
from array import array
from itertools import islice



DATA_DIR = "data"
TOKENIZER_PATH = f"{DATA_DIR}/tokenizer.json"
TRAIN_PATH = f"{DATA_DIR}/train.npy"
VAL_PATH = f"{DATA_DIR}/val.npy"

EN_DATASET = "HuggingFaceFW/fineweb-edu"
EN_CONFIG = "sample-10BT"
DE_DATASET = "HuggingFaceFW/fineweb-2"
DE_CONFIG = "deu_Latn"

VOCAB_SIZE = 32000
BATCH_SIZE = 3000          # stories per encode_batch call
LOG_EVERY = 100            # batches between progress messages

TOK_EN_DOCS = 140000       
TOK_DE_DOCS = 60000       

VAL_EN_TOKENS = 35000000
VAL_DE_TOKENS = 15000000

TRAIN_EN_TOKENS = 700000000
TRAIN_DE_TOKENS = 300000000


def _save_npy_atomic(path, arr):
    """Write to a temp file, then rename, so a crash can never leave a
       half-written .npy that later runs mistake for a finished one."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _iter_texts(dataset_name, config_name, skip_docs=0):
    # Yields non-empty stripped texts from a streaming dataset after skipping skip_docs items.

    ds = load_dataset(dataset_name, name=config_name, split="train", streaming=True)

    for row in islice(ds, skip_docs, None):
        text = (row.get("text") or "").strip()
        if text:
            yield text


def _train_tokenizer():
    # the next lines create the Tokenizer and its rule

    tokenizer = Tokenizer(
            BPE(unk_token="<unk>")
        )
    
    tokenizer.pre_tokenizer = ByteLevel(
            add_prefix_space=False
        )
    
    tokenizer.decoder = ByteLevelDecoder()
    
    trainer = BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=2,
            special_tokens=[
                "<unk>",
                "<|endoftext|>"
            ],
            initial_alphabet=ByteLevel.alphabet()
        )
    

    def text_iterator():
        # Streams up to max_docs texts per language to train the tokenizer 
        # without loading everything into memory
        for name, cfg, max_docs, in [
            (EN_DATASET, EN_CONFIG, TOK_EN_DOCS),
            (DE_DATASET, DE_CONFIG, TOK_DE_DOCS),
        ]:
            count = 0
            for text in _iter_texts(name, cfg):
                yield text
                count += 1
                if count >= max_docs:
                    break
          

    tokenizer.train_from_iterator(text_iterator(), trainer=trainer)
    tokenizer.save(TOKENIZER_PATH)
    print("Vocabulary:", tokenizer.get_vocab_size())
    print("Tokenizer saved!")


def _encode_until(stream, tokenizer, eos_id, max_tokens, out_ids, label):
    # Encodes a text stream in batches 
    # and appends token IDs (plus eos_id) to out_ids until max_tokens is reached.
    added = 0    
    docs = 0     
    batches = 0  
    buf = []     

    
    for text in stream:
        docs += 1
        buf.append(text)
        if len(buf) < BATCH_SIZE:
            continue


        batches += 1
        for enc in tokenizer.encode_batch(buf):
            ids = enc.ids + [eos_id]
            out_ids.extend(ids)
            added += len(ids)
            if added >= max_tokens:
                buf.clear()
                return added, docs

    
        buf.clear()
        if batches % LOG_EVERY == 0:
            print(f"  [{label}] {added:,}/{max_tokens:,} tokens ({docs:,} docs)")

    
    for enc in tokenizer.encode_batch(buf):
        ids = enc.ids + [eos_id]
        out_ids.extend(ids)
        added += len(ids)
        if added >= max_tokens:
            break

    
    print(f"  [{label}] {added:,}/{max_tokens:,} tokens ({docs:,} docs)")
    return added, docs



def prepare_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)

    # Nothing to do if a previous run finished. train.npy is written last,
    # so its existence means val.npy is complete as well.
    if os.path.isfile(TRAIN_PATH) and os.path.isfile(VAL_PATH):
        print("Dataset already prepared, skipping.")
        return

    # Re-use the tokenizer if an earlier (interrupted) run already saved it
    if os.path.isfile(TOKENIZER_PATH):
        print("Tokenizer found, skipping tokenizer training.")
    else:
        _train_tokenizer()

    # apply our vocabulary to transform words in our corpus to list with ID of these words
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    typecode, np_dtype = ("H", np.uint16) if tokenizer.get_vocab_size() <= 2**16 else ("I", np.uint32)

    # validation first (small), train last, see the check above
    val_ids = array(typecode)
    val_en, val_en_docs = _encode_until(
        _iter_texts(EN_DATASET, EN_CONFIG), tokenizer, eos_id, VAL_EN_TOKENS, val_ids, "val-EN"
    )
    val_de, val_de_docs = _encode_until(
        _iter_texts(DE_DATASET, DE_CONFIG), tokenizer, eos_id, VAL_DE_TOKENS, val_ids, "val-DE"
    )
    val_arr = np.frombuffer(val_ids, dtype=np_dtype)
    _save_npy_atomic(VAL_PATH, val_arr)
    print("Validation tokens:", len(val_arr), f"(EN: {val_en:,}, DE: {val_de:,})")
    del val_ids, val_arr  

    # Assemble train with a skip_docs offset so the documents do not overlap with val.
    train_ids = array(typecode)
    train_en, _ = _encode_until(
        _iter_texts(EN_DATASET, EN_CONFIG, skip_docs=val_en_docs),
        tokenizer, eos_id, TRAIN_EN_TOKENS, train_ids, "train-EN",
    )
    train_de, _ = _encode_until(
        _iter_texts(DE_DATASET, DE_CONFIG, skip_docs=val_de_docs),
        tokenizer, eos_id, TRAIN_DE_TOKENS, train_ids, "train-DE",
    )
    train_arr = np.frombuffer(train_ids, dtype=np_dtype)
    _save_npy_atomic(TRAIN_PATH, train_arr)
    print("Train tokens:", len(train_arr), f"(EN: {train_en:,}, DE: {train_de:,})")


if __name__ == "__main__":
    prepare_dataset()