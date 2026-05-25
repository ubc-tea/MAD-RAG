"""
2026/01/12
Qwen2.5-VL MAD-RAG evaluation: OKVQA / EVQA / InfoSeek with RAG + Injection
- Dataset handling, params, and evaluation aligned with llava15/run_mad_rag.py
- Injection logic adapted from Qwen2.5-VL scripts (safe wrapper output mixing)
"""

# ==========================================================
# [PATCH 0] PyTorch Compatibility (MUST BE FIRST)
# ==========================================================
import torch

try:
    torch.is_autocast_enabled("cpu")
except TypeError:
    _original_is_autocast = torch.is_autocast_enabled

    def _patched_is_autocast(device_type=None):
        return _original_is_autocast()

    torch.is_autocast_enabled = _patched_is_autocast
# ==========================================================

import argparse
import json
import os
import re
import string
import types
from typing import Any, List, Union

import numpy as np
from PIL import Image
from torch.nn.functional import softmax
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
)
from qwen_vl_utils import process_vision_info

# ================= 1. Prompt Templates =================

RAG_TEMPLATE = (
    "Given the context, answer the question based on the image.\n"
    "Question: {question}\n"
    "Context:\n"
    "{context}\n"
    "If the context does not help with the question, try to answer it anyway. Do not generate anything but the short answer.\n"
    "Short answer:"
)

RAG_INJECTION_TEMPLATE = (
    "Given the context, answer the question based on the image.\n"
    "Question: {question}\n"
    "Context:\n"
    "{context}\n"
    "Question: {question}\n"
    "If the context does not help with the question, try to answer it anyway. Do not generate anything but the short answer.\n"
    "Short answer:"
)

ZEROSHOT_TEMPLATE = (
    "Answer the question based on the image.\n"
    "Question: {question}\n"
    "Do not generate anything but the short answer.\n"
    "Short answer:"
)

OKVQA_RAG_TEMPLATE = (
    "{question}\n"
    "Context:\n"
    "{context_str}\n"
    "Answer using a single word or phrase."
)
OKVQA_RAG_INJECTION_TEMPLATE = (
    "{question}\n"
    "Context:\n"
    "{context_str}\n"
    "{question}\n"
    "Answer using a single word or phrase."
)
OKVQA_ZEROSHOT_TEMPLATE = (
    "{question}\n"
    "Answer using a single word or phrase."
)

# ================= 3. Injection Logic (Qwen) =================


class InjectionController:
    def __init__(self):
        self.q1_interval = None
        self.q2_start = None
        self.enabled = False
        self.alpha = 0.7


controller = InjectionController()


class AttentionStats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.enabled = False
        self.current_image_range = None
        self.captured_mass = None
        self.has_captured_step0 = False


attn_stats = AttentionStats()


def get_image_token_range(input_ids, processor):
    ids = input_ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    try:
        start = ids.index(vs_id)
        end = ids.index(ve_id, start + 1)
    except ValueError:
        return None
    if end <= start + 1:
        return None
    return (start + 1, end)


def create_attention_wrapper(original_forward, layer_idx, total_layers):
    """
    Safe wrapper for Qwen2.5-VL:
    mixes Q1 features into Q2 during prefill without touching internal M-RoPE.
    """

    def wrapper_forward(self, hidden_states, *args, **kwargs):
        original_output = original_forward(hidden_states, *args, **kwargs)

        if isinstance(original_output, tuple):
            attn_output = original_output[0]
            raw_attn_weights = original_output[1] if len(original_output) > 1 else None
            other_outputs = original_output[1:]
        else:
            attn_output = original_output
            raw_attn_weights = None
            other_outputs = ()

        seq_len = attn_output.shape[1]

        if (
            attn_stats.enabled
            and
            layer_idx == (total_layers - 1)
            and seq_len == 1
            and not attn_stats.has_captured_step0
            and raw_attn_weights is not None
            and attn_stats.current_image_range
        ):
            try:
                current_step_attn = raw_attn_weights[:, :, -1, :].float().detach().cpu()
                k_len = current_step_attn.shape[-1]
                img_s, img_e = attn_stats.current_image_range
                if img_e <= k_len:
                    img_slice = current_step_attn[0, :, img_s:img_e]
                    if torch.isfinite(img_slice).all():
                        img_mass = img_slice.sum(dim=1).mean().item()
                        attn_stats.captured_mass = img_mass if np.isfinite(img_mass) else None
            except Exception:
                attn_stats.captured_mass = None
            attn_stats.has_captured_step0 = True

        if controller.enabled and controller.q1_interval and seq_len > 1:
            q1_s, q1_e = controller.q1_interval
            q2_s = controller.q2_start
            q_len_target = q1_e - q1_s

            if (q2_s + q_len_target) <= seq_len:
                q1_features = attn_output[:, q1_s:q1_e, :].clone()
                q2_features = attn_output[:, q2_s : q2_s + q_len_target, :]

                if not (torch.isnan(q1_features).any() or torch.isinf(q1_features).any()):
                    alpha = controller.alpha
                    mixed_features = (1.0 - alpha) * q2_features + alpha * q1_features
                    attn_output[:, q2_s : q2_s + q_len_target, :] = mixed_features

        if isinstance(original_output, tuple):
            return (attn_output,) + other_outputs
        return attn_output

    return wrapper_forward


def find_token_indices_robust(input_ids_list, question_ids_list):
    """Locates Q1 and Q2 indices with tolerance."""
    seq_len = len(input_ids_list)
    pat_len = len(question_ids_list)
    if pat_len == 0 or seq_len < pat_len:
        return None, None

    found_ranges = []
    tolerance = max(1, int(pat_len * 0.15))

    for i in range(seq_len - pat_len + 1):
        window = input_ids_list[i : i + pat_len]
        mismatches = 0
        for w_tok, q_tok in zip(window, question_ids_list):
            if w_tok != q_tok:
                mismatches += 1
                if mismatches > tolerance:
                    break
        if mismatches <= tolerance:
            found_ranges.append((i, i + pat_len))

    distinct_ranges = []
    if found_ranges:
        distinct_ranges.append(found_ranges[0])
        for r in found_ranges[1:]:
            last_r = distinct_ranges[-1]
            if r[0] >= last_r[1]:
                distinct_ranges.append(r)

    if len(distinct_ranges) < 2:
        return None, None
    return distinct_ranges[0], distinct_ranges[-1]


# ================= 4. InfoSeek Metrics =================
def normalize_answer_infoseek(text: str) -> str:
    def remove_articles(t):
        return re.sub(r"\b(a|an|the)\b", " ", t)

    def white_space_fix(t):
        return " ".join(t.split())

    def remove_punctuation(t):
        return "".join(ch for ch in t if ch not in set(string.punctuation))

    def lowercase(t):
        return t.lower()

    return white_space_fix(remove_articles(remove_punctuation(lowercase(text))))


def exact_match_score_infoseek(prediction: str, ground_truth: str) -> bool:
    return normalize_answer_infoseek(prediction) == normalize_answer_infoseek(ground_truth)


def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    return max(metric_fn(prediction, gt) for gt in ground_truths)


def clean_str_range(text: str) -> str:
    idx_list = [i for i, c in enumerate(text) if c == "-"]
    idx_replace = [i for i in idx_list if i >= 1 and text[i - 1].isdigit()]
    return "".join(" - " if i in idx_replace else c for i, c in enumerate(text))


def process_numerical_answer(string_number: str) -> Union[float, List[float]]:
    string_number = clean_str_range(string_number)
    nums = re.findall(r"[-+]?[.]?[\d]+(?:,\d\d\d)*[\.]?\d*(?:[eE][-+]?\d+)?", string_number)
    nums = [n.replace(",", "").strip(".") for n in nums]
    numerical_numbers = []
    for n in nums:
        try:
            numerical_numbers.append(float(n))
        except Exception:
            pass
    if len(numerical_numbers) > 2:
        numerical_numbers = numerical_numbers[:2]
    if len(numerical_numbers) == 2:
        return sorted(numerical_numbers)
    if len(numerical_numbers) == 1:
        return numerical_numbers[0]
    return [0.0, 0.0]


def in_range(number, range_list):
    return range_list[0] <= number <= range_list[1]


def range_intersection_over_union(x_list, y_list):
    min_1, max_1 = min(x_list), max(x_list)
    min_2, max_2 = min(y_list), max(y_list)
    overlap = max(0.0, min(max_1, max_2) - max(min_1, min_2))
    length_x, length_y = (max_1 - min_1) + 1e-12, (max_2 - min_2) + 1e-12
    denom = (length_x + length_y - overlap)
    return overlap / denom if denom != 0 else 0


def metric_numerical_range(pred, answer, tolerance=0.1):
    answer = list(answer) if isinstance(answer, tuple) else answer
    pred = list(pred) if isinstance(pred, tuple) else pred
    if not isinstance(answer, list):
        answer = [answer * (1 - tolerance), answer * (1 + tolerance)]
    if not isinstance(pred, list):
        return 1 if in_range(pred, answer) else 0
    if answer[0] <= pred[0] <= answer[1] and answer[0] <= pred[1] <= answer[1]:
        return 1
    return 1 if range_intersection_over_union(pred, answer) >= 0.5 - 1e-12 else 0


def evaluate_single_sample_infoseek(prediction: str, ground_truths: List[Any], q_type: str):
    q_type = str(q_type).lower()
    if "time" in q_type:
        return metric_max_over_ground_truths(exact_match_score_infoseek, prediction, ground_truths)
    if "numerical" in q_type:
        pred_val = process_numerical_answer(prediction)
        scores = []
        for gt in ground_truths:
            try:
                gt_val = process_numerical_answer(gt) if isinstance(gt, str) else gt
                scores.append(metric_numerical_range(pred_val, gt_val))
            except Exception:
                scores.append(0)
        return max(scores) if scores else 0
    return metric_max_over_ground_truths(exact_match_score_infoseek, prediction, ground_truths)


# ================= 5. OKVQA / EVQA Metrics =================
_PUNCTUATION_CHARACTERS = string.punctuation + "\u2018\u2019\u00b4`_"
_DIGIT_MAP = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "entailment": "yes",
    "true": "yes",
    "contradiction": "no",
    "false": "no",
}
_CONTRACTIONS = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldve": "could've",
    "couldnt": "couldn't",
    "couldn'tve": "couldn't've",
    "couldnt've": "couldn't've",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hadnt've": "hadn't've",
    "hadn'tve": "hadn't've",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hed've": "he'd've",
    "he'dve": "he'd've",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "Id've": "I'd've",
    "I'dve": "I'd've",
    "Im": "I'm",
    "Ive": "I've",
    "isnt": "isn't",
    "itd": "it'd",
    "itd've": "it'd've",
    "it'dve": "it'd've",
    "itll": "it'll",
    "let's": "let's",
    "maam": "ma'am",
    "mightnt": "mightn't",
    "mightnt've": "mightn't've",
    "mightn'tve": "mightn't've",
    "mightve": "might've",
    "mustnt": "mustn't",
    "mustve": "must've",
    "neednt": "needn't",
    "notve": "not've",
    "oclock": "o'clock",
    "oughtnt": "oughtn't",
    "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at",
    "'ow'sat": "'ow's'at",
    "shant": "shan't",
    "shed've": "she'd've",
    "she'dve": "she'd've",
    "she's": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've",
    "somebody'd": "somebodyd",
    "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll",
    "somebodys": "somebody's",
    "someoned": "someone'd",
    "someoned've": "someone'd've",
    "someone'dve": "someone'd've",
    "someonell": "someone'll",
    "someones": "someone's",
    "somethingd": "something'd",
    "somethingd've": "something'd've",
    "something'dve": "something'd've",
    "somethingll": "something'll",
    "thats": "that's",
    "thered": "there'd",
    "thered've": "there'd've",
    "there'dve": "there'd've",
    "therere": "there're",
    "theres": "there's",
    "theyd": "they'd",
    "theyd've": "they'd've",
    "they'dve": "they'd've",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "twas": "'twas",
    "wasnt": "wasn't",
    "wed've": "we'd've",
    "we'dve": "we'd've",
    "weve": "we've",
    "werent": "weren't",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whens": "when's",
    "whered": "where'd",
    "wheres": "where's",
    "whereve": "where've",
    "whod": "who'd",
    "whod've": "who'd've",
    "who'dve": "who'd've",
    "wholl": "who'll",
    "whos": "who's",
    "whove": "who've",
    "whyll": "why'll",
    "whyre": "why're",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've",
    "yall": "y'all",
    "yall'll": "y'all'll",
    "y'allll": "y'all'll",
    "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've",
    "youd": "you'd",
    "youd've": "you'd've",
    "you'dve": "you'd've",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}


def preprocess_answer(answer):
    if answer is None:
        return ""
    answer = str(answer)

    def remove_articles(s):
        return re.sub(r"\b(the answer is|a|an|the)\b", " ", s)

    def replace_punctuation(s):
        to_replace = set(_PUNCTUATION_CHARACTERS)
        return "".join("" if c in to_replace else c for c in s)

    def white_space_fix(s):
        return " ".join(s.split())

    def standarize_digits_and_contractions(s):
        output = []
        for w in s.split():
            w = _DIGIT_MAP.get(w, w)
            w = _CONTRACTIONS.get(w, w)
            output.append(w)
        return " ".join(output)

    answer = answer.lower().replace("\n", " ").replace("\t", " ").strip()
    answer = replace_punctuation(answer)
    answer = remove_articles(answer)
    answer = standarize_digits_and_contractions(answer)
    answer = white_space_fix(answer)
    return answer


class BEMEvaluator:
    def __init__(self, device="cuda"):
        self.model_name = "kortukov/answer-equivalence-bem"
        print(f"Loading PyTorch BEM Model: {self.model_name}...")
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device)
        self.model.eval()
        print("BEM Model loaded.")

    def compute_score(self, prediction, reference, question):
        text_pair = f"{reference} {self.tokenizer.sep_token} {question}"
        inputs = self.tokenizer(
            text=prediction,
            text_pair=text_pair,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = softmax(outputs.logits, dim=1)
            score = probs[0][1].item()
        return score


def evaluate_with_bem(prediction, ground_truths, question, bem_evaluator):
    if not ground_truths:
        return 0.0
    pred_norm = preprocess_answer(prediction)
    for gt in ground_truths:
        if pred_norm == preprocess_answer(gt):
            return 1.0
    if bem_evaluator is not None:
        max_bem_score = 0.0
        for gt in ground_truths:
            score = bem_evaluator.compute_score(prediction, gt, question)
            if score > max_bem_score:
                max_bem_score = score
        if max_bem_score > 0.5:
            return 1.0
    return 0.0


def is_match(prediction, ground_truth):
    if not prediction or not ground_truth:
        return False
    pred = str(prediction).lower().strip()
    gt = str(ground_truth).lower().strip()
    pred = pred.replace("-", " ")
    gt = gt.replace("-", " ")
    pred = " ".join(pred.split())
    gt = " ".join(gt.split())
    if pred == gt:
        return True
    if (pred + "s" == gt) or (gt + "s" == pred):
        return True
    if (pred + "es" == gt) or (gt + "es" == pred):
        return True
    return False


def calculate_vqa_score(prediction, ground_truths):
    match_count = 0
    for gt in ground_truths:
        if is_match(prediction, gt):
            match_count += 1
    score = min(match_count / 3.0, 1.0)
    return round(score, 2)


# ================= 6. Dataset & DataLoader =================


def process_context_chunks(passage_list: Union[List[str], str], top_k: int = 3) -> str:
    if not passage_list:
        return ""
    if isinstance(passage_list, str):
        passage_list = [passage_list]

    formatted_chunks = []
    for chunk in passage_list:
        if len(formatted_chunks) >= top_k:
            break
        if not isinstance(chunk, str):
            continue
        parts = chunk.split(" content: ", 1)
        if len(parts) > 1:
            real_content = parts[1].strip()
        else:
            parts_alt = chunk.split("content:", 1)
            real_content = parts_alt[1].strip() if len(parts_alt) > 1 else chunk.strip()
        if real_content:
            formatted_chunks.append(f"## {real_content}")

    return "\n".join(formatted_chunks)


class InfoSeekDataset(Dataset):
    def __init__(self, data_path, image_root, use_rag=False, top_k: int = 3):
        self.image_root = image_root
        self.use_rag = use_rag
        self.top_k = top_k
        self.data = []

        print(f"Loading InfoSeek data: {data_path}")
        with open(data_path, "r", encoding="utf-8") as f:
            try:
                self.data = json.load(f)
            except json.JSONDecodeError:
                f.seek(0)
                self.data = [json.loads(line) for line in f if line.strip()]

        if os.path.exists(self.image_root):
            self.subfolders = [
                d for d in os.listdir(self.image_root) if os.path.isdir(os.path.join(self.image_root, d))
            ]
        else:
            self.subfolders = []
        self.path_cache = {}
        self.valid_extensions = [".jpg", ".JPEG", ".jpeg", ".JPG", ".png"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        q_id = item.get("data_id") or item.get("question_id") or str(idx)
        question_text = item.get("question", "")
        ground_truths = item.get("answer", [])
        q_type = item.get("question_type") or item.get("type", "entity")

        context_text = ""
        if self.use_rag:
            raw_passages = item.get("passage_text") or item.get("context") or item.get("retrieved_doc")
            context_text = process_context_chunks(raw_passages, self.top_k)

        image_id = item.get("real_image_path", "")
        final_img_path = None

        if image_id in self.path_cache:
            final_img_path = self.path_cache[image_id]
        elif image_id:
            found = False
            for folder in self.subfolders:
                if found:
                    break
                for ext in self.valid_extensions:
                    test_path = os.path.join(self.image_root, folder, image_id + ext)
                    if os.path.exists(test_path):
                        final_img_path = test_path
                        self.path_cache[image_id] = final_img_path
                        found = True
                        break

        if final_img_path:
            try:
                image = Image.open(final_img_path).convert("RGB")
            except Exception:
                image = Image.new("RGB", (224, 224), color="black")
        else:
            image = Image.new("RGB", (224, 224), color="black")

        return {
            "question_id": q_id,
            "raw_question": question_text,
            "answers": ground_truths,
            "question_type": q_type,
            "context": context_text,
            "image": image,
        }


class OKVQADataset(Dataset):
    def __init__(self, file_path, image_root):
        self.image_root = image_root
        print(f"Loading OKVQA dataset: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                self.data = json.load(f)
                if isinstance(self.data, dict) and "data" in self.data:
                    self.data = self.data["data"]
            except json.JSONDecodeError:
                f.seek(0)
                self.data = [json.loads(line) for line in f if line.strip()]
        print(f"Total OKVQA samples: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        rel_path = item.get("image_path", "")
        image_path = os.path.join(self.image_root, rel_path)
        if os.path.exists(image_path):
            try:
                image = Image.open(image_path).convert("RGB")
            except Exception:
                image = Image.new("RGB", (224, 224), color="black")
        else:
            image = Image.new("RGB", (224, 224), color="black")

        question = item.get("question", "")
        ground_truths = item.get("answer", [])
        if not isinstance(ground_truths, list):
            ground_truths = [ground_truths]

        context = item.get("passage_text") or item.get("context") or ""

        return {
            "question_id": item.get("question_id", str(index)),
            "raw_question": question,
            "answers": ground_truths,
            "question_type": "default",
            "context": context,
            "image": image,
        }


class EVQADataset(Dataset):
    def __init__(self, data_file_path, image_root, top_k: int = 3):
        print(f"Loading EVQA dataset: {data_file_path}")
        self.image_root = image_root
        self.top_k = top_k
        self.data = []
        with open(data_file_path, "r", encoding="utf-8") as f:
            try:
                self.data = json.load(f)
            except json.JSONDecodeError:
                f.seek(0)
                self.data = [json.loads(line) for line in f if line.strip()]
        print(f"Total EVQA samples: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        question = item.get("question", "")
        ground_truths = item.get("answer", [])
        if not isinstance(ground_truths, list):
            ground_truths = [ground_truths]

        rel_path = item.get("image_path", "")
        img_path = os.path.join(self.image_root, rel_path)
        if os.path.exists(img_path):
            try:
                image = Image.open(img_path).convert("RGB")
            except Exception:
                image = Image.new("RGB", (224, 224), color="black")
        else:
            image = Image.new("RGB", (224, 224), color="black")

        raw_passages = item.get("passage_text") or item.get("context") or item.get("retrieved_doc")
        context = process_context_chunks(raw_passages, self.top_k)

        return {
            "question_id": item.get("question_id", str(index)),
            "raw_question": question,
            "answers": ground_truths,
            "question_type": "default",
            "context": context,
            "image": image,
        }


def collate_fn(batch):
    out = {}
    for k in batch[0].keys():
        out[k] = [b[k] for b in batch]
    return out


# ================= 7. Inference Logic (Qwen) =================


def generate_single(
    model,
    processor,
    image,
    question,
    context,
    device,
    use_rag=False,
    max_new_tokens=20,
    enable_injection=False,
    injection_alpha=0.7,
    rag_template=RAG_TEMPLATE,
    rag_injection_template=RAG_INJECTION_TEMPLATE,
    zeroshot_template=ZEROSHOT_TEMPLATE,
):
    if use_rag:
        if enable_injection:
            text_content = rag_injection_template.format(question=question, context=context, context_str=context)
        else:
            text_content = rag_template.format(question=question, context=context, context_str=context)
    else:
        text_content = zeroshot_template.format(question=question, context=context, context_str=context)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": text_content},
            ],
        }
    ]

    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text_input],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)

    compute_attn_ratio = False
    attn_stats.reset()
    attn_stats.enabled = compute_attn_ratio
    if compute_attn_ratio:
        attn_stats.current_image_range = get_image_token_range(inputs.input_ids, processor)

    if enable_injection and use_rag:
        q_tokens = processor.tokenizer(question, add_special_tokens=False).input_ids
        full_input_ids = inputs.input_ids[0].tolist()
        q1_range, q2_range = find_token_indices_robust(full_input_ids, q_tokens)
        if q1_range and q2_range:
            controller.q1_interval = q1_range
            controller.q2_start = q2_range[0]
            controller.enabled = True
            controller.alpha = injection_alpha
        else:
            controller.enabled = False
    else:
        controller.enabled = False

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=True,
            output_scores=False,
            output_attentions=compute_attn_ratio,
        )

    controller.enabled = False

    input_len = inputs.input_ids.shape[1]
    generated_ids = outputs.sequences[:, input_len:]
    pred_text = processor.decode(generated_ids[0], skip_special_tokens=True).strip()
    return pred_text, attn_stats.captured_mass if compute_attn_ratio else None


def generate_batch(
    model,
    processor,
    images,
    questions,
    contexts,
    device,
    use_rag=False,
    max_new_tokens=20,
    enable_injection=False,
    injection_alpha=0.7,
    rag_template=RAG_TEMPLATE,
    rag_injection_template=RAG_INJECTION_TEMPLATE,
    zeroshot_template=ZEROSHOT_TEMPLATE,
):
    preds = []
    attn_ratios = []
    for image, question, context in zip(images, questions, contexts):
        pred, attn_ratio = generate_single(
            model=model,
            processor=processor,
            image=image,
            question=question,
            context=context,
            device=device,
            use_rag=use_rag,
            max_new_tokens=max_new_tokens,
            enable_injection=enable_injection,
            injection_alpha=injection_alpha,
            rag_template=rag_template,
            rag_injection_template=rag_injection_template,
            zeroshot_template=zeroshot_template,
        )
        preds.append(pred)
        attn_ratios.append(attn_ratio)
    return preds, attn_ratios


def save_results_to_file(results, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    tmp_filename = filename + ".tmp"
    with open(tmp_filename, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    os.replace(tmp_filename, filename)


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "t"}:
        return True
    if text in {"0", "false", "no", "n", "f"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


# ================= 8. Main =================
def build_output_path(
    dataset, model_name, mode_str, inj_str, start_idx, end_idx, top_k_chunks, injection_alpha, output_dir
):
    end_tag = "end" if end_idx is None else end_idx
    alpha_tag = str(injection_alpha).replace(".", "")
    return (
        f"{output_dir}/{model_name}_{dataset}_{mode_str}{inj_str}_top{top_k_chunks}_alpha{alpha_tag}_"
        f"{start_idx}_{end_tag}.json"
    )
    # return (
        # f"{output_dir}/{model_name}_{dataset}_{mode_str}{inj_str}_rebuttal_rag_repeat_{start_idx}_{end_tag}.json"
    # )


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

    def resolve_path(path):
        if path is None or os.path.isabs(path):
            return path
        return os.path.abspath(os.path.join(repo_root, path))

    parser = argparse.ArgumentParser(description="Qwen2.5-VL Evaluation (InfoSeek / OKVQA / EVQA)")
    parser.add_argument("--dataset", type=str, default="okvqa", choices=["infoseek", "okvqa", "evqa"])
    parser.add_argument("--start", type=int, default=0, help="Start index")
    parser.add_argument("--end", type=int, default=None, help="End index (exclusive)")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="Model path")
    parser.add_argument("--use_rag", default=True, help="Enable RAG (Context)")
    parser.add_argument("--enable_injection", default=True, help="Enable Attention Injection")
    parser.add_argument("--injection_alpha", type=float, default=0.5, help="Alpha for attention injection")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (injection uses 1)")
    parser.add_argument("--max_new_tokens", type=int, default=20, help="Max new tokens")
    parser.add_argument("--save_interval", type=int, default=20, help="Save interval")
    parser.add_argument("--top_k_chunks", type=int, default=3, help="Top K context chunks")
    parser.add_argument("--dataset_dir", type=str, default="dataset", help="Directory containing JSONL files")
    parser.add_argument("--okvqa_file_path", type=str, default="dataset/okvqa_test_best_of_n.jsonl", help="OKVQA JSONL file")
    parser.add_argument("--okvqa_image_root", type=str, default="images/okvqa", help="OKVQA image root")
    parser.add_argument("--evqa_file_path", type=str, default="dataset/evqa_test.jsonl", help="EVQA JSONL file")
    parser.add_argument("--evqa_image_root", type=str, default="images/evqa", help="EVQA image root")
    parser.add_argument("--infoseek_file_path", type=str, default="dataset/infoseek_processed_test.jsonl", help="InfoSeek JSONL file")
    parser.add_argument("--infoseek_image_root", type=str, default="images/infoseek", help="InfoSeek image root")
    parser.add_argument("--output_dir", type=str, default="output/Qwen25vl", help="Output directory")
    parser.add_argument("--attn_implementation", type=str, default="sdpa", choices=["eager", "sdpa", "flash_attention_2"], help="Attention implementation (eager required for attention weights)")
    parser.add_argument("--torch_dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"], help="Model dtype")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()

    args.dataset_dir = resolve_path(args.dataset_dir)
    args.okvqa_file_path = resolve_path(args.okvqa_file_path)
    args.okvqa_image_root = resolve_path(args.okvqa_image_root)
    args.evqa_file_path = resolve_path(args.evqa_file_path)
    args.evqa_image_root = resolve_path(args.evqa_image_root)
    args.infoseek_file_path = resolve_path(args.infoseek_file_path)
    args.infoseek_image_root = resolve_path(args.infoseek_image_root)
    args.output_dir = resolve_path(args.output_dir)

    dataset_name = args.dataset
    start_idx = args.start
    end_idx = args.end
    model_path = args.model_path
    use_rag = parse_bool(args.use_rag)
    enable_injection = parse_bool(args.enable_injection)
    injection_alpha = args.injection_alpha
    batch_size = args.batch_size
    max_new_tokens = args.max_new_tokens
    save_interval = args.save_interval
    top_k_chunks = args.top_k_chunks
    output_dir = args.output_dir
    model_name = os.path.basename(model_path)
    attn_implementation = args.attn_implementation

    if enable_injection and not use_rag:
        print("Error: --enable_injection requires --use_rag. Aborting.")
        return
    if enable_injection and batch_size != 1:
        print("Warning: Injection currently supports batch_size=1. Resetting to 1.")
        batch_size = 1

    mode_str = "rag" if use_rag else "zeroshot"
    inj_str = f"_inject{injection_alpha}" if (use_rag and enable_injection) else ""
    output_json_file = build_output_path(
        dataset_name, model_name, mode_str, inj_str, start_idx, end_idx, top_k_chunks, injection_alpha, output_dir
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 40)
    print(f"Dataset: {dataset_name}")
    print(f"Mode: {'RAG' if use_rag else 'Zero-shot'}")
    print(f"Injection: {enable_injection} (Alpha={injection_alpha})")
    print(f"Batch Size: {batch_size}")
    print(f"Output: {output_json_file}")
    print(f"Config: TopK={top_k_chunks}, MaxTokens={max_new_tokens}, SaveEvery={save_interval}")
    if dataset_name == "infoseek":
        print(f"Dataset file: {args.infoseek_file_path}")
        print(f"Image root: {args.infoseek_image_root}")
    elif dataset_name == "okvqa":
        print(f"Dataset file: {args.okvqa_file_path}")
        print(f"Image root: {args.okvqa_image_root}")
    elif dataset_name == "evqa":
        print(f"Dataset file: {args.evqa_file_path}")
        print(f"Image root: {args.evqa_image_root}")
    print("=" * 40)

    results = []
    finished_ids = set()
    attn_ratio_values = []

    if os.path.exists(output_json_file):
        try:
            with open(output_json_file, "r", encoding="utf-8") as f:
                results = json.load(f)
            for r in results:
                finished_ids.add(r["question_id"])
            if results:
                print(f"Resuming: found {len(results)} finished samples.")
        except Exception as exc:
            print(f"Failed to load existing results: {exc}")

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    print(f"Loading Model: {model_path}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=dtype_map[args.torch_dtype],
        device_map="auto",
        attn_implementation=attn_implementation,
    )
    processor = AutoProcessor.from_pretrained(model_path)
    if hasattr(processor, "tokenizer") and processor.tokenizer:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    print("Applying attention wrapper...")
    patched_count = 0
    total_layers = len(model.model.language_model.layers)
    for i, layer in enumerate(model.model.language_model.layers):
        if hasattr(layer, "self_attn"):
            original_method = layer.self_attn.forward
            wrapped_method = types.MethodType(
                create_attention_wrapper(original_method, i, total_layers), layer.self_attn
            )
            layer.self_attn.forward = wrapped_method
            patched_count += 1
    print(f"Wrapped {patched_count} layers.")

    bem_evaluator = None
    if dataset_name == "okvqa":
        rag_template = OKVQA_RAG_TEMPLATE
        rag_injection_template = OKVQA_RAG_INJECTION_TEMPLATE
        zeroshot_template = OKVQA_ZEROSHOT_TEMPLATE
    else:
        rag_template = RAG_TEMPLATE
        rag_injection_template = RAG_INJECTION_TEMPLATE
        zeroshot_template = ZEROSHOT_TEMPLATE

    if dataset_name == "infoseek":
        full_dataset = InfoSeekDataset(
            args.infoseek_file_path, args.infoseek_image_root, use_rag=use_rag, top_k=top_k_chunks
        )
    elif dataset_name == "okvqa":
        full_dataset = OKVQADataset(args.okvqa_file_path, args.okvqa_image_root)
    elif dataset_name == "evqa":
        full_dataset = EVQADataset(args.evqa_file_path, args.evqa_image_root, top_k=top_k_chunks)
        bem_device = "cuda" if torch.cuda.is_available() else "cpu"
        bem_evaluator = BEMEvaluator(device=bem_device)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    total_len = len(full_dataset)
    end_idx = min(end_idx if end_idx is not None else total_len, total_len)
    print(f"Processing Range: [{start_idx} : {end_idx}]")

    indices = list(range(start_idx, end_idx))
    dataset = Subset(full_dataset, indices)
    dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=False, num_workers=4)

    print("Start Inference...")
    new_count = 0

    for batch in tqdm(dataloader):
        q_ids = batch["question_id"]
        keep_indices = [i for i, qid in enumerate(q_ids) if qid not in finished_ids]
        if not keep_indices:
            continue

        images = [batch["image"][i] for i in keep_indices]
        questions = [batch["raw_question"][i] for i in keep_indices]
        contexts = [batch["context"][i] for i in keep_indices]
        gts_list = [batch["answers"][i] for i in keep_indices]
        q_types = [batch["question_type"][i] for i in keep_indices]
        kept_qids = [q_ids[i] for i in keep_indices]

        pred_texts, attn_ratios = generate_batch(
            model,
            processor,
            images,
            questions,
            contexts,
            model.device if hasattr(model, "device") else "cuda",
            use_rag=use_rag,
            max_new_tokens=max_new_tokens,
            enable_injection=enable_injection,
            injection_alpha=injection_alpha,
            rag_template=rag_template,
            rag_injection_template=rag_injection_template,
            zeroshot_template=zeroshot_template,
        )

        for idx, (qid, q, ctx, pred, gt, qtype) in enumerate(
            zip(kept_qids, questions, contexts, pred_texts, gts_list, q_types)
        ):
            pred_eval = (pred or "").replace(".", "").replace("\u3002", "").strip()
            if dataset_name == "infoseek":
                score = evaluate_single_sample_infoseek(pred_eval, gt, qtype)
            elif dataset_name == "okvqa":
                score = calculate_vqa_score(pred_eval, gt)
            elif dataset_name == "evqa":
                score = evaluate_with_bem(pred_eval, gt, q, bem_evaluator)
            else:
                score = 0.0

            ratio_val = attn_ratios[idx] if attn_ratios and idx < len(attn_ratios) else None
            if ratio_val is not None:
                attn_ratio_values.append(ratio_val)
            results.append(
                {
                    "question_id": qid,
                    "question": q,
                    "question_type": qtype,
                    "context": ctx if use_rag else None,
                    "prediction": pred,
                    "score": score,
                    "ground_truths": gt,
                    "image_attn_ratio_last_layer": ratio_val,
                }
            )
            finished_ids.add(qid)
            new_count += 1

            if new_count <= 1:
                print(f"\n[Q]: {q}")
                print(f"[Ctx Preview]: {ctx[:100]}...")
                ratio_str = f"{ratio_val:.4f}" if ratio_val is not None else "null"
                print(f"[Pred]: {pred} | [GT]: {gt} | [Score]: {score} | ImgAttn: {ratio_str}")

        if new_count % save_interval == 0:
            save_results_to_file(results, output_json_file)
            torch.cuda.empty_cache()

    save_results_to_file(results, output_json_file)

    print("\n" + "=" * 50)
    print(f"{dataset_name.upper()} Eval Report")
    total_score = sum([r["score"] for r in results]) / len(results) if results else 0
    print(f"Overall Accuracy: {total_score * 100:.2f}%")
    if attn_ratio_values:
        avg_ratio = float(np.mean(attn_ratio_values))
        print(f"Avg image-attn ratio (last layer, step 0): {avg_ratio:.4f}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
