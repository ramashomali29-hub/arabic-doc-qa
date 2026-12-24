"""Step 2: fine-tune the embedding model on (question, passage) pairs, in plain PyTorch.

    python finetune/train.py

The loss is contrastive (InfoNCE): in each batch a question must be closer to its own passage than
to every other passage, including a "hard" one that shares many words but belongs to another article.
After every epoch the model is measured on validation questions, and only the best version is saved.
The test questions are not used here.
"""
import argparse
import copy
import random
import time

import common
import torch
import torch.nn.functional as F
from rank_bm25 import BM25Plus
from sentence_transformers import SentenceTransformer

from textutil import search_words


def split_validation(pairs, share=0.12, seed=7):
    pairs = pairs[:]
    random.Random(seed).shuffle(pairs)
    n = max(1, int(len(pairs) * share))
    return pairs[n:], pairs[:n]


def hard_passages(pairs, chunks, top=5):
    """For each pair, passages of other articles that share the most words with the question."""
    texts = [c.page_content for c in chunks]
    index = BM25Plus([search_words(t) for t in texts])
    result = []
    for p in pairs:
        scores = index.get_scores(search_words(p["question"]))
        ranked = sorted(range(len(texts)), key=lambda i: -scores[i])
        result.append([texts[i] for i in ranked if chunks[i].metadata["article"] != p["article"]][:top])
    return result


def batches(pairs, size, rng):
    """Batches in which every article appears once, so no 'wrong' passage is really a right one."""
    waiting = list(range(len(pairs)))
    rng.shuffle(waiting)
    while waiting:
        batch, used, rest = [], set(), []
        for i in waiting:
            if len(batch) < size and pairs[i]["article"] not in used:
                batch.append(i)
                used.add(pairs[i]["article"])
            else:
                rest.append(i)
        waiting = rest
        if len(batch) > 1:  # one pair alone has nothing to compare with
            yield batch


def embed(model, texts, device):
    """Token ids -> transformer -> mean pooling -> unit length. Gradients flow through it."""
    features = {k: v.to(device) if hasattr(v, "to") else v for k, v in model.preprocess(texts).items()}
    return F.normalize(model(features)["sentence_embedding"], dim=1)


def contrastive_loss(questions, passages, hard, temperature):
    """questions[i] belongs to passages[i]; every other passage in the batch is a wrong answer."""
    candidates = torch.cat([passages, hard])
    logits = questions @ candidates.T / temperature
    return F.cross_entropy(logits, torch.arange(len(questions), device=questions.device))


@torch.no_grad()
def mean_reciprocal_rank(model, pairs, chunks):
    """1.0 if the right article is always first, 0.5 if it is always second, and so on."""
    model.eval()
    passages = model.encode([c.page_content for c in chunks], normalize_embeddings=True, convert_to_tensor=True)
    questions = model.encode([p["question"] for p in pairs], normalize_embeddings=True, convert_to_tensor=True)
    total = 0
    for p, scores in zip(pairs, questions @ passages.T):
        order = list(dict.fromkeys(chunks[i].metadata["article"] for i in scores.argsort(descending=True).tolist()))
        total += 1 / (order.index(p["article"]) + 1)
    return total / len(pairs)


def train(model, pairs, chunks, epochs, batch_size, lr, temperature=0.05, seed=7, log=print):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = model.device
    training, validation = split_validation(pairs, seed=seed)
    hard = hard_passages(training, chunks)
    log(f"{len(training)} training and {len(validation)} validation questions, on {device}")

    # the word table holds most of the weights and covers 50 languages: freezing it is faster and safer
    for name, parameter in model.named_parameters():
        parameter.requires_grad = "word_embeddings" not in name
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=lr, weight_decay=0.01)
    total_steps = epochs * len(list(batches(training, batch_size, random.Random(seed))))
    warmup = max(1, total_steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup))))

    best_score, best = mean_reciprocal_rank(model, validation, chunks), copy.deepcopy(model.state_dict())
    log(f"before training: validation MRR {best_score:.3f}")
    history = [{"epoch": 0, "validation_mrr": round(best_score, 4)}]
    for epoch in range(1, epochs + 1):
        model.train()
        start, losses = time.time(), []
        for batch in batches(training, batch_size, rng):
            loss = contrastive_loss(
                embed(model, [training[i]["question"] for i in batch], device),
                embed(model, [training[i]["passage"] for i in batch], device),
                embed(model, [rng.choice(hard[i]) for i in batch], device), temperature)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
            if len(losses) % 10 == 0:
                log(f"  epoch {epoch}, step {len(losses)}, loss {sum(losses[-10:]) / 10:.3f}")
        score = mean_reciprocal_rank(model, validation, chunks)
        history.append({"epoch": epoch, "loss": round(sum(losses) / len(losses), 4), "validation_mrr": round(score, 4)})
        log(f"epoch {epoch}: loss {history[-1]['loss']:.3f}, validation MRR {score:.3f}, "
            f"{(time.time() - start) / 60:.1f} min")
        if score > best_score:
            best_score, best = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5)
    args = p.parse_args()

    data = common.read_json(common.QUESTIONS)
    held_out = set(common.read_json(common.TESTS)["held_out_articles"])
    assert not held_out & {r["article"] for r in data["pairs"]}, "held-out articles in the training data"
    model = SentenceTransformer(common.BASE_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
    model.max_seq_length = common.MAX_TOKENS
    history = train(model, data["pairs"], common.law_chunks(), args.epochs, args.batch_size, args.lr)
    model.save(common.TUNED_MODEL)
    common.write_json(common.TUNED_MODEL + "/training_history.json", {**vars(args), "history": history})
    print("Saved", common.TUNED_MODEL)


if __name__ == "__main__":
    main()
