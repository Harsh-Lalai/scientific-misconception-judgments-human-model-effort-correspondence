from imports import *
from functools import lru_cache

import statsmodels.api as sm

try:
    import spacy
except ImportError as exc:
    raise ImportError(
        "The evaluation script requires spaCy for Appendix A.6. "
        "Install it with: pip install spacy && python -m spacy download en_core_web_sm"
    ) from exc

# ── Configuration ─────────────────────────────────────────────────────────────
# Passed via command line: python eval_results.py --model <name> --prompt <style>

# Human reaction-time CSV for rt_regression output (Shtulman_Valcarcel only).
RT_FILE = Path("Response_times_shtulman.csv")
SHTULMAN_KEY = "Shtulman_Valcarcel"


# ── Data Loading ──────────────────────────────────────────────────────────────
def load_merged_generations(model: str, prompt: str) -> dict:
    """
    Load the merged generations JSON file for a given model and prompt style.
    Expects a file named merged_generations_{model}_{prompt}.json in the current directory.
    Raises FileNotFoundError if the file does not exist.
    """
    path = Path(f"merged_generations_{model}_{prompt}.json")
    if not path.exists():
        raise FileNotFoundError(f"Merged file not found: {path}")
    with path.open() as f:
        return json.load(f)


def normalize_id(k) -> str:
    """Normalise a JSON key to a canonical integer string (e.g. '1.0' -> '1')."""
    try:
        return str(int(float(str(k).strip())))
    except Exception:
        return str(k).strip()


def load_response_times(path: Path) -> dict:
    """Load human reaction times. Returns {id_str: rt_ms}."""
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    result = {}
    for _, row in df.iterrows():
        nid = normalize_id(row["Index"])
        rt = pd.to_numeric(row["Response_time_human(ms)"], errors="coerce")
        if pd.notna(rt):
            result[nid] = float(rt)
    return result


# ── Entry Parsing ─────────────────────────────────────────────────────────────
def normalize_pred(value) -> bool | None:
    """
    Convert a raw generation string ('true' or 'false') to a Python bool.
    Returns None if the value is not a valid true/false string.
    """
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in {"true", "false"}:
            return lower == "true"
    return None


def evaluate_dataset(entries: dict):
    """Extract (y_true, y_pred, thinking_tokens, confidence, ids) from a dataset dict."""
    y_true, y_pred, tokens, conf, ids = [], [], [], [], []
    for key, entry in entries.items():
        gt = entry.get("ground_truth")
        pred = normalize_pred(entry.get("generation"))
        if pred is None or gt is None:
            continue
        y_true.append(bool(gt))
        y_pred.append(pred)
        t = entry.get("thinking_tokens", 0)
        c = entry.get("confidence", 0.0)
        tokens.append(float(t) if isinstance(t, (int, float)) else 0.0)
        conf.append(float(c) if isinstance(c, (int, float)) else 0.0)
        ids.append(normalize_id(key))
    return y_true, y_pred, tokens, conf, ids


def evaluate_potential_answer(entries: dict):
    """For Ablation_Prompt: collect potential-answer labels and count final-answer flips."""
    pt, pp, flips = [], [], 0
    for entry in entries.values():
        final = normalize_pred(entry.get("generation"))
        potential = normalize_pred(entry.get("potential_answer"))
        if final is not None and potential is not None and final != potential:
            flips += 1
        gt = entry.get("ground_truth")
        if gt is None or potential is None:
            continue
        pt.append(bool(gt))
        pp.append(potential)
    return pt, pp, flips


# ── Appendix A.5: Standardized Thinking-Token Counts ────────────────────────
def zscore_rows(subset_rows: list[dict], overall_rows: list[dict]) -> list[dict]:
    """Return mean within-model token z-scores by correctness."""
    rows = overall_rows
    if not rows:
        return []

    tokens = np.array([row["thinking_tokens"] for row in rows], dtype=float)
    mean = float(tokens.mean())
    std = float(tokens.std(ddof=0))
    for row in rows:
        row["z_score"] = 0.0 if std == 0 else (row["thinking_tokens"] - mean) / std

    output = []
    for subset in sorted({row["subset"] for row in rows} | {"OVERALL"}):
        subset_data = rows if subset == "OVERALL" else [
            row for row in rows if row["subset"] == subset
        ]
        correct = [row["z_score"] for row in subset_data if row["correct"]]
        incorrect = [row["z_score"] for row in subset_data if not row["correct"]]
        output.append({
            "subset": subset,
            "total_samples": len(subset_data),
            "n_correct": len(correct),
            "n_incorrect": len(incorrect),
            "mean_zscore_correct": np.mean(correct) if correct else np.nan,
            "mean_zscore_incorrect": np.mean(incorrect) if incorrect else np.nan,
            "mean_thinking_tokens_correct": (
                np.mean([row["thinking_tokens"] for row in subset_data if row["correct"]])
                if correct else np.nan
            ),
            "mean_thinking_tokens_incorrect": (
                np.mean([row["thinking_tokens"] for row in subset_data if not row["correct"]])
                if incorrect else np.nan
            ),
        })
    return output


def build_zscore_rows(data: dict) -> list[dict]:
    rows = []
    for subset, entries in data.items():
        for key, entry in entries.items():
            pred = normalize_pred(entry.get("generation"))
            gt = entry.get("ground_truth")
            tokens = pd.to_numeric(entry.get("thinking_tokens"), errors="coerce")
            if pred is None or gt is None or pd.isna(tokens):
                continue
            rows.append({
                "subset": subset,
                "item_id": normalize_id(key),
                "thinking_tokens": float(tokens),
                "correct": bool(gt) == pred,
            })
    return zscore_rows([], rows)


# ── Appendix A.6: Item-Level Difficulty Regression ──────────────────────────
DIFFICULTY_PREDICTORS = [
    "flesch_kincaid_grade",
    "mean_dependency_distance",
    "dependency_tree_depth",
    "clause_count",
    "negation_present",
]
_NLP = None


def get_nlp():
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load("en_core_web_sm")
        except OSError as exc:
            raise OSError(
                "spaCy model 'en_core_web_sm' is not installed. "
                "Install it with: python -m spacy download en_core_web_sm"
            ) from exc
    return _NLP


def count_syllables(word: str) -> int:
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 0
    if len(word) <= 3:
        return 1
    count = 0
    previous_vowel = False
    for char in word:
        is_vowel = char in "aeiouy"
        if is_vowel and not previous_vowel:
            count += 1
        previous_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def dependency_depth(token) -> int:
    depth = 0
    current = token
    visited = set()
    while current.head != current and current.i not in visited:
        visited.add(current.i)
        depth += 1
        current = current.head
    return depth


@lru_cache(maxsize=None)
def compute_statement_features(statement: str) -> dict:
    doc = get_nlp()(statement.strip())
    words = [token for token in doc if not token.is_space and not token.is_punct]
    word_count = len(words)
    sentence_count = max(1, len(list(doc.sents)))
    syllables = sum(count_syllables(token.text) for token in words)
    dependency_distances = [
        abs(token.i - token.head.i) for token in words if token.dep_ != "ROOT"
    ]
    clause_dependencies = {"ROOT", "advcl", "acl", "ccomp", "xcomp", "relcl", "parataxis"}
    return {
        "flesch_kincaid_grade": (
            0.39 * (word_count / sentence_count)
            + 11.8 * (syllables / word_count if word_count else 0)
            - 15.59
            if word_count else 0.0
        ),
        "mean_dependency_distance": (
            np.mean(dependency_distances) if dependency_distances else 0.0
        ),
        "dependency_tree_depth": max(
            (dependency_depth(token) for token in words), default=0
        ),
        "clause_count": max(
            1, sum(token.dep_ in clause_dependencies for token in doc)
        ),
        "negation_present": float(any(token.dep_ == "neg" for token in doc)),
    }


def build_difficulty_frame(data: dict) -> pd.DataFrame:
    rows = []
    for subset, entries in data.items():
        for entry in entries.values():
            pred = normalize_pred(entry.get("generation"))
            gt = entry.get("ground_truth")
            tokens = pd.to_numeric(entry.get("thinking_tokens"), errors="coerce")
            statement = entry.get("statement")
            if pred is None or not isinstance(gt, bool) or pd.isna(tokens):
                continue
            row = {
                "subset": subset,
                "thinking_tokens": float(tokens),
            }
            row.update(compute_statement_features(str(statement or "")))
            rows.append(row)
    return pd.DataFrame(rows)


def difficulty_regression_rows(frame: pd.DataFrame) -> list[dict]:
    results = []
    subsets = sorted(frame["subset"].dropna().unique()) if not frame.empty else []
    for subset in [*subsets, "OVERALL"]:
        subset_frame = frame if subset == "OVERALL" else frame[frame["subset"] == subset]
        regression_frame = subset_frame[[*DIFFICULTY_PREDICTORS, "thinking_tokens"]].dropna()
        n = len(regression_frame)
        fit = None
        if n >= len(DIFFICULTY_PREDICTORS) + 2:
            x = sm.add_constant(regression_frame[DIFFICULTY_PREDICTORS].astype(float))
            fit = sm.OLS(regression_frame["thinking_tokens"].astype(float), x).fit()
        for predictor in DIFFICULTY_PREDICTORS:
            results.append({
                "subset": subset,
                "predictor": predictor,
                "n": n,
                "coefficient": float(fit.params[predictor]) if fit is not None else np.nan,
                "p_value": float(fit.pvalues[predictor]) if fit is not None else np.nan,
                "r_squared": float(fit.rsquared) if fit is not None else np.nan,
                "adjusted_r_squared": float(fit.rsquared_adj) if fit is not None else np.nan,
                "model_f_p_value": float(fit.f_pvalue) if fit is not None else np.nan,
                "note": "" if fit is not None else "Insufficient rows for multivariable OLS.",
            })
    return results


# ── Statistical Helpers ───────────────────────────────────────────────────────
def mann_whitney_cliffs(a: list, b: list):
    """Mann-Whitney U p-value and Cliff's delta. Returns (NaN, NaN) if either group empty."""
    if not a or not b:
        return float("nan"), float("nan")
    try:
        _, p = mannwhitneyu(a, b, alternative="two-sided")
    except Exception:
        p = float("nan")
    n1, n0 = len(a), len(b)
    concordant = sum(1 for x in a for y in b if x > y)
    discordant = sum(1 for x in a for y in b if x < y)
    d = (concordant - discordant) / (n1 * n0) if n1 * n0 > 0 else float("nan")
    return float(p), float(d)


def safe_spearman(x: list, y: list):
    """Spearman rho and p-value. Returns (NaN, NaN) if fewer than 3 pairs."""
    if len(x) < 3:
        return float("nan"), float("nan")
    rho, p = spearmanr(x, y)
    if pd.isna(rho) or pd.isna(p):
        return float("nan"), float("nan")
    return float(rho), float(p)


def aic_value(data: list, dist: str) -> float:
    """AIC for Normal (k=2: mu, sigma) or Gamma (k=2: shape, scale with loc fixed at 0)."""
    arr = np.array([v for v in data if np.isfinite(v) and v > 0], dtype=float)
    if len(arr) < 3:
        return float("nan")
    if dist == "normal":
        mu, sigma = norm.fit(arr)
        loglik = float(np.sum(norm.logpdf(arr, loc=mu, scale=sigma)))
        return 2 * 2 - 2 * loglik          # k = 2
    if dist == "gamma":
        shape, loc, scale = gamma.fit(arr, floc=0)
        loglik = float(np.sum(gamma.logpdf(arr, a=shape, loc=loc, scale=scale)))
        return 2 * 2 - 2 * loglik          # k = 2 (loc fixed)
    return float("nan")


# ── Finding 1: Accuracy / F1 ─────────────────────────────────────────────────
def finding1_row(subset, y_true, y_pred, pt=None, pp=None, flips=None):
    """
    Build one CSV row of accuracy and F1 metrics for a subset.
    CSV columns: subset, support, accuracy, f1_macro, f1_false.
    When called with Ablation_Prompt data (pt/pp/flips provided), also adds
    potential_answer_accuracy and no_of_flips columns.
    Returns None if y_true is empty.
    """
    if not y_true:
        return None
    has_both = {False, True}.issubset(set(y_true))
    row = {
        "subset": subset,
        "support": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": (
            f1_score(y_true, y_pred, average="macro", zero_division=0)
            if has_both else float("nan")
        ),
        "f1_false": f1_score(y_true, y_pred, average="binary", pos_label=False, zero_division=0),
    }
    if pt is not None:
        row["potential_answer_accuracy"] = accuracy_score(pt, pp) if pt else float("nan")
        row["no_of_flips"] = flips
    return row


# ── Finding 2: Thinking Tokens by Correctness ────────────────────────────────
def finding2_row(subset, tokens, y_true, y_pred):
    """
    Build one CSV row comparing thinking-token counts for correct vs incorrect predictions.
    CSV columns: subset, mean_tokens_correct, mean_tokens_incorrect, mannwhitney_p, cliffs_delta.
    Returns None if the tokens list is empty.
    """
    if not tokens:
        return None
    correct   = [t for t, tr, pr in zip(tokens, y_true, y_pred) if bool(tr) == bool(pr)]
    incorrect = [t for t, tr, pr in zip(tokens, y_true, y_pred) if bool(tr) != bool(pr)]
    p, d = mann_whitney_cliffs(correct, incorrect)
    return {
        "subset": subset,
        "mean_tokens_correct":   sum(correct)   / len(correct)   if correct   else float("nan"),
        "mean_tokens_incorrect": sum(incorrect) / len(incorrect) if incorrect else float("nan"),
        "mannwhitney_p": p,
        "cliffs_delta":  d,
    }


# ── Finding 3: Distribution Fit + Log-Log Regression vs Human RT ─────────────
def finding3_row(subset, tokens, ids, rt_map):
    """
    Build one CSV row for distribution-fit and log-log regression analysis.
    Only meaningful for Shtulman_Valcarcel; requires Response_times_shtulman.csv.
    CSV columns: subset, aic_normal, aic_gamma, spearman_rho_tokens_rt,
    spearman_p_tokens_rt, loglog_r2, loglog_p, loglog_slope, loglog_intercept.
    Fits Normal and Gamma distributions to thinking tokens (AIC comparison), then
    regresses log(thinking_tokens) onto log(human_RT_ms) for matched item IDs.
    """
    row = {
        "subset": subset,
        "aic_normal": aic_value(tokens, "normal"),
        "aic_gamma":  aic_value(tokens, "gamma"),
        "spearman_rho_tokens_rt": float("nan"),
        "spearman_p_tokens_rt":   float("nan"),
        "loglog_r2":        float("nan"),
        "loglog_p":         float("nan"),
        "loglog_slope":     float("nan"),
        "loglog_intercept": float("nan"),
    }
    if not tokens:
        return row

    # Match thinking tokens to human RT by item ID
    matched_tokens, matched_rt = [], []
    for t, item_id in zip(tokens, ids):
        rt = rt_map.get(item_id)
        if rt is not None and t > 0 and rt > 0:
            matched_tokens.append(t)
            matched_rt.append(rt)

    if len(matched_tokens) < 3:
        return row

    rho, rho_p = safe_spearman(matched_tokens, matched_rt)
    log_tokens = [math.log(t) for t in matched_tokens]
    log_rt     = [math.log(r) for r in matched_rt]
    reg = linregress(log_tokens, log_rt)

    row.update({
        "spearman_rho_tokens_rt": rho,
        "spearman_p_tokens_rt":   rho_p,
        "loglog_r2":        float(reg.rvalue ** 2),
        "loglog_p":         float(reg.pvalue),
        "loglog_slope":     float(reg.slope),
        "loglog_intercept": float(reg.intercept),
    })
    return row


# ── Confidence-Accuracy Alignment ────────────────────────────────────────────
def confidence_row(subset, confidence, y_true, y_pred):
    """
    Build one CSV row measuring alignment between model confidence and correctness.
    CSV columns: subset, mean_conf_correct, mean_conf_incorrect, mannwhitney_p,
    cliffs_delta, spearman_rho_conf_accuracy, spearman_p_conf_accuracy.
    Returns None if the confidence list is empty.
    """
    if not confidence:
        return None
    conf_correct   = [c for c, tr, pr in zip(confidence, y_true, y_pred) if bool(tr) == bool(pr)]
    conf_incorrect = [c for c, tr, pr in zip(confidence, y_true, y_pred) if bool(tr) != bool(pr)]
    p, d = mann_whitney_cliffs(conf_correct, conf_incorrect)
    acc_per = [1.0 if bool(tr) == bool(pr) else 0.0 for tr, pr in zip(y_true, y_pred)]
    rho, rho_p = safe_spearman(confidence, acc_per)
    return {
        "subset": subset,
        "mean_conf_correct":   sum(conf_correct)   / len(conf_correct)   if conf_correct   else float("nan"),
        "mean_conf_incorrect": sum(conf_incorrect) / len(conf_incorrect) if conf_incorrect else float("nan"),
        "mannwhitney_p": p,
        "cliffs_delta":  d,
        "spearman_rho_conf_accuracy": rho,
        "spearman_p_conf_accuracy":   rho_p,
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    """
    Entry point for eval_results.py.
    Parses --model and --prompt CLI arguments, loads the corresponding merged
    generations JSON, evaluates all subsets, and writes six CSV files:
      {model}_{prompt}_metrics.csv          - accuracy and F1 scores
      {model}_{prompt}_thinking_tokens_analysis.csv  - thinking-token analysis
      {model}_{prompt}_rt_regression.csv              - log-log regression vs human RT (Shtulman only)
      {model}_{prompt}_confidence_alignment.csv        - confidence-accuracy alignment
      {model}_{prompt}_thinking_tokens_mean_zscore.csv - Appendix A.5
      {model}_{prompt}_item_difficulty_regression.csv  - Appendix A.6
    """
    parser = argparse.ArgumentParser(description="Evaluate merged generation results.")
    parser.add_argument("--model", required=True,
                        help="Model name used when generating results (e.g. GPT-OSS-120B, google/gemma-4-31B-it)")
    parser.add_argument("--prompt", required=True,
                        help="Prompt style: Original_Prompt or Ablation_Prompt")
    args = parser.parse_args()

    model_name = args.model.split("/")[-1]
    prompt_type = args.prompt

    data   = load_merged_generations(model_name, prompt_type)
    rt_map = load_response_times(RT_FILE)
    is_ablation = prompt_type == "Ablation_Prompt"

    rows_f1, rows_f2, rows_f3, rows_conf = [], [], [], []
    all_true, all_pred, all_tokens, all_conf = [], [], [], []
    all_pt, all_pp, total_flips = [], [], 0

    for subset, entries in sorted(data.items()):
        y_true, y_pred, tokens, conf, ids = evaluate_dataset(entries)
        if not y_true:
            continue

        all_true.extend(y_true)
        all_pred.extend(y_pred)
        all_tokens.extend(tokens)
        all_conf.extend(conf)

        pt, pp, flips = None, None, None
        if is_ablation:
            pt, pp, flips = evaluate_potential_answer(entries)
            all_pt.extend(pt)
            all_pp.extend(pp)
            total_flips += flips

        r1 = finding1_row(subset, y_true, y_pred, pt, pp, flips)
        r2 = finding2_row(subset, tokens, y_true, y_pred)
        rc = confidence_row(subset, conf, y_true, y_pred)
        if r1: rows_f1.append(r1)
        if r2: rows_f2.append(r2)
        if rc: rows_conf.append(rc)

        # Finding 3 only for Shtulman_Valcarcel
        if subset == SHTULMAN_KEY:
            r3 = finding3_row(subset, tokens, ids, rt_map)
            if r3:
                rows_f3.append(r3)

    # Overall rows (pooled across all datasets)
    if all_true:
        r1_o = finding1_row(
            "OVERALL", all_true, all_pred,
            all_pt if is_ablation else None,
            all_pp if is_ablation else None,
            total_flips if is_ablation else None,
        )
        r2_o = finding2_row("OVERALL", all_tokens, all_true, all_pred)
        rc_o = confidence_row("OVERALL", all_conf, all_true, all_pred)
        if r1_o: rows_f1.append(r1_o)
        if r2_o: rows_f2.append(r2_o)
        if rc_o: rows_conf.append(rc_o)

    # Write CSVs
    base = f"{model_name}_{prompt_type}"
    pd.DataFrame(rows_f1).to_csv(f"{base}_metrics.csv", index=False)
    pd.DataFrame(rows_f2).to_csv(f"{base}_thinking_tokens_analysis.csv", index=False)
    if rows_f3:
        pd.DataFrame(rows_f3).to_csv(f"{base}_rt_regression.csv", index=False)
    pd.DataFrame(rows_conf).to_csv(f"{base}_confidence_alignment.csv", index=False)
    zscore_results = build_zscore_rows(data)
    pd.DataFrame(zscore_results).to_csv(
        f"{base}_thinking_tokens_mean_zscore.csv", index=False
    )
    difficulty_results = difficulty_regression_rows(build_difficulty_frame(data))
    pd.DataFrame(difficulty_results).to_csv(
        f"{base}_item_difficulty_regression.csv", index=False
    )

    print(f"Saved {base}_metrics.csv                      ({len(rows_f1)} rows)")
    print(f"Saved {base}_thinking_tokens_analysis.csv     ({len(rows_f2)} rows)")
    if rows_f3:
        print(f"Saved {base}_rt_regression.csv            ({len(rows_f3)} rows)")
    print(f"Saved {base}_confidence_alignment.csv         ({len(rows_conf)} rows)")
    print(f"Saved {base}_thinking_tokens_mean_zscore.csv   ({len(zscore_results)} rows)")
    print(f"Saved {base}_item_difficulty_regression.csv    ({len(difficulty_results)} rows)")


if __name__ == "__main__":
    main()
