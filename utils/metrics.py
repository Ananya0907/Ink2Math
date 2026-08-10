def levenshtein_distance(seq1, seq2):
    """
    Computes the Levenshtein edit distance between two sequences of tokens.
    
    Args:
        seq1 (list): List of predicted tokens.
        seq2 (list): List of reference tokens.
        
    Returns:
        int: Edit distance (substitutions + deletions + insertions).
    """
    m, n = len(seq1), len(seq2)
    # Initialize DP matrix: (m+1) x (n+1)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    # Base cases: converting empty seq to target seq
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
        
    # Fill DP matrix
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # Deletion from seq1
                    dp[i][j - 1],      # Insertion into seq1
                    dp[i - 1][j - 1]   # Substitution
                )
                
    return dp[m][n]

def calculate_wer(predicted_tokens, reference_tokens):
    """
    Calculates the Word Error Rate (WER) between a predicted token list and reference list.
    
    Args:
        predicted_tokens (list): Predicted list of tokens.
        reference_tokens (list): Ground truth list of tokens.
        
    Returns:
        float: WER score (Levenshtein distance / number of reference tokens).
    """
    if len(reference_tokens) == 0:
        if len(predicted_tokens) == 0:
            return 0.0
        return 1.0  # reference is empty but prediction is not
        
    edit_dist = levenshtein_distance(predicted_tokens, reference_tokens)
    return float(edit_dist) / len(reference_tokens)

def calculate_batch_metrics(predicted_strs, reference_strs):
    """
    Computes Exact Match (EM) Accuracy and Average Word Error Rate (WER) for a batch of strings.
    
    Args:
        predicted_strs (list): List of predicted LaTeX strings (space-joined).
        reference_strs (list): List of reference LaTeX strings (space-joined).
        
    Returns:
        dict: Dict containing 'exact_match' (float) and 'wer' (float) scores.
    """
    assert len(predicted_strs) == len(reference_strs), "Preds and references lists must have same size."
    
    total_wer = 0.0
    exact_matches = 0
    n = len(reference_strs)
    
    if n == 0:
        return {"exact_match": 0.0, "wer": 0.0}
        
    for pred, ref in zip(predicted_strs, reference_strs):
        # Normalize whitespace and strip
        pred_cleaned = " ".join(pred.strip().split())
        ref_cleaned = " ".join(ref.strip().split())
        
        # 1. Check Exact Match
        if pred_cleaned == ref_cleaned:
            exact_matches += 1
            
        # 2. Tokenize by splitting on whitespace
        pred_tokens = pred_cleaned.split()
        ref_tokens = ref_cleaned.split()
        
        # 3. Calculate WER
        total_wer += calculate_wer(pred_tokens, ref_tokens)
        
    em_acc = float(exact_matches) / n
    avg_wer = total_wer / n
    
    return {
        "exact_match": em_acc,
        "wer": avg_wer
    }
