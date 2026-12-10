import torch


def calibrate_token_weights(attn, pos, frame_idx, frame_relevance_scores, feature_sim):
    if attn.numel() == 0:
        return attn

    # Equations (5) and (6) use signed differences in whole-frame affinity.
    affinities = frame_relevance_scores.float()
    current_affinity = affinities[frame_idx]
    temporal_bias = torch.zeros_like(attn, dtype=torch.float32)
    if frame_idx > 0:
        previous_delta = current_affinity - affinities[frame_idx - 1]
        temporal_bias += previous_delta * (1.0 - feature_sim[frame_idx - 1, pos].float())
    if frame_idx + 1 < affinities.numel():
        next_delta = current_affinity - affinities[frame_idx + 1]
        temporal_bias += next_delta * (1.0 - feature_sim[frame_idx, pos].float())

    return (attn.float() * (1.0 + temporal_bias)).to(attn.dtype)


def build_frame_utility_curves(keep_scores, frame_features, frame_relevance_scores):
    utilities = []
    for scores, features, affinity in zip(keep_scores, frame_features, frame_relevance_scores, strict=True):
        if scores.numel() == 0:
            utilities.append(scores.new_zeros(1, dtype=torch.float32))
            continue

        sorted_scores, sorted_indices = torch.sort(scores.float(), descending=True)
        normalized = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
        similarity = normalized[sorted_indices] @ normalized.T
        # Equations (7) and (10) weight each token's marginal coverage gain.
        coverage = similarity.cummax(dim=0).values.mean(dim=1)
        marginal_gain = torch.diff(coverage, prepend=coverage.new_zeros(1))
        curve = torch.cumsum(sorted_scores * marginal_gain, dim=0) * affinity.float()
        utilities.append(torch.cat([curve.new_zeros(1), curve]))
    return utilities


def allocate_frame_budgets(frame_utilities, target_total_tokens):
    counts = [curve.numel() - 1 for curve in frame_utilities]
    minimums = [int(count > 0) for count in counts]
    total = sum(counts)
    minimum_total = sum(minimums)
    budget = min(total, max(minimum_total, round(float(target_total_tokens))))
    if budget == total:
        return counts
    if budget == minimum_total:
        return minimums

    device = frame_utilities[0].device
    total_indices = torch.arange(budget + 1, device=device).unsqueeze(1)
    dp = torch.full((budget + 1,), -torch.inf, dtype=torch.float64, device=device)
    dp[0] = 0
    decisions = []
    for count, curve, minimum in zip(counts, frame_utilities, minimums, strict=True):
        maximum = min(count, budget)
        choices = torch.arange(minimum, maximum + 1, device=device)
        previous_budget = total_indices - choices
        values = dp[previous_budget.clamp_min(0)] + curve[minimum : maximum + 1].to(dp.dtype)
        values.masked_fill_(previous_budget < 0, -torch.inf)
        dp, best = values.max(dim=1)
        decisions.append(best + minimum)

    if not torch.isfinite(dp[budget]):
        raise RuntimeError("No solution for the requested token budget.")

    decisions = torch.stack(decisions).cpu().numpy()
    frame_budgets = [0] * len(counts)
    remaining = budget
    for frame_idx in range(len(counts) - 1, -1, -1):
        frame_budgets[frame_idx] = int(decisions[frame_idx, remaining])
        remaining -= frame_budgets[frame_idx]
    return frame_budgets


def prune_frame_tokens(feat, pos, mass, budget, keep_score):
    token_count = feat.shape[0]
    if token_count <= budget:
        return feat, pos

    keep_indices = torch.topk(keep_score, k=budget, dim=0).indices
    keep_mask = torch.zeros(token_count, dtype=torch.bool, device=feat.device)
    keep_mask[keep_indices] = True
    prune_indices = torch.nonzero(~keep_mask, as_tuple=False).flatten()

    normalized = torch.nn.functional.normalize(feat.float(), p=2, dim=-1)
    similarity = normalized @ normalized.T
    similarity.fill_diagonal_(-torch.inf)

    nearest = torch.argmax(similarity[prune_indices], dim=1)
    valid = keep_mask[nearest]
    assigned_prunes = prune_indices[valid]
    assigned_targets = nearest[valid]
    if assigned_prunes.numel() > 0:
        added_mass = torch.zeros_like(mass)
        added_mass.index_add_(0, assigned_targets, mass[assigned_prunes])
        added_features = torch.zeros_like(feat)
        added_features.index_add_(0, assigned_targets, feat[assigned_prunes] * mass[assigned_prunes, None])
        total_mass = mass + added_mass
        target_mask = added_mass > 0
        merged_feat = feat.clone()
        merged_feat[target_mask] = (
            feat[target_mask] * mass[target_mask, None] + added_features[target_mask]
        ) / total_mass[target_mask, None]
        feat = merged_feat

    keep_indices = torch.sort(keep_indices).values
    return feat[keep_indices], pos[keep_indices]
