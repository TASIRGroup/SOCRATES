"""Screening and reliability of the reference labels behind the study pool.

The localization denominator is formed from the pool, so the categories that
leave it and the agreement between the annotators who formed it are measured
here rather than inferred from the retained episodes alone.
"""

from __future__ import annotations

import numpy as np

from ..core.annotation import EXCLUSION_REASONS, LABEL_TYPES, ROOT_CONSTRUCT


def cohen_kappa(first, second):
    """Chance-corrected agreement between two raters on one nominal scale.

    Both raters label the same items, so chance agreement is the product of their
    own marginal frequencies. A category used by only one rater still enters that
    rater's marginal. When both marginals collapse onto one category, chance
    agreement is 1 and the coefficient carries no information.
    """
    if len(first) != len(second):
        raise ValueError('Cohen kappa requires the same items rated twice')
    if not len(first):
        return dict(n=0, categories=[], observed=None, expected=None, kappa=None)
    categories = sorted(set(first) | set(second))
    index = {c: i for i, c in enumerate(categories)}
    table = np.zeros((len(categories), len(categories)))
    for a, b in zip(first, second):
        table[index[a], index[b]] += 1
    n = len(first)
    observed = float(np.trace(table) / n)
    expected = float(table.sum(axis=1) @ table.sum(axis=0) / n ** 2)
    return dict(n=n, categories=[list(c) if isinstance(c, tuple) else c for c in categories],
                observed=observed, expected=expected,
                kappa=(observed - expected) / (1 - expected) if expected < 1 else None)


def label_signature(judgment):
    return (judgment['label_type'], judgment.get('step_index'),
            tuple(judgment.get('candidate_indices') or ()))


def resolved_label(annotation):
    """The label the pool is screened on: an adjudication, or two matching readings.

    A single reading is not a consensus, so an episode that never reached two
    annotators or an adjudication has no resolved label.
    """
    if annotation.get('adjudicated'):
        return annotation['adjudicated']
    judgments = annotation.get('initial_judgments') or []
    if len(judgments) == 2 and label_signature(judgments[0]) == label_signature(judgments[1]):
        return judgments[0]
    return None


def screening_ledger(annotations):
    """Per-category accounting of the pool before the study denominators are formed."""
    counts = {label: [] for label in LABEL_TYPES}
    verified, unverified, unresolved = [], [], []
    for annotation in annotations:
        label = resolved_label(annotation)
        if label is None:
            unresolved.append(annotation['episode_id'])
            continue
        counts[label['label_type']].append(annotation['episode_id'])
        if label['label_type'] == 'ROOT_STEP':
            (verified if annotation.get('verification') else unverified).append(annotation['episode_id'])
    return dict(protocol='annotation-screening', construct=ROOT_CONSTRUCT, screened=len(annotations),
        counts={label: len(ids) for label, ids in counts.items()},
        exact_roots=len(verified), exact_root_ids=verified,
        exact_root_fraction=len(verified) / len(annotations) if annotations else None,
        unverified=dict(count=len(unverified), episode_ids=unverified,
                        reason='annotated consequential action without causal verification'),
        excluded={label: dict(count=len(counts[label]), episode_ids=counts[label], reason=reason)
                  for label, reason in EXCLUSION_REASONS.items()},
        unresolved=dict(count=len(unresolved), episode_ids=unresolved,
                        reason='readings disagree or are incomplete, without adjudication'))


def verified_references(annotations):
    """Reference records in the form the RQ1-4 scorers consume.

    human_verified follows the recorded verification evidence, so an annotated
    action that was never confirmed against the failure stays outside the
    exact-root denominator.
    """
    references = {}
    for annotation in annotations:
        label = resolved_label(annotation)
        if label is None:
            continue
        references[annotation['episode_id']] = dict(status=label['label_type'],
            step_index=label.get('step_index'), candidate_indices=label.get('candidate_indices'),
            human_verified=bool(annotation.get('verification')), verification=annotation.get('verification'))
    return references


def annotation_agreement(annotations):
    """Reliability of the label definition, measured on the independent readings.

    Adjudication resolves disagreements by construction, so agreement is computed
    on the two initial judgments only. The category coefficient measures the
    screening decision; the exact-label coefficient also requires the two
    annotators to name the same step or the same candidate interval.
    """
    pairs = []
    for annotation in annotations:
        judgments = sorted(annotation.get('initial_judgments') or [], key=lambda j: j['annotator_id'])
        if len(judgments) == 2:
            pairs.append((annotation['episode_id'], judgments[0], judgments[1]))
    precise = [(x['step_index'], y['step_index']) for _, x, y in pairs
               if x['label_type'] == y['label_type'] == 'ROOT_STEP']
    distances = [abs(a - b) for a, b in precise]
    return dict(protocol='annotation-agreement', stage='before adjudication',
        raters=sorted({j['annotator_id'] for _, x, y in pairs for j in (x, y)}),
        paired_episodes=len(pairs), unpaired_episodes=len(annotations) - len(pairs),
        category=cohen_kappa([x['label_type'] for _, x, y in pairs], [y['label_type'] for _, x, y in pairs]),
        exact_label=cohen_kappa([label_signature(x) for _, x, y in pairs],
                                [label_signature(y) for _, x, y in pairs]),
        joint_root_step=len(precise),
        precise_step_agreement=float(np.mean([a == b for a, b in precise])) if precise else None,
        median_step_distance=float(np.median(distances)) if distances else None,
        conflicts=[eid for eid, x, y in pairs if label_signature(x) != label_signature(y)],
        adjudicated_episodes=sum(bool(a.get('adjudicated')) for a in annotations))
