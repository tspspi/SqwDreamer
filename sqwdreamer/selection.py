from collections import defaultdict
from fractions import Fraction
import re


def normalize(answer, kind):
    if not isinstance(answer, (str, int)) or isinstance(answer, bool):
        raise ValueError("answer must be a string or integer")
    value = str(answer).strip()
    if not value or len(value) > 1024:
        raise ValueError("invalid answer length")
    if kind in ('integer', 'rational'):
        if not re.fullmatch(r'[+-]?\d+(?:/\d+|\.\d+)?', value):
            raise ValueError("invalid exact numerical answer")
        fraction = Fraction(value)
        if kind == 'integer' and fraction.denominator != 1:
            raise ValueError("noninteger answer")
        return str(fraction)
    if kind == 'set':
        return tuple(sorted(set(item.strip() for item in value.strip('{}').split(',') if item.strip())))
    if kind in ('choice', 'short_text'):
        return value
    raise ValueError("answer contract unavailable: " + kind)


def groups(question, solutions, deduplicate=True):
    clusters = defaultdict(list)
    seen = set()
    for branch, item in enumerate(solutions):
        if not item or item.get('finish_reason') != 'stop' or not item.get('solution'):
            continue
        solution = item['solution']
        if set(solution) != {'answer', 'derivation'} or not isinstance(solution['derivation'], str) or not solution['derivation'].strip():
            continue
        exact = (str(solution['answer']), solution['derivation'].strip())
        if deduplicate and exact in seen:
            continue
        try:
            answer = normalize(solution['answer'], question['answer_kind'])
        except (ValueError, ZeroDivisionError):
            continue
        seen.add(exact)
        clusters[answer].append(branch)
    return clusters


def leading(question, solutions, support, vote_fraction=None):
    clusters = groups(question, solutions)
    votes=groups(question,solutions,False) if vote_fraction is not None else clusters
    winners = [(answer, members) for answer, members in clusters.items() if len(members) >= support and
               (vote_fraction is None or len(votes[answer])>=vote_fraction*len(solutions))]
    if len(winners) != 1:
        return None, [], {str(k):v for k,v in clusters.items()}
    answer, members = winners[0]
    return answer, members, {str(k):v for k,v in clusters.items()}


def decide(question, solutions, support, reformulation, blind, critics, reformulation_review=None,vote_fraction=None):
    answer, members, clusters = leading(question, solutions, support,vote_fraction)
    result = {'policy':'v3' if vote_fraction is not None else 'v2','groups':clusters,'selected':None,'reason':'insufficient_unique_support'}
    if vote_fraction is not None:
        result.update(vote_counts={str(key):len(value) for key,value in groups(question,solutions,False).items()},
                      vote_denominator=len(solutions),minimum_vote_fraction=vote_fraction,minimum_unique_support=support,
                      reason='insufficient_unique_support_or_vote_share')
    if not members:
        return result
    if not reformulation or reformulation.get('preserved') is not True:
        result['reason'] = 'invalid_reformulation'
        return result
    original=' '.join(question.get('question','').split()).casefold()
    rewritten=' '.join(reformulation.get('question','').split()).casefold()
    review=reformulation_review or {}
    if not original or not rewritten or original==rewritten:
        result['reason']='unchanged_or_missing_reformulation'
        return result
    if review.get('verdict')!='pass' or review.get('severity')!='none' or review.get('objection','').strip():
        result['reason']='reformulation_not_independently_reviewed'
        return result
    try:
        compatible = blind and normalize(blind['answer'], question['answer_kind']) == answer
    except (ValueError, KeyError, ZeroDivisionError):
        compatible = False
    if not compatible:
        result['reason'] = 'blind_answer_conflict_or_missing'
        return result
    passing = [b for b in members if critics.get(str(b), {}).get('verdict') == 'pass'
               and critics[str(b)].get('severity') == 'none' and not critics[str(b)].get('objection','').strip()]
    if not passing:
        result['reason'] = 'no_explicit_critic_pass'
        return result
    result.update(selected=passing[0], reason='accepted', normalized_answer=answer)
    return result
