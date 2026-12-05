"""Two visibly printed invoice fields, with registered projection and a distinct bounded role proposal."""
from copy import deepcopy
from hashlib import sha256
from math import isfinite

import selection

FIELDS = ('number', 'issued_on')
GEOMETRIES = ('registered', 'role_bounded')
MAX_EXAMPLES = 32
LOGIT_TOLERANCE = 0.025
MARGIN_TOLERANCE = 0.05


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fingerprint(prompt):
    return sha256(prompt.encode()).hexdigest()


def production_plan(index, *, geometry='registered'):
    require(isinstance(index, dict) and 1 <= len(index) <= 8 and geometry in GEOMETRIES, 'invalid_layout_microbatch')
    propose = selection.shortlist
    if geometry == 'role_bounded':
        from role_geometry import choices as propose
    plans = []
    for ident in sorted(index):
        doc = selection.validate_doc(index[ident])
        require(ident == doc['id'], 'layout_document_identity')
        for field in FIELDS:
            choices = propose(doc, field)
            if not choices:
                continue
            keys = [*(f'V{i}' for i in range(len(choices))), *selection.NEGATIVE]
            shift = (len(keys) + 1) // 2
            for i, order in enumerate((keys, keys[shift:] + keys[:shift])):
                plans.append({'id': ident, 'field': field, 'geometry': geometry, 'order_index': i, 'order': order, 'choices': choices,
                              'prompt': selection.make_prompt(doc, field, order, choices)})
    require(len(plans) <= MAX_EXAMPLES, 'lean_invoice_field_forward_bound')
    return plans


def compatibility_plan(index, previous):
    audits = {a['id']: a['selection'] for a in previous['audits']}
    require(len(audits) == len(previous['audits']) and set(audits) == set(index), 'reference_control_population')
    plans = production_plan(index)
    for item in plans:
        cell = audits[item['id']][item['field']]
        vote = cell['forwards'][item['order_index']]
        require(len(cell['forwards']) == 2 and item['choices'] == cell['options'] and item['order'] == vote['order']
                and fingerprint(item['prompt']) == vote['prompt_sha256'], 'historical_prompt_or_evidence_changed')
        validated_vote(item, vote)
        item['old_vote'] = vote
    return plans


def validated_vote(item, vote):
    require(type(vote) is dict and vote.get('prompt_sha256', fingerprint(item['prompt'])) == fingerprint(item['prompt']),
            'native_prompt_fingerprint_changed')
    if vote.get('status') == 'prompt_budget':
        require(set(vote) == {'status', 'prompt_sha256'}, 'unverified_prompt_budget_receipt')
        return None
    scores = vote['logits']
    ids = vote['token_ids']
    require(isinstance(scores, list) and isinstance(ids, list) and len(scores) == len(item['order']) == len(set(ids)) == len(ids)
            and all(type(x) is int and x >= 0 for x in ids) and all(type(x) in (float,int) and isfinite(x) for x in scores)
            and type(vote['prompt_tokens']) is int and 1 <= vote['prompt_tokens'] <= 3072
            and type(vote['seconds']) in (float,int) and isfinite(vote['seconds']) and vote['seconds']>0,
            'invalid_measured_option_logits')
    return dict(zip(item['order'], scores, strict=True))


def panel_pairs(plans, measured):
    require(len(plans) == len(measured) <= MAX_EXAMPLES and len(plans) % 2 == 0, 'missing_lean_native_measurement')
    seen=set()
    for i in range(0, len(plans), 2):
        first,second = plans[i:i+2]
        key = (first['id'],first['field'])
        original = first['order']
        cut = (len(original) + 1) // 2
        choices = first['choices']
        expected = [*(f'V{j}' for j in range(len(choices))), *selection.NEGATIVE]
        require(key not in seen and first['field'] in FIELDS and (second['id'],second['field']) == key
                and (first['order_index'], second['order_index']) == (0,1) and choices == second['choices']
                and original == expected and second['order'] == original[cut:] + original[:cut], 'nonregistered_native_order')
        seen.add(key)
        yield key, (first, second), (measured[i],measured[i+1])


def apply_predictions(index, base_extractions, plans, measured, *, geometry=None):
    require(set(index)==set(base_extractions) and 1<=len(index)<=8, 'incorrect_lean_baseline_scope')
    if geometry is None:
        geometry = plans[0]['geometry'] if plans else 'registered'
    expected = production_plan(index, geometry=geometry)
    require(len(plans) == len(expected) and all(all(given.get(k) == value for k,value in source.items())
            for given,source in zip(plans,expected,strict=True)), 'changed_or_omitted_source_options')
    extracted = deepcopy(base_extractions)
    audits = {key:{f:{'status':'no_printed_options','action':'retain_prior','forwards':[]} for f in FIELDS} for key in index}
    for (ident,field), cells, votes in panel_pairs(plans, measured):
        require(ident in index, 'uncaptured_lean_document')
        scores = [validated_vote(c,v) for c,v in zip(cells,votes,strict=True)]
        ballots = [{'order':p['order'], 'prompt_sha256':fingerprint(p['prompt']), **{k:v[k] for k in ('logits','token_ids','seconds','prompt_tokens') if k in v}}
                   for p,v,s in zip(cells,votes,scores,strict=True) if s is not None]
        opts = cells[0]['choices']
        if any(s is None for s in scores):
            audits[ident][field] = {'status':'prompt_budget','action':'retain_prior','options':opts,'forwards':ballots}
            continue
        require(votes[0]['token_ids']==votes[1]['token_ids'],'inconsistent_option_alphabet')
        winner,reason = selection.decide(*scores)
        action='retain_prior'
        if winner.startswith('V'):
            value=opts[int(winner[1:])]['value']
            selection.set_field(extracted[ident],field,value)
            action='selected_printed_value'
        audits[ident][field] = {'status':winner.lower() if winner in selection.NEGATIVE else reason,
                                'winner':winner,'action':action,'options':opts,'forwards':ballots}
    return extracted,audits


def top(scores):
    rank=sorted(scores,key=scores.get,reverse=True)
    return rank[0],scores[rank[0]]-scores[rank[1]]


def compare(plans, measured):
    panels=[]
    max_delta=0.0
    max_margin=0.0
    different_ballots=0
    different_decisions=0
    for (ident,field), cells, votes in panel_pairs(plans, measured):
        raw_old=[]
        raw_new=[]
        ballots=[]
        for c,v in zip(cells,votes,strict=True):
            ref=c['old_vote']
            old=validated_vote(c,ref)
            new=validated_vote(c,v)
            require(old and new and ref['prompt_tokens']==v['prompt_tokens'] and ref['token_ids']==v['token_ids']
                    and fingerprint(c['prompt'])==ref['prompt_sha256']==v['prompt_sha256'], 'incomparable_tokenization_or_inputs')
            a,margin_a=top(old); b,margin_b=top(new)
            deltas=[new[o]-old[o] for o in c['order']]
            shift=max(map(abs,deltas)); margin_change=abs(margin_b-margin_a)
            max_delta=max(max_delta,shift); max_margin=max(max_margin,margin_change); different_ballots+=a!=b
            ballots.append({'order_index':c['order_index'],'order':c['order'],'prompt_sha256':ref['prompt_sha256'],
                            'old_logits':ref['logits'],'new_logits':v['logits'],'logit_delta':deltas,
                            'old_top':a,'new_top':b,'old_margin':margin_a,'new_margin':margin_b})
            raw_old.append(old);raw_new.append(new)
        old_decision=selection.decide(*raw_old); new_decision=selection.decide(*raw_new)
        different_decisions+=old_decision!=new_decision
        panels.append({'id':ident,'field':field,'orders':ballots,'single_field_decision':list(old_decision),
                       'batched_field_decision':list(new_decision),'same_field_decision':old_decision==new_decision})
    require(panels,'no_comparable_native_ballots')
    compatible=(different_ballots==0 and different_decisions==0 and max_delta<=LOGIT_TOLERANCE and max_margin<=MARGIN_TOLERANCE)
    return {'panels':panels,'summary':{'compatible_on_controls':compatible,'method':'measured_batched_vs_historical_single',
            'panels':len(panels),'ballots':len(plans),'different_ballot_winners':different_ballots,
            'different_field_decisions':different_decisions,'max_abs_logit_delta':max_delta,'max_abs_margin_delta':max_margin,
            'logit_tolerance':LOGIT_TOLERANCE,'margin_tolerance':MARGIN_TOLERANCE}}
