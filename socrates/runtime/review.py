"""Ordered review as a timed state machine over a shrinking interval.

A directional answer narrows the interval of candidate actions, an at answer
submits the current checkpoint, and an uncertain answer pauses for revision.
Inspection time accumulates only while a checkpoint is displayed and the window
is active; pauses and interruptions are recorded as excluded intervals. The four
policies share this machine and differ in the checkpoint-selection rule alone."""

from __future__ import annotations

import copy
import math

from ..modules.scheduler import _interval_dp

POLICIES = ('dp', 'probability', 'midpoint', 'scan')


class OrderedReview:
    VERSION = 'ordered-review'

    def __init__(self, state):
        self.state = state

    @classmethod
    def create(cls, pmf, costs, *, query_budget=8, seconds_budget=None, policy='dp'):
        p, c = list(map(float, pmf)), list(map(float, costs))
        if not p or len(c) != len(p) or any(not math.isfinite(x) or x < 0 for x in p) or sum(p) <= 0:
            raise ValueError('Invalid probability vector')
        if any(not math.isfinite(x) or x <= 0 for x in c):
            raise ValueError('Inspection costs must be finite and positive')
        if query_budget < 1 or (seconds_budget is not None and (not math.isfinite(seconds_budget) or seconds_budget < 0)):
            raise ValueError('Invalid review budget')
        if policy not in POLICIES:
            raise ValueError('Review policy must be dp, probability, midpoint or scan')
        p = [x/sum(p) for x in p]
        # Only the cost-aware policy needs the interval table. The comparison arms
        # select from the same interval under a different rule, so the directional
        # state machine and the feedback vocabulary are held constant.
        opt, split = _interval_dp([0., *p], [0., *c], len(p)) if policy == 'dp' else (None, None)
        obj = cls(dict(version=cls.VERSION, pmf=p, base_costs=c, opt=opt, split=split, policy=policy,
                       query_budget=query_budget, seconds_budget=seconds_budget,
                       interval=[0, len(p)-1], status='active',
                       queries=0, seconds=0., history_seconds=0., events=[], inspections=[],
                       active_answers=[], pending=None, clock=None, submitted=None, reason=None))
        obj.state['checkpoint'] = obj._checkpoint(0, len(p)-1)
        obj._admit()
        return obj

    def _checkpoint(self, left, right):
        s = self.state
        if s.get('policy', 'dp') == 'dp':
            return s['split'][left+1][right+1]-1
        if s['policy'] == 'scan':
            return left
        if s['policy'] == 'midpoint':
            return (left+right)//2
        return max(range(left, right+1), key=lambda i: (s['pmf'][i], -i))

    def remaining(self):
        s = self.state
        return None if s['seconds_budget'] is None else max(0., s['seconds_budget']-s['seconds'])

    def affordable(self, index):
        remaining = self.remaining()
        return (self.state['queries'] < self.state['query_budget'] and
                (remaining is None or remaining + 1e-12 >= self.state['base_costs'][index]))

    def _event(self, kind, **data):
        event = dict(event_id=len(self.state['events']), kind=kind,
                     interface_version=self.state.get('interface_version', 'unspecified-client'), **data)
        self.state['events'].append(event)
        return event

    def _close_pause(self, now):
        interval = self.state.pop('pause_interval', None)
        if interval is not None:
            self._event('excluded_interval', at=now, **interval, end=now,
                        seconds=max(0., now-interval['start']))

    def interrupt(self, *, now, reason):
        s = self.state
        if s['clock'] is None:
            return
        self._event('interruption', at=now, reason=reason, start=s['clock'], end=now,
                    unconfirmed=True, unconfirmed_seconds=max(0., now-s['clock']),
                    inspection_id=s['pending'], checkpoint=s['checkpoint'])
        s['technical_interruption'] = True
        if s['pending'] is not None:
            s['inspections'][s['pending']]['timing_valid'] = False
        s['pause_interval'] = dict(start=now, reason=reason,
                                  pause_interface_version=s.get('interface_version', 'unspecified-client'))
        s['clock'] = None

    def _tick(self, now):
        s = self.state
        if s['clock'] is not None:
            elapsed = max(0., now-s['clock'])
            s['seconds'] += elapsed
            if s['pending'] is None:
                s['history_seconds'] += elapsed
            else:
                inspection = s['inspections'][s['pending']]
                inspection['seconds'] += elapsed
                phase = inspection.get('phase', 'packet')
                inspection.setdefault('phase_seconds', dict(packet=0., context=0., decision=0.))[phase] += elapsed
                if phase == 'context' and inspection['expansions']:
                    expansion = inspection['expansions'][-1]
                    expansion['active_seconds'] = expansion.get('active_seconds', 0.)+elapsed
                inspection.setdefault('segments', []).append(dict(phase=phase, start=s['clock'], end=now, seconds=elapsed,
                    interface_version=s.get('interface_version', 'unspecified-client')))
            s['clock'] = now

    def _finish(self, reason):
        self.state.update(status='unresolved', reason=reason, checkpoint=None, clock=None, pending=None)

    def revisitable(self):
        s = self.state
        if s['status'] in ('resolved', 'unresolved'):
            return []
        return [s['events'][i] for i in s['active_answers']
                if self.affordable(s['events'][i]['checkpoint'])]

    def _admit(self):
        s = self.state
        if s['status'] == 'active' and not self.affordable(s['checkpoint']):
            s.update(status='paused', reason='budget', checkpoint=None)
        if s['status'] == 'paused' and not self.revisitable():
            self._finish(s['reason'] or 'no_revision')

    def operate(self, operation, *, now, answer=None, target=None, context=None, packet=None, reason=None,
                interface_version=None):
        s = self.state
        if s['status'] in ('resolved', 'unresolved'):
            raise ValueError('Review has already ended')
        if operation == 'ready':
            if s['status'] != 'active':
                raise ValueError('Only revisiting or ending the review is currently allowed')

            if s['pending'] is None and not self.affordable(s['checkpoint']):
                self._admit()
                return
        elif operation == 'answer':
            if s['pending'] is None or answer not in ('before', 'at', 'after', 'uncertain', 'unable', 'no_issue'):
                raise ValueError('Display the current checkpoint before submitting an answer')
        elif operation == 'revisit':
            if target not in [e['event_id'] for e in self.revisitable()]:
                raise ValueError('Revisit requires an active directional answer within the remaining budget')
        elif operation == 'decide':
            if s['pending'] is None:
                raise ValueError('Display the current checkpoint first')
        elif operation not in ('pause', 'history', 'expand', 'stop', 'missing'):
            raise ValueError('Invalid review operation')
        self._tick(now)
        if interface_version is not None:
            s['interface_version'] = interface_version
        open_pause = s.get('pause_interval')
        if operation in ('ready', 'history', 'revisit', 'stop', 'missing', 'answer'):
            self._close_pause(now)
        if operation == 'ready':
            if s['pending'] is None:
                if not self.affordable(s['checkpoint']):
                    self._admit()
                    return
                s['pending'] = len(s['inspections'])
                s['queries'] += 1
                s['inspections'].append(dict(inspection_id=s['pending'], checkpoint=s['checkpoint'],
                    displayed_at=now, seconds=0., interval=list(s['interval']), packet=packet,
                    context=context, expansions=[], answer=None, phase='packet',
                    phase_seconds=dict(packet=0., context=0., decision=0.), segments=[], decision_marked=False,
                    interface_version=s.get('interface_version', 'unspecified-client'), timing_valid=True))
                self._event('display', inspection_id=s['pending'], checkpoint=s['checkpoint'], at=now)
            s['clock'] = now
        elif operation == 'pause':
            s['clock'] = None
            reason = reason or 'manual_pause'
            if 'pause_interval' not in s:
                s['pause_interval'] = dict(start=now, reason=reason,
                                          pause_interface_version=s.get('interface_version', 'unspecified-client'))
            self._event('pause', at=now, reason=reason, unconfirmed=False,
                        inspection_id=s['pending'], checkpoint=s['checkpoint'])
        elif operation == 'history':
            s['clock'] = now
        elif operation == 'decide':
            s['inspections'][s['pending']].update(phase='decision', decision_marked=True)
            self._event('decision_start', inspection_id=s['pending'], at=now)
            s['clock'] = now
        elif operation == 'expand':
            if s['pending'] is None or not reason or context is None:
                raise ValueError('Context expansion requires a displayed checkpoint, range and reason')
            item = dict(range=context, reason=reason, displayed_at=now, packet=packet, active_seconds=0.)
            s['inspections'][s['pending']]['expansions'].append(item)
            s['inspections'][s['pending']]['phase'] = 'context'
            self._event('expand', inspection_id=s['pending'], **item)
            s['clock'] = now
        elif operation == 'answer':
            original_response = answer
            answer = 'uncertain' if answer in ('unable', 'no_issue') else answer
            i = s['checkpoint']
            inspection = s['inspections'][s['pending']]
            # Inspection time is defined over a single uninterrupted presentation
            # interval. A pause opened while the checkpoint was displayed leaves the
            # directional judgment observable but places its duration outside the
            # inspection-time construct, as for a technical interruption.
            if open_pause is not None:
                inspection['timing_valid'] = False
            inspection['answer'] = answer
            inspection['original_response'] = original_response
            inspection['answer_interface_version'] = s.get('interface_version', 'unspecified-client')
            event = self._event('answer', checkpoint=i, answer=answer, interval=list(s['interval']),
                                original_response=original_response, inspection_id=s['pending'], at=now)
            s['pending'] = None
            if answer == 'at':
                s.update(status='resolved', submitted=i, reason='submitted', clock=None)
            elif answer == 'uncertain':
                s.update(status='paused', reason='uncertain', checkpoint=None)
            else:
                s['active_answers'].append(event['event_id'])
                if answer == 'before':
                    s['interval'][1] = i-1
                else:
                    s['interval'][0] = i+1
                l, r = s['interval']
                if l > r:
                    s.update(status='paused', reason='empty_interval', checkpoint=None)
                else:
                    s['checkpoint'] = self._checkpoint(l, r)

                    s['clock'] = None
            if s['status'] != 'resolved':
                self._admit()
                if s['status'] == 'paused':
                    s['clock'] = now
                elif s['status'] == 'active':
                    s['pause_interval'] = dict(start=now, reason='checkpoint_loading',
                                              pause_interface_version=s.get('interface_version', 'unspecified-client'))
        elif operation == 'revisit':
            event = s['events'][target]

            if not self.affordable(event['checkpoint']):
                self._finish('budget')
                return
            offset = s['active_answers'].index(target)
            superseded = s['active_answers'][offset:]
            s['active_answers'] = s['active_answers'][:offset]
            s.update(interval=list(event['interval']), checkpoint=event['checkpoint'],
                     pending=None, status='active', reason=None, clock=None)
            s['pause_interval'] = dict(start=now, reason='checkpoint_loading',
                                      pause_interface_version=s.get('interface_version', 'unspecified-client'))
            self._event('revisit', target=target, superseded=superseded, at=now)
        elif operation == 'missing':
            s.update(pending=None, status='paused', checkpoint=None, reason='missing_evidence', clock=now)
            self._event('missing', at=now)
            self._admit()
        else:
            self._event('stop', at=now)
            self._finish('reviewer_stop')

    def snapshot(self):
        return copy.deepcopy(self.state)
