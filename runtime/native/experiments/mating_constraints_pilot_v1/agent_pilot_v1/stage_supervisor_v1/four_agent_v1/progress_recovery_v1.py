from common import object_hash


PREPARATION_ACTIONS = {'retrieve_methods', 'read_method', 'read_diagnostic', 'inspect_provenance',
    'lookup_issue', 'execute_stage'}
COORDINATION = {'consult_role': 'awaiting_specialist_advice', 'return_advice': 'advice_delivered',
    'resume_specialist': 'specialist_resumed'}
PREPARATION_ALLOWANCE = 6
STALLED_LIMIT = 8
GLOBAL_WINDOW = 4
CONSULTATION_WINDOW = 8


class ProgressMixin:
    def progress(self, before, action, result):
        scope = self.scope()
        guard = self.data.setdefault('reliability_progress', dict(scope=scope, preparations=[],
            preparation_used=0, recovery_actions=0, consultation_extended=False))
        evidence = before != scope or (result.get('new_evidence') and not result.get('cached'))
        if evidence:
            self.data['stalled_actions'] = 0
            self.data['no_progress_escalated'] = False
            self.data.pop('no_progress_consultation_limit', None)
            self.data['reliability_progress'] = dict(scope=scope, preparations=[], preparation_used=0,
                recovery_actions=0, consultation_extended=False, last_action=action, last_kind='verified_progress')
            self.commit()
            return
        if self.data['status'] != 'active':
            self.commit()
            return
        if 'workflow_convergence_v1' in getattr(self, 'spec', {}) and not result.get('cached'):
            from workflow_recovery_v1 import program_failure
            if result.get('category') == 'action_contract' or program_failure(self, result):
                guard.update(last_kind='technical_recovery_not_geometry_progress', last_action=action)
                self.commit()
                return
        coordination = COORDINATION.get(action) == result.get('status') and action in COORDINATION
        preparation = (action in PREPARATION_ACTIONS and result.get('new_information') is True
            and result.get('status') not in ('rejected_by_controller', 'not_applicable')) or coordination
        preparation = preparation and not result.get('cached')
        identity = object_hash([action, result])
        if self.data['no_progress_escalated']:
            guard['recovery_actions'] += 1
            self.data['stalled_actions'] += 1
            if action == 'consult_role' and coordination and not guard['consultation_extended']:
                guard['consultation_extended'] = True
            window = CONSULTATION_WINDOW if guard['consultation_extended'] else GLOBAL_WINDOW
            self.data['no_progress_consultation_limit'] = STALLED_LIMIT + window
            if guard['recovery_actions'] >= window:
                self.data.update(status='paused_no_progress',
                    stop_reason='Bounded global recovery produced no verified evidence or stage transition')
            guard.update(last_kind='bounded_global_recovery', last_action=action)
        elif preparation and guard['preparation_used'] < PREPARATION_ALLOWANCE and identity not in guard['preparations']:
            guard['preparations'].append(identity)
            guard['preparation_used'] += 1
            guard.update(last_kind='preparation_not_experimental_progress', last_action=action)
        else:
            self.data['stalled_actions'] += 1
            guard.update(last_kind='unchanged_action', last_action=action)
            if self.data['stalled_actions'] >= STALLED_LIMIT:
                self.data['no_progress_escalated'] = True
                guard['recovery_actions'] = 0
                self.data['no_progress_consultation_limit'] = STALLED_LIMIT + GLOBAL_WINDOW
                if not self.data.get('pending'):
                    self.data['pending'] = dict(kind='no_progress',
                        reason='Eight unchanged actions; bounded global recovery window remains')
        self.commit()
