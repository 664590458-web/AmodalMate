from dataclasses import dataclass


@dataclass(frozen=True)
class Budget:
    clock: object
    resources: object
    body: object
    now: object

    def check(self, state, stage=None, now=None, operation=None):
        if not self.clock.enabled(state.directory):
            return self.resources.check(state, stage, now, operation)
        seconds = self.clock.elapsed(state.directory, now)
        transactions = state.data['transactions']
        started = transactions[0]['started_at'] if transactions else self.now()
        result = self.resources.check(state, stage, started + seconds, operation)
        if result is None and seconds >= state.spec['resource_limits']['elapsed_seconds']:
            result = dict(limit='elapsed_seconds', allowed=state.spec['resource_limits']['elapsed_seconds'], observed=seconds)
        return result

    def geometry(self, state, stage=None, now=None, operation=None):
        if state.spec.get(self.body.POLICY) != self.body.policy_binding():
            return self.check(state, stage, now, operation)
        result = self.check(state, now=now)
        if result or not state.spec.get('resource_limits'):
            return result
        if stage in ('mm', 'trellis') and operation in (None, 'default'):
            count = sum(row['stage'] == stage and row.get('operation') == 'default' for row in state.data['attempts'])
            key = stage + '_attempts'
            limit = state.spec['resource_limits'][key]
            if count >= limit:
                return dict(limit=key, allowed=limit, observed=count)
        return None
