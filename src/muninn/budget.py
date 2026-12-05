"""Durable call reservations. Reserving consumes a slot, including failed calls."""
import json
import math
import time
from uuid import uuid4

from .roles import role_digest


class BudgetExceeded(RuntimeError):
    pass


def _limits(max_calls, max_wall_seconds):
    if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 1:
        raise ValueError('max_calls must be a positive integer')
    if isinstance(max_wall_seconds, bool) or not isinstance(max_wall_seconds, (int, float)) or not math.isfinite(max_wall_seconds) or max_wall_seconds <= 0:
        raise ValueError('max_wall_seconds must be positive and finite')


def reserve_call(store, run_id, purpose, request_id, max_calls=60, max_wall_seconds=7200, *, unlimited=False):
    _limits(max_calls, max_wall_seconds)
    if type(unlimited) is not bool:
        raise ValueError('unlimited must be boolean')
    if not all(isinstance(v, str) and v.strip() for v in (run_id, purpose, request_id)):
        raise ValueError('Run, purpose and request IDs are required')
    instant = time.time()
    with store.lock:
        db = store.db
        db.execute('BEGIN IMMEDIATE')
        try:
            existing = db.execute('SELECT * FROM call_reservations WHERE run_id=? AND request_id=?', (run_id, request_id)).fetchone()
            if existing:
                if existing['purpose'] != purpose:
                    raise ValueError('Reservation request ID reused for a different purpose')
                db.rollback()
                return dict(existing, acquired=False)
            # Zero marks ordinary operation without a total limit in the durable ledger.
            db.execute('INSERT OR IGNORE INTO call_budgets VALUES(?,?,?,?)', (run_id, instant, 0 if unlimited else max_calls, 0 if unlimited else max_wall_seconds))
            if unlimited:
                db.execute('UPDATE call_budgets SET max_calls=0,max_wall_seconds=0 WHERE run_id=?', (run_id,))
            else:
                # Explicit evaluation budgets can tighten their persisted bounds.
                db.execute('UPDATE call_budgets SET max_calls=min(max_calls,?),max_wall_seconds=min(max_wall_seconds,?) WHERE run_id=?', (max_calls, max_wall_seconds, run_id))
            budget = db.execute('SELECT * FROM call_budgets WHERE run_id=?', (run_id,)).fetchone()
            count = db.execute('SELECT count(*) FROM call_reservations WHERE run_id=?', (run_id,)).fetchone()[0]
            if (budget['max_calls'] and count >= budget['max_calls']) or (budget['max_wall_seconds'] and instant - budget['created'] >= budget['max_wall_seconds']):
                db.commit()
                raise BudgetExceeded('Call or wall-time budget exhausted: ' + run_id)
            id = 'bc-' + uuid4().hex
            db.execute('INSERT INTO call_reservations(id,run_id,purpose,request_id,status,reserved) VALUES(?,?,?,?,?,?)',
                       (id, run_id, purpose, request_id, 'reserved', instant))
            row = db.execute('SELECT * FROM call_reservations WHERE id=?', (id,)).fetchone()
            db.commit()
            return dict(row, acquired=True)
        except BaseException:
            db.rollback()
            raise


def finish_call(store, reservation_id, *, duration_s=None, tokens_in=None, tokens_out=None, cost_usd=None, error=None):
    for value in (duration_s, tokens_in, tokens_out, cost_usd):
        if value is not None and (isinstance(value, bool) or not math.isfinite(value) or value < 0):
            raise ValueError('Usage must be nonnegative or unknown')
    with store.lock, store.db as db:
        row = db.execute('SELECT * FROM call_reservations WHERE id=?', (reservation_id,)).fetchone()
        if row is None:
            raise ValueError('Unknown reservation')
        if row['status'] == 'reserved':
            db.execute('UPDATE call_reservations SET status=?,finished=?,duration_s=?,tokens_in=?,tokens_out=?,cost_usd=?,error=? WHERE id=?',
                       ('failed' if error else 'finished', time.time(), duration_s, tokens_in, tokens_out, cost_usd, error, reservation_id))
        return dict(db.execute('SELECT * FROM call_reservations WHERE id=?', (reservation_id,)).fetchone())


def budget_status(store, run_id):
    rows = store.rows('SELECT * FROM call_budgets WHERE run_id=?', (run_id,))
    if not rows:
        return None
    budget = dict(rows[0])
    calls = [dict(row) for row in store.rows('SELECT * FROM call_reservations WHERE run_id=? ORDER BY reserved,id', (run_id,))]
    unlimited = budget['max_calls'] == 0 and budget['max_wall_seconds'] == 0
    if unlimited:
        budget.update(max_calls=None, max_wall_seconds=None)
    remaining = None if unlimited else max(0., budget['max_wall_seconds'] - (time.time() - budget['created']))
    costs = [c['cost_usd'] for c in calls]
    return dict(**budget, unlimited=unlimited, used_calls=len(calls), remaining_calls=None if unlimited else max(0, budget['max_calls']-len(calls)),
                remaining_wall_seconds=remaining, calls=calls,
                cost_usd=sum(costs) if costs and all(v is not None for v in costs) else None,
                reported_cost_usd=sum(v for v in costs if v is not None) if any(v is not None for v in costs) else None,
                cost_unknown_calls=sum(v is None for v in costs), usd_limit_enforced=False)


def record_assignment(store, run_id, task_id, *, role, candidates, observed_model=None,
                      observations=None, seed=None, evaluation_version='legacy-v1', reason='', conditions=None):
    from dataclasses import asdict
    manifest = dict(role=role.role, role_version=role.version, role_hash=role_digest(role),
                    candidates=[asdict(c) for c in candidates], backend=role.backend, model=role.model,
                    observed_model=observed_model, observations=observations or [], seed=seed,
                    evaluation_version=evaluation_version, reason=reason, conditions=conditions or {})
    raw = json.dumps(manifest, ensure_ascii=False, sort_keys=True)
    with store.lock, store.db as db:
        existing = db.execute('SELECT manifest_json FROM assignment_manifests WHERE run_id=? AND task_id=?', (run_id,task_id)).fetchone()
        if existing and existing[0] != raw:
            raise ValueError('Assignment is immutable once recorded')
        db.execute('INSERT OR IGNORE INTO assignment_manifests VALUES(?,?,?)', (run_id, task_id, raw))
    return manifest
