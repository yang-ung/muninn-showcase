"""Task-level statistics shared by the CLI and future assignment logic."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from statistics import mean


@dataclass(frozen=True)
class _ObservedBackend:
    """Execution identity, kept distinct from a selectable routing candidate."""
    backend: str
    model: str = ''


def _recorded_candidate(backend, model):
    from ..routing import Candidate
    if backend in ('codex_cli', 'claude_cli', 'fake'):
        return Candidate(backend, model)
    return _ObservedBackend(backend, model or '')


def _average(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def collect_stats(store, since='30d', by='role', *, at=None):
    if since not in ('7d', '30d', 'all'):
        raise ValueError('since must be 7d, 30d or all')
    if by not in ('role', 'model', 'role_version','agent'):
        raise ValueError('by must be role, model, role_version or agent')
    at = at or datetime.now(timezone.utc)
    cutoff = None if since == 'all' else (at - timedelta(days=int(since[:-1]))).isoformat()
    # SQLite's date parser also handles existing timestamps with other UTC offsets.
    where = '' if cutoff is None else ' WHERE julianday(r.created) >= julianday(?)'
    params = () if cutoff is None else (cutoff,)
    tasks = store.rows('SELECT t.* FROM tasks t JOIN runs r ON r.id=t.run_id' + where, params)
    scores = store.rows('SELECT s.* FROM scores s JOIN runs r ON r.id=s.run_id' + where + ' ORDER BY julianday(s.created), s.id', params)
    calls = store.rows('SELECT c.* FROM calls c JOIN runs r ON r.id=c.run_id' + where, params)
    feedback = store.rows('SELECT f.* FROM memory_feedback f JOIN runs r ON r.id=f.run_id' + where, params)
    contexts = store.rows('SELECT c.note_id FROM context_notes c JOIN runs r ON r.id=c.run_id' + where, params)
    latest, ratings, usage = {}, defaultdict(Counter), defaultdict(list)
    latest_ratings = {}
    missing = []
    for score in scores:
        key = (score['run_id'], score['task_id'])
        if score['source'] == 'user' and score['metric'] == 'rating':
            latest_ratings[key] = score['value']
        if score['source'] in ('llm', 'auto'):
            latest[key, score['metric']] = score['value']
        if score['source'] == 'llm' and score['metric'] == 'quality':
            try:
                text = json.loads(score['detail'] or '{}').get('missing_memory', '')
            except (ValueError, AttributeError):
                text = ''
            if text:
                missing.append(dict(run_id=score['run_id'], task_id=score['task_id'], text=text, created=score['created']))
    for (run_id,task_id),value in latest_ratings.items():
        ratings[run_id]['up' if value > 0 else 'down'] += 1
    for call in calls:
        usage[call['run_id'], call['task_id']].append(call)
    grouped = defaultdict(list)
    agent_ids={r['id']:r['agent_id'] for r in store.rows('SELECT id,agent_id FROM team_steps')} if by=='agent' else {}
    for task in tasks:
        if by == 'agent':
            group=agent_ids.get(task['id'],'legacy:'+task['role'])
        elif by == 'role':
            group = task['role']
        elif by == 'model':
            group = f"{task['backend'] or 'unknown'}/{task['model'] or 'default'}"
        else:
            group = f"{task['role']}/v{task['role_version'] if task['role_version'] is not None else 'unknown'}"
        grouped[group].append(task)
    model_calls = defaultdict(list)
    if by == 'model':
        for call in calls:
            group = f"{call['backend'] or 'unknown'}/{call['model'] or 'default'}"
            model_calls[group].append(call)
            grouped.setdefault(group, [])
    agent_names={}
    if by=='agent':
        from ..agents import AgentRegistry
        agent_names={a['id']:a['name']for a in AgentRegistry(store.home,store).list()}
    groups = []
    for group, members in sorted(grouped.items()):
        keys = [(t['run_id'], t['id']) for t in members]
        task_calls = model_calls[group] if by == 'model' else [c for key in keys for c in usage[key]]
        counts = Counter(t['status'] for t in members)
        tokens = [sum(v for v in (c['tokens_in'], c['tokens_out']) if v is not None)
                  for c in task_calls if c['tokens_in'] is not None or c['tokens_out'] is not None]
        costs = [c['cost_usd'] for c in task_calls if c['cost_usd'] is not None]
        groups.append(dict(group=group,group_label=agent_names.get(group,group), tasks=len(members), succeeded=counts['succeeded'],
            succeeded_with_issues=counts['succeeded_with_issues'],
            succeeded_rate=counts['succeeded'] / len(members) if members else None,
            succeeded_with_issues_rate=counts['succeeded_with_issues'] / len(members) if members else None,
            success_rate=(counts['succeeded'] + counts['succeeded_with_issues']) / len(members) if members else None,
            avg_attempts=_average(t['attempts'] for t in members),
            avg_quality=_average(latest.get((key, 'quality')) for key in keys),
            avg_acceptance_met=_average(latest.get((key, 'acceptance_met')) for key in keys),
            avg_duration_s=_average(latest.get((key, 'duration_s')) for key in keys),
            total_tokens=sum(tokens) if tokens else None, total_cost_usd=sum(costs) if costs else None,
            token_unknown_calls=sum(c['tokens_in'] is None or c['tokens_out'] is None for c in task_calls),
            cost_unknown_calls=sum(c['cost_usd'] is None for c in task_calls),
            user_up=sum(ratings[t['run_id']]['up'] for t in members),
            user_down=sum(ratings[t['run_id']]['down'] for t in members)))
    verdicts = Counter(f['verdict'] for f in feedback)
    wrong = Counter(f['note_id'] for f in feedback if f['verdict'] == 'wrong')
    memory = dict(context_notes=len({c['note_id'] for c in contexts}), feedback_count=len(feedback),
                  counts={v: verdicts[v] for v in ('helpful', 'irrelevant', 'wrong')},
                  ratios={v: verdicts[v] / len(feedback) if feedback else None for v in ('helpful', 'irrelevant', 'wrong')},
                  cleanup_candidates=[dict(note_id=id, wrong_count=n) for id, n in sorted(wrong.items(), key=lambda x: (-x[1], x[0])) if n >= 2],
                  missing_memory=list(reversed(missing))[:5])
    return dict(since=since, by=by, groups=groups, memory=memory)


def render_stats(result):
    def number(value):
        return '—' if value is None else f'{value:.3f}'
    def percent(value):
        return '—' if value is None else f'{value:.1%}'
    lines = [f"성적표 ({result['since']}, {result['by']})", '',
             '| 그룹 | 작업 | 성공 | 지적 있음 | 평균 시도 | quality | acceptance | 초 | 토큰 | 비용 USD | up/down |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for group in result['groups']:
        lines.append(f"| {group['group']} | {group['tasks']} | {group['succeeded']} ({percent(group['succeeded_rate'])}) "
                     f"| {group['succeeded_with_issues']} ({percent(group['succeeded_with_issues_rate'])}) "
                     f"| {number(group['avg_attempts'])} | {number(group['avg_quality'])} | {percent(group['avg_acceptance_met'])} "
                     f"| {number(group['avg_duration_s'])} | {number(group['total_tokens'])} | {number(group['total_cost_usd'])} "
                     f"| {group['user_up']}/{group['user_down']} |")
        if group['token_unknown_calls'] or group['cost_unknown_calls']:
            lines.append(f"사용량 미보고 ({group['group']}): 토큰 {group['token_unknown_calls']}회, 비용 {group['cost_unknown_calls']}회. 합계는 보고된 값만 포함.")
    lines += ['', '비용·토큰은 호출 모델 기준' if result['by'] == 'model' else '작업에 딸린 리뷰/심사 비용 포함']
    memory = result['memory']
    lines += ['', '기억 품질', f"컨텍스트 노트: {memory['context_notes']}, 판정: {memory['feedback_count']}",
              ', '.join(f"{v}: {percent(p)}" for v, p in memory['ratios'].items()), '정리 후보 (wrong ≥ 2):']
    lines += [f"- {n['note_id']}: {n['wrong_count']}" for n in memory['cleanup_candidates']] or ['None']
    lines += ['최근 missing_memory:']
    lines += [f"- {m['run_id']}/{m['task_id']}: {m['text']}" for m in memory['missing_memory']] or ['None']
    return '\n'.join(lines)


def case_score(status, checks, quality, roles_ok, detail=None):
    """Brief 06's normalized case score (missing checks have no weight)."""
    detail = json.loads(detail) if isinstance(detail,str) else detail or {}
    if detail.get('required_passed') is False:
        return 0.
    if status not in ('succeeded', 'succeeded_with_issues'):
        return 0.
    weighted = .4 * ((quality or 1) - 1) / 4 + .1 * bool(roles_ok)
    return (weighted + .5 * bool(checks)) if checks is not None else weighted / .5


def routing_stats(store, role, *, at=None):
    """One observation per task, plus isolated regression task assignments."""
    at = at or datetime.now(timezone.utc)
    cutoff = (at - timedelta(days=30)).isoformat()
    tasks = store.rows('''SELECT t.* FROM tasks t JOIN runs r ON r.id=t.run_id
        WHERE t.role=? AND julianday(r.created)>=julianday(?) AND t.status NOT IN ('pending','running')''', (role, cutoff))
    scores = store.rows('SELECT * FROM scores ORDER BY julianday(created),id')
    ratings, qualities = {}, {}
    for s in scores:
        if s['source'] == 'user' and s['metric'] == 'rating':
            ratings[s['run_id'], s['task_id']] = int(s['value'] > 0)
        if s['source'] == 'llm' and s['metric'] == 'quality':
            qualities[s['run_id'], s['task_id']] = s['value']
    observations = defaultdict(list)
    excluded = {s['run_id'] for s in scores if s['metric']=='env_error' and s['value']==1}
    for task in tasks:
        if task['status'] in ('cancelled','interrupted') or task['run_id'] in excluded:
            continue
        key = task['run_id'], task['id']
        quality = qualities.get(key)
        rating = ratings.get(key, ratings.get((task['run_id'], None)))
        success = {'succeeded': 1., 'succeeded_with_issues': .5}.get(task['status'], 0.)
        score = rating if rating is not None else success if quality is None else .6 * success + .4 * (quality - 1) / 4
        observations[_recorded_candidate(task['backend'] or 'fake', task['model'])].append((score, int(task['status'] in ('succeeded', 'succeeded_with_issues')), quality))
    results = store.rows('''SELECT er.* FROM eval_results er JOIN evals e ON e.id=er.eval_id
        WHERE julianday(e.created)>=julianday(?)''', (cutoff,))
    for row in results:
        detail = json.loads(row['detail_json'] or '{}')
        if detail.get('env_error') or row['status'] in ('cancelled','interrupted'):
            continue
        score = case_score(row['status'], row['grade_checks_passed'], row['grade_quality'], row['expect_roles_ok'], row['detail_json'])
        for task in detail.get('task_assignments', []):
            if task['role'] == role:
                observations[_recorded_candidate(task['backend'], task.get('model'))].append((score, int(row['status'] in ('succeeded', 'succeeded_with_issues')), row['grade_quality']))
    return {candidate: dict(samples=len(values), score=mean(v[0] for v in values),
            success_rate=mean(v[1] for v in values), avg_quality=_average(v[2] for v in values))
            for candidate, values in observations.items()}


def performance_summary(store):
    lines = ['Role performance (30d):']
    for role in ('developer', 'researcher', 'writer'):
        for candidate, stats in routing_stats(store, role).items():
            lines.append(f'{role} {candidate.backend}/{candidate.model or "default"}: success={stats["success_rate"]:.1%}, quality={stats["avg_quality"]}, samples={stats["samples"]}')
    return '\n'.join(lines)
