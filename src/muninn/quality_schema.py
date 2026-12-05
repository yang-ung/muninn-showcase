"""SQL imported by the central, ordered Store migration. No runtime DDL here."""
QUALITY_SCHEMA = '''
CREATE TABLE IF NOT EXISTS call_budgets(
 run_id TEXT PRIMARY KEY, created REAL NOT NULL, max_calls INTEGER NOT NULL,
 max_wall_seconds REAL NOT NULL);
CREATE TABLE IF NOT EXISTS call_reservations(
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL, purpose TEXT NOT NULL, request_id TEXT NOT NULL,
 status TEXT NOT NULL, reserved REAL NOT NULL, finished REAL, duration_s REAL,
 tokens_in INTEGER, tokens_out INTEGER, cost_usd REAL, error TEXT,
 UNIQUE(run_id,request_id));
CREATE INDEX IF NOT EXISTS call_reservations_run ON call_reservations(run_id,reserved);
CREATE TABLE IF NOT EXISTS assignment_manifests(
 run_id TEXT NOT NULL, task_id TEXT NOT NULL, manifest_json TEXT NOT NULL,
 PRIMARY KEY(run_id,task_id));
CREATE TABLE IF NOT EXISTS memory_selections(
 run_id TEXT NOT NULL, task_id TEXT NOT NULL, note_id TEXT NOT NULL, note_hash TEXT NOT NULL,
 rank INTEGER NOT NULL, reason_json TEXT NOT NULL, search_version TEXT NOT NULL,
 PRIMARY KEY(run_id,task_id,note_id));
CREATE TABLE IF NOT EXISTS call_contexts(
 call_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, task_id TEXT,
 role TEXT NOT NULL, role_version INTEGER NOT NULL, role_hash TEXT NOT NULL,
 backend TEXT NOT NULL, model TEXT, evaluation_version TEXT, task_type TEXT,
 input_contract_hash TEXT, status TEXT NOT NULL, schema_valid INTEGER, quality REAL,
 quality_metric TEXT, required_passed INTEGER, environment_error INTEGER NOT NULL DEFAULT 0,
 started TEXT, finished TEXT);
CREATE INDEX IF NOT EXISTS call_contexts_role ON call_contexts(role,role_version,started);
CREATE TABLE IF NOT EXISTS improvement_cycles(
 id TEXT PRIMARY KEY, role TEXT NOT NULL, status TEXT NOT NULL,
 created TEXT NOT NULL, finished TEXT, baseline_hash TEXT NOT NULL,
 candidate_hash TEXT, manifest_json TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS improvement_role_claim ON improvement_cycles(role)
 WHERE status IN ('generating','evaluating','promoting','monitoring','needs_attention');
CREATE TABLE IF NOT EXISTS improvement_observations(
 cycle_id TEXT NOT NULL, run_id TEXT NOT NULL, task_id TEXT NOT NULL,
 role_version INTEGER NOT NULL, backend TEXT NOT NULL, model TEXT,
 evaluation_version TEXT NOT NULL, task_type TEXT NOT NULL, score REAL,
 required_passed INTEGER, created TEXT NOT NULL,
 PRIMARY KEY(cycle_id,run_id,task_id));
'''
