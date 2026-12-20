/** PostgreSQL connection and schema lifecycle for the API server. */

const { Pool } = require('pg');

let connectionPromise = null;
let pool = null;

const getDatabaseUrl = () =>
  process.env.DATABASE_URL || 'postgresql://sentryfl:sentryfl@127.0.0.1:5432/sentryfl';

const schemaStatements = [
  `CREATE TABLE IF NOT EXISTS users (
    user_id VARCHAR(120) PRIMARY KEY,
    username VARCHAR(120) NOT NULL UNIQUE,
    password TEXT NOT NULL,
    role VARCHAR(20) NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
  )`,
  `CREATE TABLE IF NOT EXISTS audit_logs (
    log_id UUID PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    user_id VARCHAR(120),
    username VARCHAR(120),
    action VARCHAR(120) NOT NULL,
    resource_type VARCHAR(80),
    resource_id VARCHAR(120),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    ip_address VARCHAR(120),
    success BOOLEAN NOT NULL DEFAULT TRUE,
    error_message TEXT
  )`,
  `CREATE TABLE IF NOT EXISTS experiments (
    experiment_id VARCHAR(120) PRIMARY KEY,
    user_id VARCHAR(120) NOT NULL,
    username VARCHAR(120),
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    status VARCHAR(40) NOT NULL DEFAULT 'queued',
    current_round INTEGER NOT NULL DEFAULT 0,
    total_rounds INTEGER NOT NULL DEFAULT 0,
    start_time TIMESTAMPTZ,
    end_time TIMESTAMPTZ,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
  )`,
  `CREATE TABLE IF NOT EXISTS mia_report_requests (
    request_id UUID PRIMARY KEY,
    experiment_id VARCHAR(120) NOT NULL,
    client_user_id VARCHAR(120) NOT NULL,
    client_username VARCHAR(120) NOT NULL,
    request_note TEXT,
    status VARCHAR(30) NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'sent', 'rejected')),
    mia_report JSONB,
    admin_user_id VARCHAR(120),
    admin_username VARCHAR(120),
    admin_note TEXT,
    requested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    sent_at TIMESTAMPTZ
  )`,
  `CREATE TABLE IF NOT EXISTS experiment_metrics (
    experiment_id VARCHAR(120) NOT NULL,
    round_number INTEGER NOT NULL,
    metric_category VARCHAR(40) NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (experiment_id, round_number, metric_category)
  )`,
  `CREATE TABLE IF NOT EXISTS config_templates (
    config_id UUID PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    config JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_public BOOLEAN NOT NULL DEFAULT FALSE,
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    version INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
  )`,
  'CREATE INDEX IF NOT EXISTS experiments_user_created_idx ON experiments (user_id, created_at DESC)',
  'CREATE INDEX IF NOT EXISTS experiment_metrics_exp_cat_idx ON experiment_metrics (experiment_id, metric_category, round_number ASC)',
  'CREATE INDEX IF NOT EXISTS mia_requests_client_idx ON mia_report_requests (client_user_id, requested_at DESC)',
  'CREATE INDEX IF NOT EXISTS mia_requests_status_idx ON mia_report_requests (status, requested_at DESC)',
  'CREATE INDEX IF NOT EXISTS audit_logs_timestamp_idx ON audit_logs (timestamp DESC)',
  'CREATE INDEX IF NOT EXISTS audit_logs_user_idx ON audit_logs (user_id)',
  'CREATE INDEX IF NOT EXISTS audit_logs_resource_idx ON audit_logs (resource_type, resource_id)',
  `CREATE TABLE IF NOT EXISTS model_feedback (
    feedback_id UUID PRIMARY KEY,
    experiment_id VARCHAR(120) NOT NULL,
    round_number INTEGER,
    user_id VARCHAR(120) NOT NULL,
    username VARCHAR(120) NOT NULL,
    sentiment VARCHAR(40) NOT NULL DEFAULT 'needs_improvement' CHECK (sentiment IN ('working_well', 'needs_improvement', 'recommend_revert')),
    rating INTEGER CHECK (rating >= 1 AND rating <= 5),
    comment TEXT NOT NULL,
    reverted BOOLEAN NOT NULL DEFAULT FALSE,
    admin_note TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
  )`,
  'CREATE INDEX IF NOT EXISTS model_feedback_exp_idx ON model_feedback (experiment_id, created_at DESC)',
  'CREATE INDEX IF NOT EXISTS model_feedback_user_idx ON model_feedback (user_id, created_at DESC)',
  `CREATE TABLE IF NOT EXISTS system_settings (
    setting_key VARCHAR(120) PRIMARY KEY,
    setting_value TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
  )`,
  `CREATE TABLE IF NOT EXISTS client_finetune_sessions (
    session_id UUID PRIMARY KEY,
    experiment_id VARCHAR(120) NOT NULL,
    user_id VARCHAR(120) NOT NULL,
    username VARCHAR(120) NOT NULL,
    session_name VARCHAR(160),
    requested_rounds INTEGER NOT NULL DEFAULT 3,
    start_round INTEGER NOT NULL DEFAULT 0,
    local_epochs INTEGER NOT NULL DEFAULT 5,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
  )`,
  'CREATE INDEX IF NOT EXISTS client_finetune_sessions_user_idx ON client_finetune_sessions (user_id, created_at DESC)',
  'CREATE INDEX IF NOT EXISTS client_finetune_sessions_exp_idx ON client_finetune_sessions (experiment_id, created_at DESC)',
];

const createPool = () => {
  if (process.env.NODE_ENV === 'test') {
    const { newDb } = require('pg-mem');
    const memoryDb = newDb({ autoCreateForeignKeyIndices: true });
    const pg = memoryDb.adapters.createPg();
    return { pool: new pg.Pool(), close: async () => {} };
  }

  return {
    pool: new Pool({
      connectionString: getDatabaseUrl(),
      connectionTimeoutMillis: Number(process.env.DB_CONNECT_TIMEOUT_MS) || 10000,
      max: Number(process.env.DB_POOL_MAX) || 10,
    }),
    close: async () => pool?.end(),
  };
};

const connect = async () => {
  if (pool) {
    return pool;
  }

  if (!connectionPromise) {
    connectionPromise = Promise.resolve()
      .then(async () => {
        const created = createPool();
        pool = created.pool;
        for (const statement of schemaStatements) {
          await pool.query(statement);
        }
        return pool;
      })
      .catch((err) => {
        pool = null;
        connectionPromise = null;
        throw err;
      });
  }

  return connectionPromise;
};

const disconnect = async () => {
  connectionPromise = null;
  if (pool) {
    await pool.end();
  }
  pool = null;
};

const isConnected = () => Boolean(pool);

const query = async (text, values = []) => {
  if (!pool) {
    await connect();
  }
  return pool.query(text, values);
};

module.exports = {
  connect,
  disconnect,
  isConnected,
  getDatabaseUrl,
  query,
};
