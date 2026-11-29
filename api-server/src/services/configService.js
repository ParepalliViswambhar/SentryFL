/** PostgreSQL persistence service for experiment configuration templates. */

const db = require('../db/connection');

const toConfigObject = (row) => ({
  ...(row.config || {}),
  id: row.config_id,
  name: row.name,
  is_public: Boolean(row.is_public),
  tags: Array.isArray(row.tags) ? row.tags : [],
  version: row.version || 1,
  created_at: row.created_at instanceof Date ? row.created_at.toISOString() : row.created_at,
  updated_at: row.updated_at instanceof Date ? row.updated_at.toISOString() : row.updated_at,
});

const saveConfigTemplate = async (configData) => {
  const { id, name, is_public = false, tags = [], version = 1, created_at, updated_at } = configData;
  const result = await db.query(
    `INSERT INTO config_templates (config_id, name, config, is_public, tags, version, created_at, updated_at)
     VALUES ($1, $2, $3::jsonb, $4, $5::jsonb, $6, $7, $8)
     ON CONFLICT (config_id) DO UPDATE SET
       name = EXCLUDED.name,
       config = EXCLUDED.config,
       is_public = EXCLUDED.is_public,
       tags = EXCLUDED.tags,
       version = EXCLUDED.version,
       updated_at = EXCLUDED.updated_at
     RETURNING *`,
    [
      id,
      name,
      JSON.stringify(configData),
      Boolean(is_public),
      JSON.stringify(tags || []),
      version,
      created_at || new Date().toISOString(),
      updated_at || new Date().toISOString(),
    ]
  );
  return toConfigObject(result.rows[0]);
};

const listConfigTemplates = async ({ isPublic, tags } = {}) => {
  const result = await db.query('SELECT * FROM config_templates ORDER BY created_at DESC');
  let configs = result.rows.map(toConfigObject);
  if (isPublic !== undefined) {
    configs = configs.filter((c) => c.is_public === isPublic);
  }
  if (tags) {
    const tagArray = String(tags).split(',').map((t) => t.trim());
    configs = configs.filter((c) => tagArray.some((t) => c.tags && c.tags.includes(t)));
  }
  return configs;
};

const getConfigTemplate = async (id) => {
  const result = await db.query('SELECT * FROM config_templates WHERE config_id = $1', [id]);
  return result.rows[0] ? toConfigObject(result.rows[0]) : null;
};

const deleteConfigTemplate = async (id) => {
  const result = await db.query('DELETE FROM config_templates WHERE config_id = $1', [id]);
  return result.rowCount > 0;
};

module.exports = {
  saveConfigTemplate,
  listConfigTemplates,
  getConfigTemplate,
  deleteConfigTemplate,
};
