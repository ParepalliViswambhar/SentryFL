const MockAdapter = require('axios-mock-adapter');
const db = require('../db/connection');
const axiosClient = require('../utils/axiosClient');
const { saveExperiment, getExperiment } = require('./experimentService');
const { cleanupExpiredExperiments } = require('./experimentCleanupService');

const axiosMock = new MockAdapter(axiosClient);

describe('experimentCleanupService (24-hour incomplete expiry)', () => {
  beforeEach(async () => {
    axiosMock.reset();
    await db.query('TRUNCATE TABLE experiments');
    await db.query('TRUNCATE TABLE experiment_metrics');
    await db.query('TRUNCATE TABLE mia_report_requests');
    await db.query('TRUNCATE TABLE model_feedback');
  });

  afterAll(() => {
    axiosMock.restore();
  });

  test('deletes uncompleted experiments older than 24 hours while preserving completed and fresh runs', async () => {
    const now = Date.now();
    const expiredTs = new Date(now - 25 * 60 * 60 * 1000).toISOString();
    const freshTs = new Date(now - 2 * 60 * 60 * 1000).toISOString();

    const oldRunningId = '123e4567-e89b-12d3-a456-426614174801';
    const oldCompletedId = '123e4567-e89b-12d3-a456-426614174802';
    const freshRunningId = '123e4567-e89b-12d3-a456-426614174803';

    await saveExperiment({
      experiment_id: oldRunningId,
      userId: 'user-1',
      username: 'vish',
      config: { experiment_name: 'Stale Running', federation_mode: 'remote' },
      status: 'running',
      current_round: 1,
      total_rounds: 3,
      created_at: expiredTs,
      updated_at: expiredTs,
    });
    await saveExperiment({
      experiment_id: oldCompletedId,
      userId: 'user-1',
      username: 'vish',
      config: { experiment_name: 'Old Completed', federation_mode: 'remote' },
      status: 'completed',
      current_round: 3,
      total_rounds: 3,
      created_at: expiredTs,
      updated_at: expiredTs,
    });
    await saveExperiment({
      experiment_id: freshRunningId,
      userId: 'user-1',
      username: 'vish',
      config: { experiment_name: 'Fresh Running', federation_mode: 'remote' },
      status: 'running',
      current_round: 1,
      total_rounds: 3,
      created_at: freshTs,
      updated_at: freshTs,
    });

    axiosMock.onGet('/train').reply(200, { experiments: [] });
    axiosMock.onDelete(`/train/${oldRunningId}`).reply(200, { status: 'stopped' });

    const cacheDeleted = [];
    const mockCache = { del: (k) => cacheDeleted.push(k) };

    const res = await cleanupExpiredExperiments({
      force: true,
      experimentCache: mockCache,
    });

    expect(res.deletedIds).toEqual([oldRunningId]);
    expect(cacheDeleted).toContain(`experiment:${oldRunningId}`);

    expect(await getExperiment(oldRunningId)).toBeNull();
    expect(await getExperiment(oldCompletedId)).not.toBeNull();
    expect(await getExperiment(freshRunningId)).not.toBeNull();
  });
});
