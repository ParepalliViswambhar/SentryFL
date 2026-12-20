/**
 * Tests for federated experiment discovery and admin-to-client MIA report workflows.
 */

const request = require('supertest');
const MockAdapter = require('axios-mock-adapter');
const jwt = require('jsonwebtoken');
const db = require('../db/connection');
const { app } = require('../index');
const axiosClient = require('../utils/axiosClient');
const { experimentCache } = require('./experiments');

const axiosMock = new MockAdapter(axiosClient);

const makeToken = (userId, username, role = 'user') =>
  jwt.sign(
    { userId, username, role },
    process.env.JWT_SECRET || 'your-secret-key-change-in-production',
    { expiresIn: '24h' }
  );

describe('Federated Discovery & MIA Report Request/Dispatch Workflow', () => {
  const adminToken = makeToken('admin-uuid-1', 'admin', 'admin');
  const client1Token = makeToken('client-uuid-1', 'client1', 'user');
  const client2Token = makeToken('client-uuid-2', 'client2', 'user');
  const expId = '123e4567-e89b-12d3-a456-426614174111';

  beforeEach(async () => {
    axiosMock.reset();
    experimentCache.flushAll();
    await db.query('TRUNCATE TABLE mia_report_requests');
    await db.query('DELETE FROM client_finetune_sessions');
    await db.query('DELETE FROM system_settings');
    jest.clearAllMocks();
  });

  afterAll(async () => {
    await db.query('DELETE FROM client_finetune_sessions');
    await db.query('DELETE FROM system_settings');
    axiosMock.restore();
  });

  test('clients only discover their own remote experiments while admin/other-client/simulated runs remain isolated', async () => {
    const simulatedId = '123e4567-e89b-12d3-a456-426614174999';
    const otherClientId = '123e4567-e89b-12d3-a456-426614174888';
    const adminRemoteId = '123e4567-e89b-12d3-a456-426614174777';
    axiosMock.onGet('/train').reply(200, {
      experiments: [
        {
          experiment_id: expId,
          userId: 'client-uuid-1',
          status: 'running',
          current_round: 2,
          total_rounds: 10,
          config: { experiment_name: 'Client 1 Run', federation_mode: 'remote' },
        },
        {
          experiment_id: otherClientId,
          userId: 'client-uuid-2',
          status: 'running',
          current_round: 1,
          total_rounds: 5,
          config: { experiment_name: 'Client 2 Run', federation_mode: 'remote' },
        },
        {
          experiment_id: adminRemoteId,
          userId: 'admin-uuid-1',
          status: 'running',
          current_round: 2,
          total_rounds: 10,
          config: { experiment_name: 'Admin Run', federation_mode: 'remote' },
        },
        {
          experiment_id: simulatedId,
          userId: 'client-uuid-1',
          status: 'running',
          current_round: 4,
          total_rounds: 10,
          config: { experiment_name: 'Private Simulated Run', federation_mode: 'simulated' },
        },
      ],
      total: 4,
    });

    const fedRes = await request(app)
      .get('/api/experiments/federated')
      .set('Authorization', `Bearer ${client1Token}`)
      .expect(200);

    expect(fedRes.body.experiments).toHaveLength(1);
    expect(fedRes.body.experiments[0].experiment_id).toBe(expId);

    const adminFedRes = await request(app)
      .get('/api/experiments/federated')
      .set('Authorization', `Bearer ${adminToken}`)
      .expect(200);

    expect(adminFedRes.body.experiments).toHaveLength(3);

    const c2FedRes = await request(app)
      .get('/api/experiments/federated')
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(200);

    expect(c2FedRes.body.experiments).toHaveLength(1);
    expect(c2FedRes.body.experiments[0].experiment_id).toBe(otherClientId);
  });

  test('global-models endpoint shares aggregated remote models with non-contributing clients while hiding round-0, simulated, and owner PII', async () => {
    const unaggregatedId = '123e4567-e89b-12d3-a456-426614174888';
    const simulatedId = '123e4567-e89b-12d3-a456-426614174999';
    axiosMock.onGet('/train').reply(200, {
      experiments: [
        {
          experiment_id: expId,
          userId: 'client-uuid-1',
          username: 'client1',
          status: 'completed',
          current_round: 3,
          total_rounds: 3,
          config: { experiment_name: 'Shared Global Run', federation_mode: 'remote' },
        },
        {
          experiment_id: unaggregatedId,
          userId: 'client-uuid-1',
          username: 'client1',
          status: 'queued',
          current_round: 0,
          total_rounds: 3,
          config: { experiment_name: 'Round 0 Private Run', federation_mode: 'remote' },
        },
        {
          experiment_id: simulatedId,
          userId: 'client-uuid-1',
          status: 'completed',
          current_round: 5,
          total_rounds: 5,
          config: { experiment_name: 'Simulated Run', federation_mode: 'simulated' },
        },
      ],
      total: 3,
    });

    const c2GlobalRes = await request(app)
      .get('/api/experiments/global-models')
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(200);

    expect(c2GlobalRes.body.experiments).toHaveLength(1);
    expect(c2GlobalRes.body.experiments[0]).toMatchObject({
      experiment_id: expId,
      experiment_name: 'Shared Global Run',
      is_owner: false,
      current_round: 3,
    });
    expect(c2GlobalRes.body.experiments[0].username).toBeUndefined();
    expect(c2GlobalRes.body.experiments[0].userId).toBeUndefined();

    axiosMock.onGet(`/train/${expId}/status`).reply(200, {
      experiment_id: expId,
      userId: 'client-uuid-1',
      status: 'completed',
      current_round: 3,
      total_rounds: 3,
      config: { federation_mode: 'remote' },
    });
    axiosMock.onGet(`/api/train/${expId}/model`).reply(200, Buffer.from('pt-bytes'));
    await request(app)
      .get(`/api/experiments/${expId}/model`)
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(200);

    axiosMock.onPost(`/api/train/${expId}/predict`).reply(200, {
      total_windows: 2,
      anomalies_detected: 0,
    });
    await request(app)
      .post(`/api/experiments/${expId}/predict`)
      .set('Authorization', `Bearer ${client2Token}`)
      .send({ csv_text: 'a,b\n1,2\n3,4' })
      .expect(200);
  });

  test('federated-status isolates experiments per owner and hides other client metrics from non-admin callers', async () => {
    axiosMock.onGet(`/train/${expId}/status`).reply(200, {
      experiment_id: expId,
      userId: 'client-uuid-1',
      status: 'running',
      current_round: 2,
      total_rounds: 5,
      config: { federation_mode: 'remote' },
    });
    axiosMock.onGet(`/train/${expId}/metrics/training`).reply(200, {
      metrics: [
        {
          round: 1,
          client_metrics: [
            { client_id: 'client1', num_samples: 21, loss: 0.42, status: 'accepted' },
            { client_id: 'client2', num_samples: 35, loss: 0.31, status: 'accepted' },
          ],
          client_loss: { client1: 0.42, client2: 0.31 },
        },
      ],
    });
    axiosMock.onGet(`/train/${expId}/metrics/privacy`).reply(200, { metrics: [] });
    axiosMock.onGet(`/train/${expId}/metrics/communication`).reply(200, { metrics: [] });

    const clientStatusRes = await request(app)
      .get(`/api/experiments/${expId}/federated-status`)
      .set('Authorization', `Bearer ${client1Token}`)
      .expect(200);

    expect(clientStatusRes.body.training[0].client_metrics).toEqual([
      expect.objectContaining({ client_id: 'client1', loss: 0.42 }),
    ]);
    expect(clientStatusRes.body.training[0].client_loss).toBeUndefined();

    await request(app)
      .get(`/api/experiments/${expId}/federated-status`)
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(403);

    const adminStatusRes = await request(app)
      .get(`/api/experiments/${expId}/federated-status`)
      .set('Authorization', `Bearer ${adminToken}`)
      .expect(200);

    expect(adminStatusRes.body.training[0].client_metrics).toHaveLength(2);
  });

  test('federated-status preserves segmented single-client uploads belonging to the experiment owner', async () => {
    axiosMock.onGet(`/train/${expId}/status`).reply(200, {
      experiment_id: expId,
      userId: 'client-uuid-1',
      status: 'running',
      current_round: 1,
      total_rounds: 3,
      config: { federation_mode: 'remote' },
    });
    axiosMock.onGet(`/train/${expId}/metrics/training`).reply(200, {
      metrics: [
        {
          round: 1,
          client_metrics: [
            { client_id: 'smd-machine-1-1', num_samples: 1779, loss: 0.91, accuracy: 0.89, status: 'accepted' },
          ],
        },
      ],
    });
    axiosMock.onGet(`/train/${expId}/metrics/privacy`).reply(200, { metrics: [] });
    axiosMock.onGet(`/train/${expId}/metrics/communication`).reply(200, { metrics: [] });

    const ownerStatusRes = await request(app)
      .get(`/api/experiments/${expId}/federated-status`)
      .set('Authorization', `Bearer ${client1Token}`)
      .expect(200);

    expect(ownerStatusRes.body.training[0].client_metrics).toEqual([
      expect.objectContaining({ client_id: 'smd-machine-1-1', loss: 0.91, accuracy: 0.89 }),
    ]);
  });

  test('complete MIA report request -> admin live evaluation & send -> client view & download lifecycle', async () => {
    axiosMock.onGet(`/train/${expId}/status`).reply(200, {
      experiment_id: expId,
      userId: 'client-uuid-1',
      status: 'running',
      current_round: 2,
      total_rounds: 5,
    });
    axiosMock.onPost(`/train/${expId}/mia/evaluate`).reply(200, {
      experiment_id: expId,
      experiment_name: 'Client 1 Run',
      round: 2,
      status: 'running',
      privacy: { mechanism: 'dp_fedavg', current_epsilon: 1.24, target_epsilon: 2.0 },
      mia: {
        status: 'measured',
        mia_success_rate: 0.512,
        mia_auc: 0.528,
        leakage_severity: 'LOW',
        chance_baseline: 0.5,
        privacy_leakage: 0.012,
        protocol: 'bounded_threshold_attack',
      },
    });

    // Other client cannot request MIA report on Client 1's experiment
    await request(app)
      .post('/api/mia-reports/request')
      .set('Authorization', `Bearer ${client2Token}`)
      .send({ experiment_id: expId, note: 'Unauthorized cross-client request' })
      .expect(403);

    // 1. Client 1 requests an MIA report
    const createRes = await request(app)
      .post('/api/mia-reports/request')
      .set('Authorization', `Bearer ${client1Token}`)
      .send({ experiment_id: expId, note: 'Check privacy after Round 2' })
      .expect(201);

    const requestId = createRes.body.request.request_id;
    expect(createRes.body.request.status).toBe('pending');
    expect(createRes.body.request.client_username).toBe('client1');

    // 2. Downloading before admin sends fails with 409
    await request(app)
      .get(`/api/mia-reports/${requestId}/download`)
      .set('Authorization', `Bearer ${client1Token}`)
      .expect(409);

    // 3. Non-admin client cannot send/approve MIA report
    await request(app)
      .post(`/api/mia-reports/${requestId}/send`)
      .set('Authorization', `Bearer ${client1Token}`)
      .send({ admin_note: 'self approve attempt' })
      .expect(403);

    // 4. Admin evaluates live MIA and sends report to Client 1
    const sendRes = await request(app)
      .post(`/api/mia-reports/${requestId}/send`)
      .set('Authorization', `Bearer ${adminToken}`)
      .send({ admin_note: 'Verified strong DP protection at Round 2' })
      .expect(200);

    expect(sendRes.body.request.status).toBe('sent');
    expect(sendRes.body.request.mia_report.mia.mia_success_rate).toBeCloseTo(0.512);
    expect(sendRes.body.request.admin_note).toBe('Verified strong DP protection at Round 2');

    // 5. Client 1 lists & downloads their sent report; Client 2 cannot see or download Client 1's report
    const c1List = await request(app)
      .get('/api/mia-reports')
      .set('Authorization', `Bearer ${client1Token}`)
      .expect(200);
    expect(c1List.body.requests).toHaveLength(1);
    expect(c1List.body.requests[0].mia_report.mia.mia_auc).toBeCloseTo(0.528);

    const c2List = await request(app)
      .get('/api/mia-reports')
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(200);
    expect(c2List.body.requests).toHaveLength(0);

    await request(app)
      .get(`/api/mia-reports/${requestId}/download`)
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(403);

    const dlRes = await request(app)
      .get(`/api/mia-reports/${requestId}/download`)
      .set('Authorization', `Bearer ${client1Token}`)
      .expect(200);
    expect(JSON.parse(dlRes.text).mia.leakage_severity).toBe('LOW');
  });

  test('admin can reject an MIA report request cleanly', async () => {
    axiosMock.onGet(`/train/${expId}/status`).reply(200, {
      experiment_id: expId,
      userId: 'client-uuid-1',
      status: 'running',
    });

    const createRes = await request(app)
      .post('/api/mia-reports/request')
      .set('Authorization', `Bearer ${client1Token}`)
      .send({ experiment_id: expId, note: 'Too early check' })
      .expect(201);

    const requestId = createRes.body.request.request_id;
    const rejRes = await request(app)
      .post(`/api/mia-reports/${requestId}/reject`)
      .set('Authorization', `Bearer ${adminToken}`)
      .send({ admin_note: 'Wait until Round 5 before evaluating MIA' })
      .expect(200);

    expect(rejRes.body.request.status).toBe('rejected');
    expect(rejRes.body.request.admin_note).toBe('Wait until Round 5 before evaluating MIA');
  });

  test('enforces single Active Global Model across global-models, model, predict, and feedback', async () => {
    const activeId = '123e4567-e89b-12d3-a456-426614174201';
    const oldId = '123e4567-e89b-12d3-a456-426614174202';

    const remoteRuns = [
      {
        experiment_id: activeId,
        userId: 'client-uuid-1',
        status: 'completed',
        current_round: 3,
        total_rounds: 3,
        config: { experiment_name: 'Active SMD Global', federation_mode: 'remote', dataset: 'SMD', model_type: 'patch_plm' },
      },
      {
        experiment_id: oldId,
        userId: 'client-uuid-1',
        status: 'completed',
        current_round: 3,
        total_rounds: 3,
        config: { experiment_name: 'Old NSL Global', federation_mode: 'remote', dataset: 'NSL-KDD', model_type: 'patch_plm' },
      },
    ];
    axiosMock.onGet('/train').reply(200, { experiments: remoteRuns, total: 2 });
    axiosMock.onGet(`/train/${activeId}/status`).reply(200, remoteRuns[0]);
    axiosMock.onGet(`/train/${oldId}/status`).reply(200, remoteRuns[1]);
    axiosMock.onPost(`/api/train/${activeId}/predict`).reply(200, { predicted_label: 'Normal', anomaly_score: 0.12 });

    // Non-admin cannot promote an active global model
    await request(app)
      .post(`/api/experiments/${activeId}/set-active`)
      .set('Authorization', `Bearer ${client1Token}`)
      .expect(403);

    // Admin promotes activeId as the single platform-wide Active Global Model
    const setRes = await request(app)
      .post(`/api/experiments/${activeId}/set-active`)
      .set('Authorization', `Bearer ${adminToken}`)
      .expect(200);
    expect(setRes.body.is_active_global).toBe(true);
    expect(setRes.body.active_global_model_id).toBe(activeId);

    // Any client calling /global-models receives strictly 1 Active Global Model
    const gmRes = await request(app)
      .get('/api/experiments/global-models')
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(200);
    expect(gmRes.body.experiments).toHaveLength(1);
    expect(gmRes.body.experiments[0].experiment_id).toBe(activeId);
    expect(gmRes.body.experiments[0].is_active_global).toBe(true);

    // Non-owner client2 is blocked (403) from older non-active models across model, predict, and feedback
    await request(app)
      .get(`/api/experiments/${oldId}/model`)
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(403);
    await request(app)
      .post(`/api/experiments/${oldId}/predict`)
      .set('Authorization', `Bearer ${client2Token}`)
      .send({ csv_text: '0.1,0.2,0.3' })
      .expect(403);
    await request(app)
      .post('/api/feedback')
      .set('Authorization', `Bearer ${client2Token}`)
      .send({ experiment_id: oldId, round_number: 3, sentiment: 'recommend_revert', rating: 1, comment: 'Old model check' })
      .expect(403);

    // Non-owner client2 can predict and submit feedback on the promoted Active Global Model
    const predRes = await request(app)
      .post(`/api/experiments/${activeId}/predict`)
      .set('Authorization', `Bearer ${client2Token}`)
      .send({ csv_text: '0.1,0.2,0.3' })
      .expect(200);
    expect(predRes.body.predicted_label).toBe('Normal');

    const fbRes = await request(app)
      .post('/api/feedback')
      .set('Authorization', `Bearer ${client2Token}`)
      .send({ experiment_id: activeId, round_number: 3, sentiment: 'working_well', rating: 5, comment: 'Active global model works well' })
      .expect(201);
    expect(fbRes.body.feedback.experiment_id).toBe(activeId);
  });

  test('clients isolate finetuning sessions on Active Global Model across federated discovery, status, and DELETE', async () => {
    const activeId = '123e4567-e89b-12d3-a456-426614174301';
    const oldId = '123e4567-e89b-12d3-a456-426614174302';

    const activeRun = {
      experiment_id: activeId,
      userId: 'client-uuid-1',
      status: 'completed',
      current_round: 3,
      total_rounds: 3,
      config: { experiment_name: 'Global Base Model', federation_mode: 'remote', dataset: 'SMD', model_type: 'patch_plm' },
    };
    const oldRun = {
      experiment_id: oldId,
      userId: 'client-uuid-1',
      status: 'completed',
      current_round: 3,
      total_rounds: 3,
      config: { experiment_name: 'Inactive Old Model', federation_mode: 'remote', dataset: 'SMD', model_type: 'patch_plm' },
    };

    axiosMock.onGet('/train').reply(200, { experiments: [activeRun, oldRun], total: 2 });
    axiosMock.onGet(`/train/${activeId}/status`).reply(200, activeRun);
    axiosMock.onGet(`/train/${oldId}/status`).reply(200, oldRun);
    axiosMock.onPost(`/api/train/${activeId}/extend`).reply(200, {
      experiment_id: activeId,
      status: 'running',
      current_round: 3,
      total_rounds: 6,
    });
    axiosMock.onGet(`/train/${activeId}/metrics/training`).reply(200, {
      metrics: [
        {
          round: 4,
          client_metrics: [
            { client_id: 'client1', num_samples: 100, loss: 0.14, status: 'accepted' },
            { client_id: 'client2', num_samples: 85, loss: 0.32, status: 'accepted' },
          ],
        },
      ],
    });
    axiosMock.onGet(`/train/${activeId}/metrics/privacy`).reply(200, { metrics: [] });
    axiosMock.onGet(`/train/${activeId}/metrics/communication`).reply(200, { metrics: [] });

    await request(app)
      .post(`/api/experiments/${activeId}/set-active`)
      .set('Authorization', `Bearer ${adminToken}`)
      .expect(200);

    // Finetuning on an inactive old model is rejected (403)
    await request(app)
      .post(`/api/experiments/${oldId}/finetune-session`)
      .set('Authorization', `Bearer ${client2Token}`)
      .send({ session_name: 'Disallowed Session', additional_rounds: 2, local_epochs: 3 })
      .expect(403);

    // Client2 starts a finetuning session onto the single Active Global Model
    const ftRes = await request(app)
      .post(`/api/experiments/${activeId}/finetune-session`)
      .set('Authorization', `Bearer ${client2Token}`)
      .send({ session_name: 'Client2 Edge Finetune', additional_rounds: 3, local_epochs: 4 })
      .expect(201);
    expect(ftRes.body.total_rounds).toBe(6);
    expect(ftRes.body.session.session_name).toBe('Client2 Edge Finetune');

    // Client2 sees only their personal finetune session in /federated without owner's stats_summary
    const c2Fed = await request(app)
      .get('/api/experiments/federated')
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(200);
    expect(c2Fed.body.experiments).toHaveLength(1);
    expect(c2Fed.body.experiments[0].experiment_id).toBe(activeId);
    expect(c2Fed.body.experiments[0].session_name).toBe('Client2 Edge Finetune');
    expect(c2Fed.body.experiments[0].is_owner).toBe(false);
    expect(c2Fed.body.experiments[0].stats_summary.stats_shared).toBe(false);
    expect(c2Fed.body.experiments[0].stats_summary.latest_loss).toBeNull();

    // Client2's /federated-status hides client1's training metrics
    const c2Status = await request(app)
      .get(`/api/experiments/${activeId}/federated-status`)
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(200);
    expect(c2Status.body.training[0].client_metrics).toEqual([
      expect.objectContaining({ client_id: 'client2', loss: 0.32 }),
    ]);

    // Deleting as non-owner participant removes only their personal session, leaving global model intact
    const delRes = await request(app)
      .delete(`/api/experiments/${activeId}`)
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(200);
    expect(delRes.body.session_removed).toBe(true);

    const c2AfterDel = await request(app)
      .get('/api/experiments/federated')
      .set('Authorization', `Bearer ${client2Token}`)
      .expect(200);
    expect(c2AfterDel.body.experiments).toHaveLength(0);
  });
});
