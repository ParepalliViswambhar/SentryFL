const request = require('supertest');
const jwt = require('jsonwebtoken');
const db = require('../db/connection');
const { app } = require('../index');

const makeToken = (userId, username, role = 'user') =>
  jwt.sign(
    { userId, username, role },
    process.env.JWT_SECRET || 'your-secret-key-change-in-production',
    { expiresIn: '24h' }
  );

describe('Model Feedback API (/api/feedback)', () => {
  const adminToken = makeToken('admin-uuid-1', 'admin', 'admin');
  const client1Token = makeToken('client-uuid-1', 'client1', 'user');
  const client2Token = makeToken('client-uuid-2', 'client2', 'user');
  const expId = '123e4567-e89b-12d3-a456-426614174555';

  beforeEach(async () => {
    await db.query('TRUNCATE TABLE model_feedback');
  });

  test('clients can submit model feedback and admins see all clients while clients see only their own', async () => {
    const res1 = await request(app)
      .post('/api/feedback')
      .set('Authorization', `Bearer ${client1Token}`)
      .send({
        experiment_id: expId,
        round_number: 2,
        sentiment: 'recommend_revert',
        rating: 1,
        comment: 'Round 2 precision dropped sharply on local telemetry.',
      })
      .expect(201);

    expect(res1.body.feedback.username).toBe('client1');
    expect(res1.body.feedback.sentiment).toBe('recommend_revert');

    await request(app)
      .post('/api/feedback')
      .set('Authorization', `Bearer ${client2Token}`)
      .send({
        experiment_id: expId,
        round_number: 1,
        sentiment: 'working_well',
        rating: 5,
        comment: 'Round 1 works well.',
      })
      .expect(201);

    const c1List = await request(app)
      .get('/api/feedback')
      .set('Authorization', `Bearer ${client1Token}`)
      .expect(200);
    expect(c1List.body.feedback).toHaveLength(1);
    expect(c1List.body.feedback[0].username).toBe('client1');

    const adminList = await request(app)
      .get('/api/feedback')
      .set('Authorization', `Bearer ${adminToken}`)
      .expect(200);
    expect(adminList.body.feedback).toHaveLength(2);
  });
});
