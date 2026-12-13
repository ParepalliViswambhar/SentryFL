/**
 * App Component Integration Tests
 *
 * Tests routing configuration for the simplified 3-tab Admin and 4-tab Client dashboards.
 */

import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import App from './App';
import apiClient from './api/client';

const renderAt = (path) =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>
  );

const makeJwt = (payload) => {
  const encode = (obj) => btoa(JSON.stringify(obj)).replace(/=/g, '').replace(/\+/g, '-').replace(/\//g, '_');
  return `${encode({ alg: 'HS256', typ: 'JWT' })}.${encode({ exp: Math.floor(Date.now() / 1000) + 3600, ...payload })}.sig`;
};

const usernameField = () => screen.getByLabelText(/^username/i);
const passwordField = () => screen.getByLabelText(/^password/i);

describe('App Routing Integration', () => {
  beforeEach(() => {
    localStorage.clear();
    vi.spyOn(apiClient, 'get').mockImplementation(async (url) => {
      if (String(url).includes('/auth/me')) {
        const tok = localStorage.getItem('authToken') || '';
        const payload = tok.split('.')[1];
        const decoded = payload ? JSON.parse(atob(payload)) : { userId: 'admin-1', username: 'admin', role: 'admin' };
        return { data: { user: decoded } };
      }
      return { data: { experiments: [], requests: [], feedback: [], configs: [] } };
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders login page for unauthenticated users', () => {
    renderAt('/');
    expect(screen.getByText('SentryFL')).toBeInTheDocument();
    expect(usernameField()).toBeInTheDocument();
    expect(passwordField()).toBeInTheDocument();
  });

  it('renders Admin 3-tab dashboard (Global Models, MIA Reports, Client Feedback)', async () => {
    localStorage.setItem('authToken', makeJwt({ userId: 'admin-1', username: 'admin', role: 'admin' }));
    renderAt('/');
    expect(await screen.findByText('Global Models & Contributors')).toBeInTheDocument();
    expect(screen.getAllByText('Global Models').length).toBeGreaterThan(0);
    expect(screen.getAllByText('MIA Reports').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Client Feedback').length).toBeGreaterThan(0);
    expect(screen.queryByText('Federated monitor')).not.toBeInTheDocument();
    expect(screen.queryByText('Comparison')).not.toBeInTheDocument();
  });

  it('navigates between Admin MIA Reports and Client Feedback', async () => {
    localStorage.setItem('authToken', makeJwt({ userId: 'admin-1', username: 'admin', role: 'admin' }));
    renderAt('/');
    await screen.findByText('Global Models & Contributors');

    fireEvent.click(screen.getAllByText('MIA Reports')[0]);
    await waitFor(() => {
      expect(screen.getByText('MIA Report Generation & Approval')).toBeInTheDocument();
    });

    fireEvent.click(screen.getAllByText('Client Feedback')[0]);
    await waitFor(() => {
      expect(screen.getByText('Client Model Feedback')).toBeInTheDocument();
    });
  });

  it('redirects client user from / to /client and renders 4-section navigation', async () => {
    localStorage.setItem('authToken', makeJwt({ userId: 'u1', username: 'client1', role: 'user' }));
    renderAt('/');
    expect(await screen.findByText('Old Experiments & Federated Rounds')).toBeInTheDocument();
    expect(screen.getAllByText('New Experiment').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Old Experiments').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Scripts for Predictions').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Feedback of Model').length).toBeGreaterThan(0);
  });

  it('renders New Experiment, Prediction Scripts, and Model Feedback routes for clients', async () => {
    localStorage.setItem('authToken', makeJwt({ userId: 'u1', username: 'client1', role: 'user' }));
    renderAt('/client');
    await screen.findByText('Old Experiments & Federated Rounds');

    fireEvent.click(screen.getAllByText('New Experiment')[0]);
    await waitFor(() => {
      expect(screen.getByText('Create New Experiment')).toBeInTheDocument();
    });

    fireEvent.click(screen.getAllByText('Scripts for Predictions')[0]);
    await waitFor(() => {
      expect(screen.getByText('1. Choose Target Global Model')).toBeInTheDocument();
    });

    fireEvent.click(screen.getAllByText('Feedback of Model')[0]);
    await waitFor(() => {
      expect(screen.getByText('Submit Global Model Feedback')).toBeInTheDocument();
    });
  });

  it('redirects unauthenticated users from protected routes to /login', async () => {
    renderAt('/client/feedback');
    await waitFor(() => {
      expect(usernameField()).toBeInTheDocument();
    });
  });
});
