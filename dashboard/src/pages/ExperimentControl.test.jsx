import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { Provider } from 'react-redux';
import { configureStore } from '@reduxjs/toolkit';
import { MemoryRouter } from 'react-router-dom';
import AdminGlobalModels from './AdminGlobalModels';
import NewExperiment from './NewExperiment';
import PredictionScripts from './PredictionScripts';
import ModelFeedback from './ModelFeedback';
import experimentsReducer from '../store/slices/experimentsSlice';
import authReducer from '../store/slices/authSlice';

const renderWithState = (
  page,
  state = { list: [], federatedList: [], current: null, status: 'succeeded', error: null },
  user = { username: 'client1', role: 'user' }
) =>
  render(
    <Provider
      store={configureStore({
        reducer: { experiments: experimentsReducer, auth: authReducer },
        preloadedState: {
          experiments: state,
          auth: { user, token: 'tok', isAuthenticated: true, status: 'succeeded', error: null },
        },
      })}
    >
      <MemoryRouter>{page}</MemoryRouter>
    </Provider>
  );

describe('client and admin control pages', () => {
  it('validates the experiment name before submitting', () => {
    renderWithState(<NewExperiment />);
    fireEvent.submit(screen.getByRole('button', { name: /start experiment/i }).closest('form'));
    expect(screen.getByText('Experiment name is required.')).toBeInTheDocument();
  });

  it('defaults new experiment to 3 rounds and 5 epochs for collaborative remote clients', () => {
    renderWithState(<NewExperiment />);
    expect(screen.getByText('Dataset and model')).toBeInTheDocument();
    expect(screen.getByText('Training and federation')).toBeInTheDocument();
    expect(screen.getByLabelText('Training rounds')).toHaveValue(3);
    expect(screen.getByLabelText('Local epochs')).toHaveValue(5);
  });

  it('renders global models, contributors, and revert controls on admin dashboard', () => {
    renderWithState(
      <AdminGlobalModels />,
      {
        list: [{ id: 'exp-2', name: 'Running run', status: 'running', currentRound: 1, totalRounds: 3 }],
        federatedList: [],
        current: null,
        status: 'succeeded',
        error: null,
      },
      { username: 'admin', role: 'admin' }
    );
    expect(screen.getByText('Global Models & Contributors')).toBeInTheDocument();
    expect(screen.getByText('Model Snapshots & Revert')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Delete Experiment/i }));
    expect(screen.getByRole('button', { name: /Confirm Delete/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Cancel/i })).toBeInTheDocument();
  });

  it('renders prediction scripts and model feedback client sections cleanly', () => {
    const state = {
      list: [],
      federatedList: [{ id: 'exp-3', name: 'Client Run', status: 'running', currentRound: 1, totalRounds: 3 }],
      current: null,
      status: 'succeeded',
      error: null,
    };
    renderWithState(<PredictionScripts />, state);
    expect(screen.getByText('Scripts for Predictions')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Download Prediction Script/i })).toBeInTheDocument();

    renderWithState(<ModelFeedback />, state);
    expect(screen.getByText('Feedback of Model')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Send Feedback to Admin/i })).toBeInTheDocument();
  });
});
