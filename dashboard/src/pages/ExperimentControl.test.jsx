import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { Provider } from 'react-redux';
import { configureStore } from '@reduxjs/toolkit';
import { MemoryRouter } from 'react-router-dom';
import AdminGlobalModels from './AdminGlobalModels';
import ClientWorkspace from './ClientWorkspace';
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

  it('renders global models thumbnail grid and opens contributors and revert controls on click', () => {
    renderWithState(
      <AdminGlobalModels />,
      {
        list: [
          {
            id: 'exp-2',
            name: 'Running run',
            username: 'vish',
            status: 'running',
            currentRound: 1,
            totalRounds: 3,
            config: { dataset: 'SMD', model_type: 'patch_plm', epsilon: 8 },
            stats_summary: { stats_shared: true, latest_accuracy: 0.942, latest_loss: 0.1234, rounds_uploaded: 1 },
          },
          {
            id: 'exp-active',
            name: 'Promoted Global Run',
            username: 'vish',
            status: 'completed',
            currentRound: 3,
            totalRounds: 3,
            is_active_global: true,
            config: { dataset: 'NSL-KDD', model_type: 'patch_plm', epsilon: 6 },
            stats_summary: { stats_shared: true, latest_accuracy: 0.921, latest_loss: 0.211, rounds_uploaded: 3 },
          },
        ],
        federatedList: [],
        current: null,
        status: 'succeeded',
        error: null,
      },
      { username: 'admin', role: 'admin' }
    );
    expect(screen.getByText('Global Models & Contributors')).toBeInTheDocument();
    expect(screen.getByText('All Global Models')).toBeInTheDocument();
    expect(screen.getByText('Running run')).toBeInTheDocument();
    expect(screen.getByText('Promoted Global Run')).toBeInTheDocument();
    expect(screen.getByText('Active Global')).toBeInTheDocument();
    expect(screen.getAllByRole('button', { name: /^Set Active$/i })).toHaveLength(1);
    expect(screen.getAllByText(/Stats Shared/i).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText('94.2%')).toBeInTheDocument();
    expect(screen.queryByText('Model Snapshots & Revert')).not.toBeInTheDocument();

    fireEvent.click(screen.getAllByRole('button', { name: /^Open$/i })[0]);
    expect(screen.getByText('Model Snapshots & Revert')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Set as Active Global Model/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Back to Global Models/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Delete Experiment/i }));
    expect(screen.getByRole('button', { name: /Confirm Delete/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Cancel/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Back to Global Models/i }));
    expect(screen.getByText('All Global Models')).toBeInTheDocument();
  });

  it('renders prediction scripts and model feedback client sections for the single active global model without dataset download', () => {
    const state = {
      list: [],
      federatedList: [],
      globalModels: [
        {
          id: 'exp-3',
          name: 'Shared SMD Run',
          status: 'completed',
          currentRound: 3,
          totalRounds: 3,
          is_owner: false,
          is_active_global: true,
          config: { dataset: 'SMD', model_type: 'patch_plm' },
        },
      ],
      current: null,
      status: 'succeeded',
      error: null,
    };
    renderWithState(<PredictionScripts />, state);
    expect(screen.getByText('Scripts for Predictions')).toBeInTheDocument();
    expect(screen.getByText('Shared SMD Run')).toBeInTheDocument();
    expect(screen.getAllByText(/Active Global Model/i).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByRole('button', { name: /Download Global Model/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Download Prediction Script/i })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Download Sample Telemetry/i })).not.toBeInTheDocument();

    renderWithState(<ModelFeedback />, state);
    expect(screen.getByText('Feedback of Model')).toBeInTheDocument();
    expect(screen.getByText('ACTIVE GLOBAL MODEL')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Send Feedback to Admin/i })).toBeInTheDocument();

    renderWithState(<NewExperiment />, state);
    expect(screen.getByText('Finetune Active Global Model')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Start Finetuning on Active Global Model/i })).toBeInTheDocument();
  });

  it('hides Load saved configuration and Federation topology from NewExperiment main form', () => {
    renderWithState(<NewExperiment />);
    expect(screen.queryByLabelText(/Load saved configuration/i)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Federation topology/i)).not.toBeInTheDocument();
    expect(screen.getByText('Quick Start Presets')).toBeInTheDocument();
  });

  it('renders Old Experiments in thumbnail view and opens experiment detail on click without dataset download', () => {
    const state = {
      list: [],
      federatedList: [
        {
          id: 'exp-thumb-1',
          name: 'My Isolated Run',
          status: 'completed',
          currentRound: 3,
          totalRounds: 3,
          stats_summary: { stats_shared: true, latest_loss: 0.1234, latest_accuracy: 0.945 },
          config: { dataset: 'SMD', model_type: 'patch_plm', num_rounds: 3, epsilon: 6 },
        },
      ],
      current: null,
      status: 'succeeded',
      error: null,
    };
    renderWithState(<ClientWorkspace />, state);
    expect(screen.getByText('My Isolated Run')).toBeInTheDocument();
    expect(screen.getByText('Round 3 / 3')).toBeInTheDocument();
    expect(screen.getByText(/Stats Shared/i)).toBeInTheDocument();

    fireEvent.click(screen.getByText('My Isolated Run'));
    expect(screen.getByRole('button', { name: /Back to Experiments/i })).toBeInTheDocument();
    expect(screen.getByText('Shared Training Stats & Submitted Rounds')).toBeInTheDocument();
    expect(screen.getByText('MIA Privacy Evaluation & Reports')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Download Sample Telemetry/i })).not.toBeInTheDocument();
  });
});
