/**
 * App Component
 *
 * Root application component: providers (Redux, colour-mode/theme) and simplified routes.
 * Client (4 sections):
 * - /client (Old Experiments)
 * - /experiments/new (New Experiment)
 * - /client/predictions (Scripts for Predictions)
 * - /client/feedback (Feedback of Model)
 *
 * Admin (3 sections):
 * - / (Global Models & Contributors + Revert)
 * - /admin/mia (MIA Report Generation & Approval)
 * - /admin/feedback (Client Feedback & Rollback Triggers)
 */

import { useEffect } from 'react';
import { Navigate, Routes, Route } from 'react-router-dom';
import { Provider, useDispatch, useSelector } from 'react-redux';
import store from './store';
import { verifyToken, selectCurrentUser } from './store/slices/authSlice';
import { setStoreReference } from './api/client';
import { ColorModeProvider } from './theme/ColorModeContext';
import { getEffectiveRole } from './utils/tokenUtils';

// Layout components
import Layout from './components/Layout';
import PrivateRoute from './components/PrivateRoute';
import ErrorBoundary from './components/ErrorBoundary';
import NotificationToast from './components/NotificationToast';
import OfflineIndicator from './components/OfflineIndicator';

// Page components
import AdminGlobalModels from './pages/AdminGlobalModels';
import AdminMiaReports from './pages/AdminMiaReports';
import AdminFeedback from './pages/AdminFeedback';
import NewExperiment from './pages/NewExperiment';
import ClientWorkspace from './pages/ClientWorkspace';
import PredictionScripts from './pages/PredictionScripts';
import ModelFeedback from './pages/ModelFeedback';
import Login from './pages/Login';
import Register from './pages/Register';
import NotFound from './pages/NotFound';

setStoreReference(store);

function App() {
  return (
    <Provider store={store}>
      <AuthBootstrap>
        <ColorModeProvider>
          <ErrorBoundary>
            <OfflineIndicator />
            <NotificationToast />
            <Routes>
              {/* Public routes */}
              <Route path="/login" element={<Login />} />
              <Route path="/register" element={<Register />} />

              {/* Protected routes */}
              <Route
                path="/"
                element={
                  <PrivateRoute>
                    <Layout />
                  </PrivateRoute>
                }
              >
                <Route index element={<RoleHome />} />
                {/* Client 4 sections */}
                <Route path="client" element={<ClientWorkspace />} />
                <Route path="client/predictions" element={<PredictionScripts />} />
                <Route path="client/feedback" element={<ModelFeedback />} />
                <Route path="experiments/new" element={<NewExperiment />} />

                {/* Admin 3 sections */}
                <Route path="admin/mia" element={<AdminRoute><AdminMiaReports /></AdminRoute>} />
                <Route path="admin/feedback" element={<AdminRoute><AdminFeedback /></AdminRoute>} />

                <Route path="*" element={<NotFound />} />
              </Route>
            </Routes>
          </ErrorBoundary>
        </ColorModeProvider>
      </AuthBootstrap>
    </Provider>
  );
}

function RoleHome() {
  const user = useSelector(selectCurrentUser);
  const role = getEffectiveRole(user);
  return role === 'admin' || !role ? <AdminGlobalModels /> : <Navigate to="/client" replace />;
}

function AdminRoute({ children }) {
  const user = useSelector(selectCurrentUser);
  const role = getEffectiveRole(user);
  return role === 'admin' || !role ? children : <Navigate to="/client" replace />;
}

function AuthBootstrap({ children }) {
  const dispatch = useDispatch();

  useEffect(() => {
    const token = localStorage.getItem('authToken');
    if (token?.split('.').length === 3) {
      dispatch(verifyToken());
    }
  }, [dispatch]);

  return children;
}

export default App;
