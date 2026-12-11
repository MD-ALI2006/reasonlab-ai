import { useCallback, useEffect, useState } from 'react';
import { api } from '../services/api';

export function useReasonLabData() {
  const [viewMode, setViewMode] = useState('real');
  const [filterBy, setFilterBy] = useState('all');

  const [systemStatus, setSystemStatus] = useState(null);
  const [dashboardSummary, setDashboardSummary] = useState(null);
  const [trainingLogs, setTrainingLogs] = useState(null);
  const [trainingHistory, setTrainingHistory] = useState(null);
  const [evaluation, setEvaluation] = useState(null);
  const [comparisons, setComparisons] = useState(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const refresh = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [statusRes, dashRes, logsRes, historyRes, compRes] = await Promise.all([
        api.getStatus(),
        api.getDashboardSummary(viewMode),
        api.getTrainingLogs(viewMode),
        api.getTrainingHistory(),
        api.getComparisons(viewMode, filterBy),
      ]);
      setSystemStatus(statusRes);
      setDashboardSummary(dashRes);
      setTrainingLogs(logsRes.available ? logsRes.data : null);
      setTrainingHistory(historyRes);
      setEvaluation(compRes.available ? compRes.data : null);
      setComparisons(compRes.available ? compRes.data : null);
    } catch (err) {
      setError(err.message || 'Failed to connect to the ReasonLab AI FastAPI backend.');
    } finally {
      setLoading(false);
    }
  }, [viewMode, filterBy]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  return {
    viewMode,
    setViewMode,
    filterBy,
    setFilterBy,
    systemStatus,
    dashboardSummary,
    trainingLogs,
    trainingHistory,
    evaluation,
    comparisons,
    loading,
    error,
    refresh,
  };
}
