const API_BASE = '';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  const contentType = res.headers.get('content-type') || '';
  const data = contentType.includes('application/json') ? await res.json() : await res.text();

  if (!res.ok) {
    const message =
      (data && typeof data === 'object' && (data.detail || data.message || data.warning)) ||
      (typeof data === 'string' && data) ||
      `Request failed with status ${res.status}`;
    const err = new Error(message);
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export const api = {
  getHealth: () => request('/api/health'),
  getStatus: () => request('/api/status'),
  getDashboardSummary: (mode = 'real') => request(`/api/dashboard/summary?mode=${mode}`),
  getTrainingStatus: () => request('/api/training/status'),
  getTrainingLogs: (mode = 'real') => request(`/api/training/metrics?mode=${mode}`),
  getTrainingHistory: () => request('/api/training/history'),
  getRewardsHistory: (mode = 'real') => request(`/api/rewards/history?mode=${mode}`),
  getEvaluation: (mode = 'real') => request(`/api/model/comparison?mode=${mode}&filter_by=all`),
  getComparisons: (mode = 'real', filterBy = 'all') =>
    request(`/api/model/comparison?mode=${mode}&filter_by=${filterBy}`),
  uploadArtifacts: (files) => {
    const formData = new FormData();
    for (const file of files) {
      formData.append('files', file);
    }
    return request('/api/training/import', {
      method: 'POST',
      body: formData,
    });
  },
  resetArtifacts: () => request('/api/artifacts/reset', { method: 'DELETE' }),
  getBenchmarkSamples: () => request('/api/dataset/statistics'),
  getRewardSpecs: () => request('/api/rewards/specs'),
  evaluateRewards: (completionText, groundTruthAnswer) =>
    request('/api/rewards/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        completion_text: completionText,
        ground_truth_answer: groundTruthAnswer,
      }),
    }),
  getModelStatus: () => request('/api/model/status'),
  solvePlayground: (question, groundTruth = null, useDemoMode = false) =>
    request('/api/playground/solve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        ground_truth: groundTruth,
        use_demo_mode: useDemoMode,
      }),
    }),
  runEvaluation: () => request('/api/evaluation/run', { method: 'POST' }),
  getReportDownloadUrl: (format = 'json') => `${API_BASE}/api/reports/download?format=${format}`,
};
