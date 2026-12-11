import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import MainLayout from './layouts/MainLayout';
import { useReasonLabData } from './hooks/useReasonLabData';
import { useToast } from './hooks/useToast';
import DashboardPage from './pages/DashboardPage';
import TrainingStudioPage from './pages/TrainingStudioPage';
import ReasoningPlaygroundPage from './pages/ReasoningPlaygroundPage';
import ModelComparisonPage from './pages/ModelComparisonPage';
import RewardAnalyticsPage from './pages/RewardAnalyticsPage';
import DatasetExplorerPage from './pages/DatasetExplorerPage';
import TrainingHistoryPage from './pages/TrainingHistoryPage';
import AboutProjectPage from './pages/AboutProjectPage';

export default function App() {
  const dataState = useReasonLabData();
  const toastState = useToast();
  const notify = toastState.addToast;

  return (
    <BrowserRouter>
      <Routes>
        <Route element={<MainLayout dataState={dataState} toastState={toastState} />}>
          <Route path="/" element={<DashboardPage dataState={dataState} notify={notify} />} />
          <Route path="/training-studio" element={<TrainingStudioPage dataState={dataState} notify={notify} />} />
          <Route path="/playground" element={<ReasoningPlaygroundPage dataState={dataState} notify={notify} />} />
          <Route path="/comparisons" element={<ModelComparisonPage dataState={dataState} notify={notify} />} />
          <Route path="/reward-analytics" element={<RewardAnalyticsPage dataState={dataState} />} />
          <Route path="/datasets" element={<DatasetExplorerPage dataState={dataState} />} />
          <Route path="/history" element={<TrainingHistoryPage dataState={dataState} />} />
          <Route path="/about" element={<AboutProjectPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
