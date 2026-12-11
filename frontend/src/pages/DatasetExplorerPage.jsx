import React, { useEffect, useState } from 'react';
import { Database, Search } from 'lucide-react';
import { api } from '../services/api';
import { Card } from '../components/Card';

export default function DatasetExplorerPage({ dataState }) {
  const [samples, setSamples] = useState([]);
  const [stats, setStats] = useState(null);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    api
      .getBenchmarkSamples()
      .then((res) => {
        if (active) {
          setSamples(res.samples || []);
          setStats(res.statistics || null);
        }
      })
      .catch((err) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const filtered = samples.filter(
    (s) =>
      s.question.toLowerCase().includes(query.toLowerCase()) ||
      s.ground_truth.toLowerCase().includes(query.toLowerCase())
  );

  const schemaFields = [
    ['prompt', 'Chat-formatted system + user prompt list passed to GRPOTrainer'],
    ['question_text', 'Normalized mathematical word problem string'],
    ['answer', 'Extracted numeric ground truth after #### delimiter'],
    ['raw_solution', 'Step-by-step GSM8K reference derivation ending with #### <number>'],
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
      <Card
        title="GSM8K (Grade School Math 8K) Dataset Overview"
        subtitle="Dataset: openai/gsm8k (config: main) · Deduplicated train/test split"
        action={
          <span className="badge badge-emerald">
            <Database size={13} />
            {samples.length} Verified Samples Loaded
          </span>
        }
      >
        <div className="grid-4" style={{ marginBottom: 16 }}>
          <div className="pale-box">
            <p className="metric-label">Dataset Name</p>
            <p className="mono" style={{ margin: '6px 0 0', fontWeight: 700, fontSize: '0.88rem', color: '#064e3b' }}>
              openai/gsm8k
            </p>
          </div>
          <div className="pale-box">
            <p className="metric-label">Training Samples</p>
            <p className="mono" style={{ margin: '6px 0 0', fontWeight: 700, fontSize: '0.88rem', color: '#064e3b' }}>
              {stats ? stats.final_train_count : 'Pending run (corpus: 7,473)'}
            </p>
          </div>
          <div className="pale-box">
            <p className="metric-label">Testing Samples</p>
            <p className="mono" style={{ margin: '6px 0 0', fontWeight: 700, fontSize: '0.88rem', color: '#064e3b' }}>
              {stats ? stats.final_eval_count : 'Pending run (corpus: 1,319)'}
            </p>
          </div>
          <div className="pale-box">
            <p className="metric-label">Train/Test Leakage</p>
            <p className="mono" style={{ margin: '6px 0 0', fontWeight: 700, fontSize: '0.88rem', color: '#059669' }}>
              {stats ? `${stats.leakage_overlap_detected} (guarded)` : 'Deduplicated'}
            </p>
          </div>
        </div>

        <div className="grid-2" style={{ marginBottom: 16 }}>
          <div>
            <p className="field-label">Dataset Structure</p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {schemaFields.map(([field, desc]) => (
                <div key={field} className="pale-box" style={{ padding: '8px 12px', fontSize: '0.78rem' }}>
                  <strong className="mono" style={{ color: '#059669' }}>{field}</strong>
                  <span style={{ color: '#475569' }}> — {desc}</span>
                </div>
              ))}
            </div>
          </div>

          <div>
            <p className="field-label">Formatted GRPO System Prompt</p>
            <pre className="code-block mono" style={{ height: '100%' }}>
              {dataState.systemStatus?.system_prompt}
            </pre>
          </div>
        </div>

        <div style={{ position: 'relative' }}>
          <Search
            size={16}
            color="#94a3b8"
            style={{ position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)' }}
          />
          <input
            type="text"
            className="input"
            style={{ paddingLeft: 38 }}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search GSM8K example questions or ground-truth numbers..."
            aria-label="Search GSM8K samples"
          />
        </div>
      </Card>

      {error && (
        <div className="banner banner-rose" style={{ fontSize: '0.8rem' }}>
          {error}
        </div>
      )}

      {loading ? (
        <div className="card" style={{ textAlign: 'center', color: '#64748b' }}>
          Loading GSM8K example questions...
        </div>
      ) : (
        filtered.map((item) => (
          <Card key={item.id}>
            <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 10 }}>
              <span className="badge badge-emerald mono">
                {item.id} · split={item.split}
              </span>
              <span className="badge badge-solid-emerald">
                #### Ground Truth: <strong className="mono">{item.ground_truth}</strong>
              </span>
            </div>
            <p style={{ margin: '0 0 12px', fontSize: '0.9rem', fontWeight: 600, color: '#064e3b' }}>
              {item.question}
            </p>
            <div className="pale-box">
              <p className="field-label" style={{ color: '#064e3b' }}>Correct-Answer Reference Derivation</p>
              <pre className="mono" style={{ margin: 0, whiteSpace: 'pre-wrap', fontSize: '0.78rem', color: '#334155' }}>
                {item.raw_answer}
              </pre>
            </div>
          </Card>
        ))
      )}
    </div>
  );
}
