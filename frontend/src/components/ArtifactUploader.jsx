import React, { useRef, useState } from 'react';
import { CheckCircle2, FileArchive, Trash2, Upload } from 'lucide-react';
import { api } from '../services/api';
import { Card } from './Card';

export default function ArtifactUploader({ filesStatus, onUploaded, notify }) {
  const inputRef = useRef(null);
  const [uploading, setUploading] = useState(false);

  const handleFiles = async (fileList) => {
    if (!fileList || !fileList.length) return;
    setUploading(true);
    try {
      const res = await api.uploadArtifacts(fileList);
      notify?.(`Imported Colab files: ${res.saved_files.join(', ')}`, 'success');
      onUploaded?.();
    } catch (err) {
      notify?.(err.message, 'error');
    } finally {
      setUploading(false);
    }
  };

  const handleReset = async () => {
    setUploading(true);
    try {
      const res = await api.resetArtifacts();
      const msg = res.removed_files.length
        ? `Cleared artifacts: ${res.removed_files.join(', ')}`
        : 'No uploaded JSON artifacts to remove.';
      notify?.(msg, 'success');
      onUploaded?.();
    } catch (err) {
      notify?.(err.message, 'error');
    } finally {
      setUploading(false);
    }
  };

  const fileChecks = [
    { key: 'training_logs', label: 'training_logs.json' },
    { key: 'base_model_results', label: 'base_model_results.json' },
    { key: 'grpo_model_results', label: 'grpo_model_results.json' },
    { key: 'comparison_report', label: 'comparison_report.json' },
    { key: 'sample_comparisons', label: 'sample_comparisons.json' },
    { key: 'lora_adapter', label: 'lora_adapter/' },
  ];

  return (
    <Card
      title={
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
          <FileArchive size={16} color="#059669" />
          Colab Artifact Manager (<code className="inline-code">artifacts/</code>)
        </span>
      }
      subtitle="Import reasonlab_artifacts.zip or individual JSON/CSV files exported from Google Colab"
      action={
        <button type="button" onClick={handleReset} disabled={uploading} className="btn btn-secondary">
          <Trash2 size={14} />
          Reset Artifacts
        </button>
      }
    >
      <div className="grid-6" style={{ marginBottom: 16 }}>
        {fileChecks.map((item) => {
          const present = Boolean(filesStatus?.[item.key]);
          return (
            <div
              key={item.key}
              className="pale-box"
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 6,
                padding: '9px 10px',
                background: present ? '#ecfdf5' : '#f8fafc',
                borderColor: present ? '#a7f3d0' : '#e2e8f0',
              }}
            >
              <span className="mono" style={{ fontSize: '0.72rem', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {item.label}
              </span>
              {present ? (
                <CheckCircle2 size={15} color="#059669" style={{ flexShrink: 0 }} />
              ) : (
                <span style={{ fontSize: '0.65rem', fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase' }}>
                  Missing
                </span>
              )}
            </div>
          );
        })}
      </div>

      <div
        className="dropzone"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          handleFiles(e.dataTransfer.files);
        }}
      >
        <input
          ref={inputRef}
          type="file"
          multiple
          accept=".json,.csv,.zip"
          style={{ display: 'none' }}
          onChange={(e) => handleFiles(e.target.files)}
        />
        <Upload size={24} color="#059669" style={{ marginBottom: 8 }} />
        <p style={{ margin: 0, fontSize: '0.85rem', fontWeight: 600, color: '#064e3b' }}>
          Drag &amp; drop <code className="inline-code">reasonlab_artifacts.zip</code> or JSON files here
        </p>
        <button
          type="button"
          disabled={uploading}
          onClick={() => inputRef.current?.click()}
          className="btn btn-primary"
          style={{ marginTop: 12 }}
        >
          {uploading ? 'Validating & Importing...' : 'Select Files from Computer'}
        </button>
      </div>
    </Card>
  );
}
