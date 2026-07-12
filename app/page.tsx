'use client';

import { useState, useRef } from 'react';

interface Prediction {
  entity: string;
  score: number;
  index: number;
  word: string;
  start: number;
  end: number;
}

interface Explanation {
  token: string;
  attribution: number;
  prediction: string;
  start: number;
  end: number;
}

const DEMO_HUMAN = `Yesterday, I spent the afternoon at a local coffee shop just watching people go by. It's funny how we all seem to be in such a rush, yet we all slow down for a warm cup of coffee. I wrote some thoughts down in my notebook, hoping to make sense of a new project I'm starting. Creative work is always chaotic at first, but that's the beauty of it. You never really know where the characters or the concepts will take you until you sit down and let the ink flow.`;

const DEMO_AI = `Artificial intelligence continues to advance at a rapid pace, transforming various industries and changing the way we interact with technology. Machine learning algorithms analyze vast datasets to identify patterns and generate insights that were previously inaccessible. From natural language processing to computer vision, AI systems are becoming integrated into daily operations. As we move forward, the ethical implications of autonomous decision-making must be carefully evaluated to ensure safety and equity for all.`;

export default function Home() {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [showExplanation, setShowExplanation] = useState(false);
  const [predictions, setPredictions] = useState<Prediction[] | null>(null);
  const [explanations, setExplanations] = useState<Explanation[] | null>(null);
  const [explanationError, setExplanationError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<{ aiPercentage: number; confidence: number } | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);

  const handleDetect = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    setPredictions(null);
    setExplanations(null);
    setExplanationError(null);
    setMetrics(null);

    try {
      const response = await fetch('/api/detect', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ 
          text,
          show_explanation: showExplanation
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || 'Failed to detect text');
      }

      // Hugging Face API could return an error structure directly
      if (data.predictions && data.predictions.error) {
        throw new Error(data.predictions.error);
      }

      const preds: Prediction[] = data.predictions || [];
      setPredictions(preds);
      calculateMetrics(text, preds);

      // Handle XAI explanations if returned
      if (data.explanations) {
        setExplanations(data.explanations);
      }
      if (data.explanation_error) {
        setExplanationError(data.explanation_error);
      }

      // Scroll to results
      setTimeout(() => {
        resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 100);
    } catch (err: any) {
      console.error(err);
      setError(err.message || 'Something went wrong. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const calculateMetrics = (originalText: string, preds: Prediction[]) => {
    if (!preds || preds.length === 0) {
      setMetrics({ aiPercentage: 0, confidence: 100 });
      return;
    }

    const aiPredictions = preds.filter((p) => p.entity.includes('AI'));
    if (aiPredictions.length === 0) {
      setMetrics({ aiPercentage: 0, confidence: 100 });
      return;
    }

    // Sort and merge AI ranges
    const sorted = [...aiPredictions].sort((a, b) => a.start - b.start);
    const merged: { start: number; end: number; score: number }[] = [];
    for (const p of sorted) {
      if (merged.length === 0) {
        merged.push({ start: p.start, end: p.end, score: p.score });
      } else {
        const last = merged[merged.length - 1];
        if (p.start <= last.end) {
          last.end = Math.max(last.end, p.end);
          last.score = Math.max(last.score, p.score);
        } else {
          merged.push({ start: p.start, end: p.end, score: p.score });
        }
      }
    }

    // Calculate total character count of AI text
    let aiChars = 0;
    merged.forEach((span) => {
      aiChars += span.end - span.start;
    });

    const aiPercentage = Math.min(100, Math.round((aiChars / originalText.length) * 100));
    
    // Average score of AI predictions as confidence
    const avgScore = aiPredictions.reduce((sum, p) => sum + p.score, 0) / aiPredictions.length;
    const confidence = Math.round(avgScore * 100);

    setMetrics({ aiPercentage, confidence });
  };

  const renderHighlightedText = () => {
    if (!predictions || predictions.length === 0) return text;

    const aiPredictions = predictions.filter((p) => p.entity.includes('AI'));
    if (aiPredictions.length === 0) return text;

    // Sort and merge spans
    const sorted = [...aiPredictions].sort((a, b) => a.start - b.start);
    const merged: { start: number; end: number; score: number }[] = [];
    for (const p of sorted) {
      if (merged.length === 0) {
        merged.push({ start: p.start, end: p.end, score: p.score });
      } else {
        const last = merged[merged.length - 1];
        if (p.start <= last.end) {
          last.end = Math.max(last.end, p.end);
          last.score = Math.max(last.score, p.score);
        } else {
          merged.push({ start: p.start, end: p.end, score: p.score });
        }
      }
    }

    const elements: React.ReactNode[] = [];
    let lastIndex = 0;

    merged.forEach((span, idx) => {
      if (span.start > lastIndex) {
        elements.push(text.slice(lastIndex, span.start));
      }
      const highlighted = text.slice(span.start, span.end);
      elements.push(
        <span
          key={`ai-${idx}`}
          className="ai-highlight"
          title={`AI confidence: ${(span.score * 100).toFixed(1)}%`}
        >
          {highlighted}
        </span>
      );
      lastIndex = span.end;
    });

    if (lastIndex < text.length) {
      elements.push(text.slice(lastIndex));
    }

    return elements;
  };

  const loadDemo = (demoText: string) => {
    setText(demoText);
    setError(null);
    setPredictions(null);
    setExplanations(null);
    setExplanationError(null);
    setMetrics(null);
  };

  return (
    <div style={{ maxWidth: '1200px', width: '100%', margin: '0 auto', padding: '40px 20px', flex: 1, display: 'flex', flexDirection: 'column' }}>
      <header style={{ textAlign: 'center', marginBottom: '40px' }}>
        <h1 style={{ 
          fontSize: '3rem', 
          fontWeight: 800, 
          background: 'linear-gradient(135deg, #a855f7 0%, #6366f1 50%, #f43f5e 100%)', 
          WebkitBackgroundClip: 'text', 
          WebkitTextFillColor: 'transparent',
          marginBottom: '12px',
          letterSpacing: '-0.03em'
        }}>
          IMADS AI Detector
        </h1>
        <p style={{ color: 'var(--text-muted)', fontSize: '1.1rem', maxWidth: '600px', margin: '0 auto' }}>
          Analyze text and detect precise AI-generated sentences using token classification. Built with Microsoft DeBERTa-v3.
        </p>
      </header>

      <main style={{ display: 'grid', gridTemplateColumns: '1fr', gap: '30px', flex: 1 }}>
        {/* Editor section */}
        <section className="glass-panel" style={{ padding: '30px', display: 'flex', flexDirection: 'column', gap: '20px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <h2 style={{ fontSize: '1.25rem', fontWeight: 600 }}>Paste Your Text</h2>
            <div style={{ display: 'flex', gap: '10px' }}>
              <button 
                onClick={() => loadDemo(DEMO_HUMAN)}
                style={{ background: 'rgba(255,255,255,0.05)', color: 'var(--text-muted)', border: '1px solid rgba(255,255,255,0.1)', padding: '6px 12px', borderRadius: '8px', fontSize: '0.85rem', cursor: 'pointer' }}
              >
                Demo: Human
              </button>
              <button 
                onClick={() => loadDemo(DEMO_AI)}
                style={{ background: 'rgba(255,255,255,0.05)', color: 'var(--text-muted)', border: '1px solid rgba(255,255,255,0.1)', padding: '6px 12px', borderRadius: '8px', fontSize: '0.85rem', cursor: 'pointer' }}
              >
                Demo: AI
              </button>
            </div>
          </div>

          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Type or paste your text here (minimum 10 characters)..."
            style={{
              width: '100%',
              minHeight: '220px',
              background: 'rgba(0,0,0,0.2)',
              border: '1px solid var(--border-glow)',
              borderRadius: '12px',
              padding: '16px',
              color: 'var(--text-main)',
              fontSize: '1rem',
              lineHeight: '1.6',
              fontFamily: 'inherit',
              resize: 'vertical',
              outline: 'none',
              transition: 'border-color 0.2s ease',
            }}
            onFocus={(e) => e.target.style.borderColor = 'var(--color-primary)'}
            onBlur={(e) => e.target.style.borderColor = 'var(--border-glow)'}
          />

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '15px' }}>
            <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
              Characters: {text.length} | Words: {text.trim() ? text.trim().split(/\s+/).length : 0}
            </span>
            
            <div style={{ display: 'flex', alignItems: 'center', gap: '20px', flexWrap: 'wrap' }}>
              <label style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '0.9rem', color: 'var(--text-main)', cursor: 'pointer' }}>
                <input
                  type="checkbox"
                  checked={showExplanation}
                  onChange={(e) => setShowExplanation(e.target.checked)}
                  style={{
                    cursor: 'pointer',
                    accentColor: 'var(--color-primary)',
                    width: '16px',
                    height: '16px'
                  }}
                />
                Show XAI Explanations (Integrated Gradients)
              </label>

              <button
                onClick={handleDetect}
                disabled={loading || text.trim().length < 10}
                className="btn-primary"
                style={{ display: 'flex', alignItems: 'center', gap: '8px' }}
              >
                {loading ? (
                  <>
                    <span className="pulsing-dot" />
                    Analyzing Content...
                  </>
                ) : (
                  'Run AI Detection'
                )}
              </button>
            </div>
          </div>
        </section>

        {/* Error message */}
        {error && (
          <div className="glass-panel" style={{ padding: '20px', borderColor: 'var(--color-accent)', background: 'rgba(244,63,94,0.05)', display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <h3 style={{ color: 'var(--color-accent)', fontWeight: 600 }}>Inference Request Failed</h3>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.95rem' }}>{error}</p>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
              Tip: If explanations are enabled, verify that your local Python API backend is running (`python deployment/api.py`) and `PYTHON_BACKEND_URL` is set in your `.env.local` file.
            </p>
          </div>
        )}

        {/* Explanation warning (if API succeeded but explanation crashed) */}
        {explanationError && (
          <div className="glass-panel" style={{ padding: '15px 20px', borderColor: '#f59e0b', background: 'rgba(245,158,11,0.05)', color: '#f59e0b', fontSize: '0.9rem' }}>
            ⚠️ <strong>Explanation Warning:</strong> {explanationError}
          </div>
        )}

        {/* Results section */}
        {metrics && (
          <section 
            ref={resultRef}
            className="glass-panel" 
            style={{ padding: '30px', display: 'flex', flexDirection: 'column', gap: '25px', scrollMarginTop: '20px' }}
          >
            <h2 style={{ fontSize: '1.5rem', fontWeight: 700, borderBottom: '1px solid var(--border-glow)', paddingBottom: '15px' }}>
              Analysis Results
            </h2>

            {/* Scoreboard */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '20px' }}>
              <div className="glass-panel" style={{ padding: '20px', background: 'rgba(255,255,255,0.02)', textAlign: 'center' }}>
                <span style={{ fontSize: '0.9rem', color: 'var(--text-muted)', display: 'block', marginBottom: '8px' }}>
                  AI Content Score
                </span>
                <span style={{ 
                  fontSize: '3rem', 
                  fontWeight: 800, 
                  color: metrics.aiPercentage > 50 ? 'var(--color-accent)' : metrics.aiPercentage > 20 ? 'var(--color-secondary)' : 'var(--color-success)'
                }}>
                  {metrics.aiPercentage}%
                </span>
                <span style={{ display: 'block', fontSize: '0.85rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                  {metrics.aiPercentage > 50 ? 'Highly likely AI-generated' : metrics.aiPercentage > 20 ? 'Mixed AI & Human writing' : 'Likely written by a Human'}
                </span>
              </div>

              <div className="glass-panel" style={{ padding: '20px', background: 'rgba(255,255,255,0.02)', textAlign: 'center' }}>
                <span style={{ fontSize: '0.9rem', color: 'var(--text-muted)', display: 'block', marginBottom: '8px' }}>
                  Average Confidence
                </span>
                <span style={{ fontSize: '3rem', fontWeight: 800, color: 'var(--color-primary)' }}>
                  {metrics.confidence}%
                </span>
                <span style={{ display: 'block', fontSize: '0.85rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                  Model probability certainty
                </span>
              </div>
            </div>

            {/* Highlighted text */}
            <div>
              <h3 style={{ fontSize: '1.1rem', fontWeight: 600, marginBottom: '12px', color: 'var(--text-muted)' }}>
                Highlighted Document
              </h3>
              <div style={{
                background: 'rgba(0,0,0,0.2)',
                border: '1px solid var(--border-glow)',
                borderRadius: '12px',
                padding: '20px',
                fontSize: '1.05rem',
                lineHeight: '1.8',
                whiteSpace: 'pre-wrap',
                fontFamily: 'inherit'
              }}>
                {renderHighlightedText()}
              </div>
              <div style={{ display: 'flex', gap: '15px', marginTop: '12px', fontSize: '0.85rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <span style={{ width: '12px', height: '12px', borderRadius: '3px', background: 'var(--highlight-ai-bg)', border: '1px solid var(--highlight-ai-border)' }} />
                  <span>AI-Generated Text</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <span style={{ width: '12px', height: '12px', borderRadius: '3px', background: 'transparent', border: '1px dotted var(--text-muted)' }} />
                  <span>Human-Written Text</span>
                </div>
              </div>
            </div>
          </section>
        )}

        {/* XAI Heatmap visualization */}
        {explanations && (
          <section className="glass-panel" style={{ padding: '30px', display: 'flex', flexDirection: 'column', gap: '20px' }}>
            <h3 style={{ fontSize: '1.25rem', fontWeight: 600, borderBottom: '1px solid var(--border-glow)', paddingBottom: '10px' }}>
              🔥 Token Attribution Heatmap (Explainable AI)
            </h3>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
              Each word is colored based on how much it drove the classification. Hover over individual words to view precise attribution scores.
            </p>

            <div style={{
              background: '#070a13',
              border: '1px solid var(--border-glow)',
              borderRadius: '12px',
              padding: '24px',
              fontSize: '1.05rem',
              lineHeight: '2.4',
              fontFamily: 'monospace',
              display: 'flex',
              flexWrap: 'wrap',
              gap: '4px'
            }}>
              {explanations.map((item, idx) => {
                const attr = item.attribution;
                const pred = item.prediction;
                
                // Format token display
                const tokDisplay = item.token
                  .replace(/^[Ġ▁]/, ' ') 
                  .replace(/##/g, '');

                // Color calculations
                let bg = 'transparent';
                const intensity = Math.min(Math.abs(attr) * 4, 1.0); // Amplified multiplier for visibility
                if (attr > 0) {
                  bg = `rgba(244, 63, 94, ${intensity.toFixed(2)})`; // Rose (Red for AI)
                } else if (attr < 0) {
                  bg = `rgba(16, 185, 129, ${intensity.toFixed(2)})`; // Emerald (Green for Human)
                }

                const border = pred !== 'O' ? '1.5px solid var(--color-accent)' : 'none';

                return (
                  <span
                    key={`xai-${idx}`}
                    style={{
                      background: bg,
                      padding: '1px 5px',
                      borderRadius: '4px',
                      border: border,
                      color: '#ffffff',
                      cursor: 'help',
                      transition: 'all 0.15s ease',
                      display: 'inline-block'
                    }}
                    title={`Token: "${item.token}"\nAttribution: ${attr > 0 ? '+' : ''}${attr.toFixed(4)}\nVerdict: ${pred}`}
                  >
                    {tokDisplay}
                  </span>
                );
              })}
            </div>

            {/* Legend */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '20px', fontSize: '0.85rem', color: 'var(--text-muted)', borderTop: '1px solid rgba(255,255,255,0.05)', paddingTop: '15px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span style={{ width: '12px', height: '12px', borderRadius: '3px', background: 'rgba(244, 63, 94, 0.8)' }} />
                <span>Drives AI Classification</span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span style={{ width: '12px', height: '12px', borderRadius: '3px', background: 'rgba(16, 185, 129, 0.8)' }} />
                <span>Drives Human Classification</span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span style={{ width: '12px', height: '12px', borderRadius: '3px', border: '2px solid var(--color-accent)', background: 'transparent' }} />
                <span>Predicted as AI Token (Border)</span>
              </div>
            </div>
          </section>
        )}
      </main>

      <footer style={{ marginTop: '60px', textAlign: 'center', padding: '20px 0', borderTop: '1px solid rgba(255,255,255,0.05)', color: 'var(--text-muted)', fontSize: '0.85rem' }}>
        IMADS Detector © {new Date().getFullYear()} - Powered by Next.js & Hugging Face Serverless API
      </footer>
    </div>
  );
}
