import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import ForceGraph2D from 'react-force-graph-2d';
import './App.css';

function App() {
  const [graphData, setGraphData] = useState({ nodes: [], links: [] });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const fgRef = useRef();

  useEffect(() => {
    const fetchData = async () => {
      try {
        const response = await axios.get('/graph_data.json');
        if (response.data.error) {
          setError(response.data.error);
        } else {
          setGraphData(response.data);
        }
      } catch (err) {
        setError("Failed to fetch graph data. Make sure the backend is running and model is trained.");
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, []);

  // Custom node drawing
  const paintNode = (node, ctx, globalScale) => {
    const isFraud = node.predicted_fraud === 1;
    const size = isFraud ? 6 : 4;
    
    ctx.beginPath();
    ctx.arc(node.x, node.y, size, 0, 2 * Math.PI, false);
    ctx.fillStyle = isFraud ? 'rgba(255, 50, 50, 0.9)' : 'rgba(100, 200, 255, 0.6)';
    ctx.fill();
    
    // Add glowing effect for fraud rings
    if (isFraud) {
      ctx.shadowColor = 'red';
      ctx.shadowBlur = 10;
      ctx.stroke();
      ctx.shadowBlur = 0;
    }
  };

  return (
    <div className="app-container">
      <header className="header fade-in">
        <h1 className="gradient-text">FraudGraph-AI</h1>
        <p>Real-time Graph Neural Network Fraud Detection</p>
      </header>

      {error && <div className="error-banner">{error}</div>}
      
      <main className="graph-container">
        {loading ? (
          <div className="loader">Analyzing Network & Computing Embeddings...</div>
        ) : (
          <ForceGraph2D
            ref={fgRef}
            graphData={graphData}
            nodeCanvasObject={paintNode}
            linkColor={(link) => link.amount > 50000 ? 'rgba(255, 50, 50, 0.4)' : 'rgba(255, 255, 255, 0.1)'}
            linkWidth={(link) => link.amount > 50000 ? 2 : 1}
            backgroundColor="#0f172a"
            onEngineStop={() => fgRef.current && fgRef.current.zoomToFit(400)}
            nodeLabel={(node) => `
              Account ID: ${node.id}
              Balance: $${node.balance}
              Age: ${node.account_age_days} days
              Risk Score: ${(node.fraud_probability * 100).toFixed(2)}%
              Status: ${node.predicted_fraud === 1 ? 'FRAUD' : 'NORMAL'}
            `}
          />
        )}
      </main>

      <div className="legend panel">
        <h3>Network Legend</h3>
        <div className="legend-item"><span className="dot fraud"></span> Detected Fraud Ring</div>
        <div className="legend-item"><span className="dot normal"></span> Normal Account</div>
        <div className="legend-item"><span className="line suspicious"></span> High Value Transfer</div>
      </div>
    </div>
  );
}

export default App;
