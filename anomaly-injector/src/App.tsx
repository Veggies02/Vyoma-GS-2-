import { useEffect, useState } from 'react'
import './index.css'

interface Fault {
  key: string
  label: string
  detail: string
}

function App() {
  const [faults, setFaults] = useState<Fault[]>([])
  const [loading, setLoading] = useState(true)
  const [injectingStatus, setInjectingStatus] = useState<Record<string, 'injecting' | 'success' | 'error'>>({})

  useEffect(() => {
    fetch('/api/faults')
      .then((res) => res.json())
      .then((data) => {
        setFaults(data)
        setLoading(false)
      })
      .catch((err) => {
        console.error('Failed to fetch faults:', err)
        setLoading(false)
      })
  }, [])

  const handleInject = async (faultKey: string) => {
    setInjectingStatus((prev) => ({ ...prev, [faultKey]: 'injecting' }))
    try {
      const res = await fetch('/api/inject', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ fault: faultKey }),
      })
      
      if (!res.ok) throw new Error('Injection failed')
      
      setInjectingStatus((prev) => ({ ...prev, [faultKey]: 'success' }))
      
      // Reset success status after 3 seconds
      setTimeout(() => {
        setInjectingStatus((prev) => ({ ...prev, [faultKey]: undefined as any }))
      }, 3000)
    } catch (err) {
      console.error(err)
      setInjectingStatus((prev) => ({ ...prev, [faultKey]: 'error' }))
    }
  }
  const [resetting, setResetting] = useState(false)

  const handleReset = async () => {
    setResetting(true)
    try {
      const res = await fetch('/api/reset', { method: 'POST' })
      if (!res.ok) throw new Error('Reset failed')
      // Reset all injection statuses locally
      setInjectingStatus({})
    } catch (err) {
      console.error(err)
      alert('Failed to reset simulation.')
    } finally {
      setResetting(false)
    }
  }
  return (
    <>
      <h1 className="title">Anomaly Injector</h1>
      <p className="subtitle">Execute controlled fault injections into the Vyoma-GS1 pipeline.</p>
      
      <div style={{ marginBottom: '2rem' }}>
        <button 
          className="btn-reset" 
          disabled={resetting} 
          onClick={handleReset}
        >
          {resetting ? 'Resetting...' : 'Stop Current / Reset Simulator'}
        </button>
      </div>
      
      {loading ? (
        <div style={{ color: 'var(--primary)' }}>Initializing systems...</div>
      ) : (
        <div className="fault-grid">
          {faults.map((fault) => (
            <div key={fault.key} className="fault-card">
              <div>
                <h3 className="fault-title">{fault.label}</h3>
                <p className="fault-desc">{fault.detail}</p>
              </div>
              
              <div style={{ width: '100%', marginTop: '1rem' }}>
                <button
                  className="btn-inject"
                  disabled={injectingStatus[fault.key] === 'injecting'}
                  onClick={() => handleInject(fault.key)}
                >
                  {injectingStatus[fault.key] === 'injecting' ? 'Injecting...' : 'Inject Anomaly'}
                </button>
                
                {injectingStatus[fault.key] === 'success' && (
                  <div style={{ textAlign: 'center' }}>
                    <span className="status-badge status-success">Injected Successfully</span>
                  </div>
                )}
                
                {injectingStatus[fault.key] === 'error' && (
                  <div style={{ textAlign: 'center' }}>
                    <span className="status-badge status-error">Injection Failed</span>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </>
  )
}

export default App
