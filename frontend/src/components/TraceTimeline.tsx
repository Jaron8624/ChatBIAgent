import { useState } from 'react'
import { buildTraceTimeline, type TraceSpan } from '../lib/traceTimeline'

export function TraceTimeline({ spans, defaultOpen = false }: { spans: TraceSpan[]; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen)
  const { rows, duration } = buildTraceTimeline(spans)
  if (!rows.length) return null
  const root = rows[0].span
  const firstAnswer = root.tags?.['request.ttft_ms']
  return (
    <section className="trace-timeline">
      <button className="trace-heading" type="button" aria-expanded={open} onClick={() => setOpen(!open)}>
        <strong>请求耗时追踪</strong>
        <span>{rows.length} spans · {duration.toFixed(0)} ms</span>
        {typeof firstAnswer === 'number' && <span>首段回答 {firstAnswer.toFixed(0)} ms</span>}
        <span style={{ marginLeft: 'auto' }}>{open ? '收起' : '展开'}</span>
      </button>
      {open && <div className="trace-body">
        <div className="trace-id">Trace ID {root.traceId}</div>
        <div>
          <div className="trace-scale">
            <span>0 ms</span><span>{(duration / 2).toFixed(0)} ms</span><span>{duration.toFixed(0)} ms</span>
          </div>
          {rows.map(({ span, depth, offsetPercent, widthPercent }) => (
            <div className="trace-row" key={span.spanId} title={`${span.operationName} · ${span.tags?.layer || ''} · ${span.status}${span.error ? ` · ${span.error}` : ''}`}>
              <div className="trace-span-name" style={{ paddingLeft: Math.min(depth, 5) * 8 }}>
                {depth > 0 ? '└ ' : ''}{span.operationName}
              </div>
              <div className="trace-track">
                <div className="trace-bar" data-state={span.status !== 'ok' ? 'error' : span.tags?.layer === 'L3' ? 'model' : 'agent'}
                  style={{ left: `${offsetPercent}%`, width: `${widthPercent}%`, minWidth: widthPercent ? 1 : 0 }} />
              </div>
              <div className="trace-duration">{span.duration.toFixed(1)} ms</div>
            </div>
          ))}
        </div>
      </div>}
    </section>
  )
}
